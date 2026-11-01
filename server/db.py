"""SQLite 访问层：建表、查询、事务。

表结构与 docs/DESIGN.md §4 一致，另为端点状态补了三列：
`agents.note` / `agents.tags` / `agents.registered_at`（`note` 记录最近一次失败原因，
`tags` 是历史字段：原 /api/tags 模型清单，新版本不再写入或用于可用性判断），并新增
`models` 注册表；`tasks` 另加 `thinking` / `thinking_chars` / `done_reason` 三列，
保存思维链和终止原因（`stop` / `length` / `timeout`；只用于调试/分析，不参与判分）。

`models` 记录"哪些模型由 Agent 注册过"以及首次注册时间：服务端不再从
config.yaml 读取模型清单，任务也改为模型注册时按 `items` 物化。

任务领取/结果写库都在一个进程内，用一把可重入锁串行化，`journal_mode=WAL`
保证读写不互相阻塞。
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator, Sequence

from .util import iso, now

SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS meta (
  k TEXT PRIMARY KEY,
  v TEXT
);

CREATE TABLE IF NOT EXISTS items (
  item_id    TEXT PRIMARY KEY,
  type       TEXT NOT NULL,
  confidence TEXT,
  ord        INTEGER NOT NULL,
  item_count INTEGER NOT NULL,
  payload    TEXT NOT NULL,
  quarantined       INTEGER NOT NULL DEFAULT 0,
  quarantine_reason TEXT,
  quarantined_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_items_ord ON items(ord);

CREATE TABLE IF NOT EXISTS tasks (
  id          TEXT PRIMARY KEY,
  model       TEXT NOT NULL,
  item_id     TEXT NOT NULL REFERENCES items(item_id),
  ord         INTEGER NOT NULL,
  state       TEXT NOT NULL,
  attempts    INTEGER NOT NULL DEFAULT 0,
  agent       TEXT,
  claimed_at  TEXT,
  not_before  TEXT,
  finished_at TEXT,
  correct     INTEGER DEFAULT 0,
  wrong       INTEGER DEFAULT 0,
  latency_ms  INTEGER,
  raw         TEXT,
  -- 思维链：Ollama `message.thinking`（或从内联 <think> 块提取），只用于调试/分析，
  -- 不参与判分；thinking_chars 是截断前的原始字符数，便于判断是否被截断。
  thinking       TEXT,
  thinking_chars INTEGER,
  -- Ollama 的 done_reason（stop / length）：length 表示生成被上下文或 token 上限截断
  done_reason TEXT,
  parsed      TEXT,
  error       TEXT,
  UNIQUE(model, item_id)
);

CREATE INDEX IF NOT EXISTS idx_tasks_pick ON tasks(model, state, not_before, ord);
CREATE INDEX IF NOT EXISTS idx_tasks_agent ON tasks(agent, state);
CREATE INDEX IF NOT EXISTS idx_tasks_state ON tasks(state);

-- 模型注册表：Agent 注册时上报 name（端点 id）+ model，服务端在这里留痕并物化任务
CREATE TABLE IF NOT EXISTS models (
  name          TEXT PRIMARY KEY,  -- Ollama tag，精确匹配
  registered_at TEXT NOT NULL      -- 首次注册时间：决定模型在页面/导出里的顺序
);

CREATE TABLE IF NOT EXISTS agents (
  name          TEXT PRIMARY KEY,
  model         TEXT NOT NULL,
  last_seen     TEXT,
  status        TEXT NOT NULL,
  note          TEXT,
  tags          TEXT,            -- 历史字段（原 /api/tags 清单），新版本不再写入/使用
  registered_at TEXT
);

CREATE TABLE IF NOT EXISTS events (
  id    INTEGER PRIMARY KEY AUTOINCREMENT,
  ts    TEXT NOT NULL,
  level TEXT NOT NULL,
  msg   TEXT NOT NULL
);

-- 模型上报的题目异常；只有 confirmed（后端结构校验通过）才隔离题目
CREATE TABLE IF NOT EXISTS item_issues (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  item_id     TEXT NOT NULL,
  model       TEXT,
  agent       TEXT,
  reported_at TEXT NOT NULL,
  status      TEXT NOT NULL,   -- confirmed / unconfirmed（旧库的 rejected 启动时迁移为 unconfirmed）
  reason      TEXT NOT NULL,
  validation  TEXT,            -- JSON：后端结构校验发现的问题列表
  raw         TEXT             -- 模型上报原文（截断）
);

CREATE INDEX IF NOT EXISTS idx_item_issues_item ON item_issues(item_id);
CREATE INDEX IF NOT EXISTS idx_item_issues_status ON item_issues(status);
"""


class Database:
    """单连接 + 可重入锁。查询直接返回 `sqlite3.Row`。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """老库补列 / 补表（item_issues、models 由 CREATE TABLE IF NOT EXISTS 处理）。"""
        existing = {row["name"] for row in self._conn.execute("PRAGMA table_info(items)")}
        for name, declaration in (
            ("quarantined", "INTEGER NOT NULL DEFAULT 0"),
            ("quarantine_reason", "TEXT"),
            ("quarantined_at", "TEXT"),
        ):
            if name not in existing:
                self._conn.execute(f"ALTER TABLE items ADD COLUMN {name} {declaration}")
        # 索引放在补列之后：v1 老库没有 quarantined 列，SCHEMA 里建索引会失败
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_items_quarantined ON items(quarantined)")

        # 老库补思维链相关列（新库已由 SCHEMA 建立）
        task_columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(tasks)")}
        for name, declaration in (
            ("thinking", "TEXT"),
            ("thinking_chars", "INTEGER"),
            ("done_reason", "TEXT"),
        ):
            if name not in task_columns:
                self._conn.execute(f"ALTER TABLE tasks ADD COLUMN {name} {declaration}")

        # 老库只有按 config.yaml 预生成的 tasks：按任务出现顺序补登记模型，
        # 保证升级后页面上的模型顺序与升级前一致。
        registered = self._conn.execute("SELECT 1 FROM models LIMIT 1").fetchone()
        if registered is None:
            rows = self._conn.execute(
                "SELECT model, MIN(rowid) AS first FROM tasks GROUP BY model ORDER BY first"
            ).fetchall()
            base = now()
            for index, row in enumerate(rows):
                self._conn.execute(
                    "INSERT OR IGNORE INTO models(name, registered_at) VALUES(?, ?)",
                    (row["model"], iso(base + timedelta(milliseconds=index))),
                )

        # 策略变更（v2.1）：模型报告不再分"拒绝"——未确认的报告也隔离停派、待人工复核。
        # 老库里的 rejected 记录一次性转为 unconfirmed 并停派对应题目；之后
        # clear_quarantine 解除的题目不会被重新隔离（状态已不再是 rejected）。
        legacy = self._conn.execute(
            "SELECT DISTINCT item_id FROM item_issues WHERE status = 'rejected'"
        ).fetchall()
        if legacy:
            migrated_at = iso(now())
            self._conn.execute("UPDATE item_issues SET status = 'unconfirmed' WHERE status = 'rejected'")
            for row in legacy:
                self._conn.execute(
                    """
                    UPDATE items
                    SET quarantined = 1,
                        quarantine_reason = COALESCE(
                            quarantine_reason, '历史模型报告（后端未确认），迁移后隔离待复核'
                        ),
                        quarantined_at = COALESCE(quarantined_at, ?)
                    WHERE item_id = ?
                    """,
                    (migrated_at, row["item_id"]),
                )
                self._conn.execute(
                    """
                    UPDATE tasks
                    SET state = 'reported',
                        error = '题目已隔离（历史模型报告，后端未确认）：迁移后停派，待人工复核',
                        finished_at = ?, claimed_at = NULL, agent = NULL
                    WHERE item_id = ? AND state IN ('pending', 'running')
                    """,
                    (migrated_at, row["item_id"]),
                )
            self._conn.execute(
                "INSERT INTO events(ts, level, msg) VALUES(?,?,?)",
                (
                    migrated_at,
                    "warn",
                    f"迁移：{len(legacy)} 个历史 rejected 报告转为 unconfirmed 并隔离停派（待复核）",
                ),
            )

        # 状态拆分（v2.2）：题目报告失败不再混在 failed 里。
        # - 上报任务：同一 model+item 在 item_issues 里有记录；
        # - 被报告停派的任务：旧版把它们的 error 写成"题目已隔离…"。
        # 执行失败（Ollama/网络/超时）保留 failed。
        migrated_failed = self._conn.execute(
            """
            UPDATE tasks
            SET state = 'reported', correct = 0, wrong = 0
            WHERE state = 'failed' AND (
                error LIKE '题目已隔离%'
                OR EXISTS (
                    SELECT 1 FROM item_issues x
                    WHERE x.item_id = tasks.item_id AND x.model = tasks.model
                )
            )
            """
        )
        if migrated_failed.rowcount:
            self._conn.execute(
                "INSERT INTO events(ts, level, msg) VALUES(?,?,?)",
                (
                    iso(now()),
                    "warn",
                    f"迁移：{int(migrated_failed.rowcount)} 条题目报告失败从 failed 拆为 reported",
                ),
            )

        # 超时语义修正（v2.3）：旧版超时会先回队，到 max_attempts 后才写 failed，
        # 且 done_reason 为空。补成 timeout，便于统计/页面把"超时"单独拆出来。
        migrated_timeouts = self._conn.execute(
            """
            UPDATE tasks SET done_reason = 'timeout'
            WHERE state = 'failed' AND done_reason IS NULL AND error LIKE '超时%'
            """
        )
        if migrated_timeouts.rowcount:
            self._conn.execute(
                "INSERT INTO events(ts, level, msg) VALUES(?,?,?)",
                (
                    iso(now()),
                    "warn",
                    f"迁移：{int(migrated_timeouts.rowcount)} 条历史超时失败补记 done_reason=timeout",
                ),
            )

        # 隔离题目下的 pending 任务修复（v2.4）：/next 会过滤 quarantined，这些任务
        # 永远领不到，但会一直算进"未完成"，表现为 Agent 反复 204、进度卡住。
        # 统一改为 reported（停派），计入已处理、不计入完成率。
        repaired_pending = self._conn.execute(
            """
            UPDATE tasks
            SET state = 'reported',
                error = '题目已隔离（历史遗留 pending 任务，迁移后停派）',
                finished_at = COALESCE(finished_at, ?),
                claimed_at = NULL, agent = NULL, not_before = NULL,
                correct = 0, wrong = 0, latency_ms = NULL, raw = NULL, parsed = NULL,
                thinking = NULL, thinking_chars = NULL, done_reason = NULL
            WHERE state = 'pending'
              AND item_id IN (SELECT item_id FROM items WHERE quarantined = 1)
            """,
            (iso(now()),),
        )
        if repaired_pending.rowcount:
            self._conn.execute(
                "INSERT INTO events(ts, level, msg) VALUES(?,?,?)",
                (
                    iso(now()),
                    "warn",
                    f"迁移：{int(repaired_pending.rowcount)} 条隔离题目下的 pending 任务改为 reported（不再空转）",
                ),
            )

    # ------------------------------------------------------------------
    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    # ------------------------------------------------------------------
    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, tuple(params))

    def executemany(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        with self._lock:
            self._conn.executemany(sql, [tuple(row) for row in rows])

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)).fetchall())

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Sequence[Any] = (), default: Any = None) -> Any:
        row = self.query_one(sql, params)
        if row is None or row[0] is None:
            return default
        return row[0]

    # ------------------------------------------------------------------
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        value = self.scalar("SELECT v FROM meta WHERE k = ?", (key,))
        return default if value is None else str(value)

    def set_meta(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            (key, str(value)),
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
