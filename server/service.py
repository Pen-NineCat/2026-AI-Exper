"""评测业务逻辑：任务领取、结果入库、超时判失败/掉线重排、统计聚合、导出、控制。

接口层（`api_frontend.py` / `api_agent.py`）只做参数校验和 JSON 编解码，
状态机与 SQL 都在这里，方便测试直接调用（docs/DESIGN.md §3、§8）。
"""

from __future__ import annotations

import csv
import io
import json
import math
import socket
import threading
from typing import Any

from . import dataset as dataset_mod
from .config import Config
from .db import Database
from .itemcheck import validate_item
from .prompts import build_prompt
from .scoring import detect_problem, extract_thinking, grade, grammar_tiers
from .util import (
    TYPE_LABELS,
    iso,
    iso_after,
    iso_before,
    now,
    percentile,
    preview,
    seconds_since,
    truncate_utf8,
    type_label,
)

TASK_STATES = ("pending", "running", "done", "failed", "reported")
TERMINAL_STATES = ("done", "failed", "reported")
RAW_ERROR_LIMIT = 2000


def _row_to_dict(row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


class ServiceError(Exception):
    """业务校验失败（路由层转成 4xx）。"""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class Service:
    def __init__(self, config: Config, *, auto_import: bool = True) -> None:
        self.config = config
        self.db = Database(config.db_path)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self.import_info: dict[str, Any] = {}
        if auto_import:
            self.import_info = dataset_mod.import_dataset(self.db, config)
            stored_prompt = self.db.get_meta("prompt_version")
            if stored_prompt and stored_prompt != config.run.prompt_version:
                message = (
                    f"提示词版本不一致：库内 v{stored_prompt}，配置 v{config.run.prompt_version}；"
                    "新任务将使用新提示词，建议 reset 后整轮重跑"
                )
                self._event("warn", message)
                print(f"  警告：{message}")

    # ==================================================================
    # 生命周期
    # ==================================================================
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        with self.db.transaction():
            recovered = self._requeue_running(reason="服务启动：running 任务回队")
            self._event("info", f"服务启动：恢复 {recovered} 条 running 为 pending")
        self._thread = threading.Thread(target=self._maintenance_loop, name="k12-maintenance", daemon=True)
        self._thread.start()
        self._print_banner(recovered)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(1.0, self.config.run.maintenance_interval_s + 1))
        self._started = False

    def close(self) -> None:
        self.stop()
        self.db.close()

    # ==================================================================
    # 端点注册 / 心跳
    # ==================================================================
    #: 端点 id / 模型 tag 的长度上限（防止异常客户端写坏页面与导出）
    MAX_AGENT_NAME = 64
    MAX_MODEL_NAME = 128

    def _resolve_agent_model(self, name: str, model: str) -> str:
        """校验端点已注册、上报模型一致，返回库里登记的模型 id。"""
        row = self.db.query_one("SELECT model FROM agents WHERE name = ?", (name,))
        if row is None:
            raise ServiceError(f"Agent {name!r} 尚未注册（先 POST /api/agent/register）", 409)
        if row["model"] != model:
            raise ServiceError(
                f"Agent {name!r} 注册的模型是 {row['model']!r}，本次请求 {model!r}；"
                "换模型请重启 Agent 重新注册",
                409,
            )
        return row["model"]

    @staticmethod
    def _clean_registration(name: str, model: str) -> tuple[str, str]:
        name = str(name or "").strip()
        model = str(model or "").strip()
        if not name:
            raise ServiceError("Agent 必须上报 name（端点 id）", 400)
        if not model:
            raise ServiceError("Agent 必须上报 model（Ollama tag）", 400)
        if len(name) > Service.MAX_AGENT_NAME:
            raise ServiceError(f"Agent name 过长（>{Service.MAX_AGENT_NAME} 字符）", 400)
        if len(model) > Service.MAX_MODEL_NAME:
            raise ServiceError(f"model 过长（>{Service.MAX_MODEL_NAME} 字符）", 400)
        return name, model

    def _register_model(self, model: str, timestamp: str) -> None:
        """模型注册表留痕（首次注册时间决定页面/导出顺序）。"""
        self.db.execute(
            "INSERT INTO models(name, registered_at) VALUES(?, ?) ON CONFLICT(name) DO NOTHING",
            (model, timestamp),
        )

    def _ensure_tasks_for_model(self, model: str) -> int:
        """把 items 物化成该模型的任务（已存在则跳过），返回新增任务条数。"""
        cursor = self.db.execute(
            """
            INSERT OR IGNORE INTO tasks(id, model, item_id, ord, state, attempts)
            SELECT ? || '|' || item_id, ?, item_id, ord, 'pending', 0 FROM items
            """,
            (model, model),
        )
        # 注册时题目已经被其他模型隔离：这些任务永远匹配不到 /next（那里过滤
        # quarantined），如果留 pending 会让 Agent 一直收到 204、进度也永远差一截。
        # 直接落 reported，计入"已处理"但不计入完成率。
        self.db.execute(
            """
            UPDATE tasks
            SET state = 'reported',
                error = '题目已隔离（注册时已隔离，未派发）',
                finished_at = COALESCE(finished_at, ?),
                claimed_at = NULL, agent = NULL, not_before = NULL,
                correct = 0, wrong = 0, latency_ms = NULL, raw = NULL, parsed = NULL,
                thinking = NULL, thinking_chars = NULL, done_reason = NULL
            WHERE model = ? AND state = 'pending'
              AND item_id IN (SELECT item_id FROM items WHERE quarantined = 1)
            """,
            (iso(now()), model),
        )
        return int(cursor.rowcount or 0)

    def _requeue_agent_running(self, name: str, reason: str) -> int:
        cursor = self.db.execute(
            """
            UPDATE tasks
            SET state = 'pending', agent = NULL, claimed_at = NULL, error = ?
            WHERE agent = ? AND state = 'running'
            """,
            (reason, name),
        )
        return int(cursor.rowcount or 0)

    def register_agent(
        self,
        name: str,
        model: str,
        status: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Agent 自报端点 id 与模型；服务端不再预置清单，注册即生成该模型的任务。

        模型名是自由字符串：不要求出现在 `ollama /api/tags` / `ollama list` 里
        （闭源、联网模型同样适用），可用性只由心跳与真实请求结果判断。

        同一 name 以新 model 重新注册视为"该端点换了模型"：更新登记、补建新模型
        任务，并把它名下仍在 running 的旧任务收回，避免结果提交时模型不匹配。
        """
        name, model = self._clean_registration(name, model)
        timestamp = iso(now())
        with self.db.transaction():
            existing = self.db.query_one("SELECT name, model FROM agents WHERE name = ?", (name,))
            previous_model = (
                existing["model"] if existing is not None and existing["model"] != model else None
            )
            self.db.execute(
                """
                INSERT INTO agents(name, model, last_seen, status, note, registered_at)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(name) DO UPDATE SET
                    model = excluded.model,
                    last_seen = excluded.last_seen,
                    status = excluded.status,
                    note = COALESCE(excluded.note, agents.note)
                """,
                (name, model, timestamp, status or "unknown", note or "", timestamp),
            )
            self._register_model(model, timestamp)
            created = self._ensure_tasks_for_model(model)
            requeued = 0
            if previous_model is not None:
                requeued = self._requeue_agent_running(
                    name, f"Agent {name} 改注册模型（{previous_model} → {model}），任务收回"
                )
                self._event(
                    "warn",
                    f"{name} 改注册模型 {previous_model} → {model}，收回 {requeued} 条 running 任务",
                )
            elif existing is None:
                self._event("info", f"{name} 自动注册：{model}（新增 {created} 条任务）")
        return {
            "ok": True,
            "name": name,
            "model": model,
            "tasks_created": created,
            "requeued_tasks": requeued,
            "paused": self.is_paused(),
            "poll_interval_s": self.config.run.poll_interval_s,
            "server_time": timestamp,
        }

    def heartbeat(
        self,
        name: str,
        status: str | None = None,
        note: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        name = str(name or "").strip()
        row = self.db.query_one("SELECT * FROM agents WHERE name = ?", (name,))
        if row is None:
            if not model:
                raise ServiceError(f"Agent {name!r} 尚未注册，心跳必须带 model 以便自动注册", 409)
            self.register_agent(name, model, status=status, note=note)
            row = self.db.query_one("SELECT * FROM agents WHERE name = ?", (name,))
        elif model and str(model).strip() != row["model"]:
            raise ServiceError(
                f"{name} 上报的模型 {model!r} 与注册值 {row['model']!r} 不一致；"
                "换模型请重启 Agent 重新注册",
                409,
            )

        timestamp = iso(now())
        with self.db.transaction():
            self.db.execute(
                """
                UPDATE agents SET last_seen = ?,
                    status = ?,
                    note = COALESCE(?, note)
                WHERE name = ?
                """,
                (timestamp, status or row["status"], note, name),
            )
        return {
            "ok": True,
            "name": name,
            "paused": self.is_paused(),
            "server_time": timestamp,
            "poll_interval_s": self.config.run.poll_interval_s,
        }

    # ==================================================================
    # 任务领取
    # ==================================================================
    def next_task(self, name: str, model: str) -> dict[str, Any] | None:
        model = self._resolve_agent_model(name, model)
        if self.is_paused():
            return None

        with self.db.transaction():
            row = self.db.query_one(
                """
                SELECT t.id, t.item_id, t.ord, t.attempts
                FROM tasks t JOIN items i ON i.item_id = t.item_id
                WHERE t.model = ? AND t.state = 'pending' AND i.quarantined = 0
                  AND (t.not_before IS NULL OR t.not_before <= ?)
                ORDER BY t.ord ASC
                LIMIT 1
                """,
                (model, iso(now())),
            )
            if row is None:
                return None
            updated = self.db.execute(
                """
                UPDATE tasks
                SET state = 'running', agent = ?, claimed_at = ?, attempts = attempts + 1, error = NULL
                WHERE id = ? AND state = 'pending'
                """,
                (name, iso(now()), row["id"]),
            )
            if updated.rowcount != 1:
                return None
            item = self.db.query_one(
                "SELECT type, item_count, payload FROM items WHERE item_id = ?", (row["item_id"],)
            )

        record = json.loads(item["payload"])
        system, prompt = build_prompt(record)
        return {
            "task_id": row["id"],
            "item_id": row["item_id"],
            "type": item["type"],
            "item_count": item["item_count"],
            "ord": row["ord"],
            "attempts": int(row["attempts"] or 0) + 1,
            "system": system,
            "prompt": prompt,
            "answer_format": "object",
            "problem_report": True,
            "params": self.config.run.generation_params(),
            "timeout_s": self.config.run.timeout_s,
            "agent": name,
            "model": model,
        }

    # ==================================================================
    # 结果提交
    # ==================================================================
    def submit_result(
        self,
        name: str,
        task_id: str,
        raw: str | None = None,
        latency_ms: int | None = None,
        error: str | None = None,
        thinking: str | None = None,
        done_reason: str | None = None,
        timed_out: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        row = self.db.query_one(
            """
            SELECT t.*, i.type AS item_type, i.payload AS item_payload,
                   i.quarantined AS item_quarantined
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            WHERE t.id = ?
            """,
            (task_id,),
        )
        if row is None:
            return 409, {"status": "error", "error": "task not found", "task_id": task_id}

        agent_row = self.db.query_one("SELECT * FROM agents WHERE name = ?", (name,))
        if agent_row is not None and agent_row["model"] != row["model"]:
            return 409, {
                "status": "error",
                "error": f"模型不匹配：任务属于 {row['model']}，Agent {name} 注册的是 {agent_row['model']}",
                "task_id": task_id,
            }

        # name 可选（设计 §5.2 的 /result 只要求 task_id）；缺失时按任务的领取者记账
        effective_name = name or row["agent"] or ""

        # 兼容只传 done_reason=timeout、没传 timed_out 的客户端：两者都按超时处理
        timed_out = bool(timed_out) or str(done_reason or "").strip().lower() == "timeout"
        # 兼容旧版 Agent（stream=False）：它超时时只 POST 一条 ReadTimeout error，
        # 没有 timed_out/部分输出。读取超时且耗时已接近 timeout_s 的，同样按超时
        # 处理，避免旧 Agent 继续触发"回队再等 15 分钟"的旧行为。
        if not timed_out and error and latency_ms is not None:
            lowered = str(error).lower()
            near_timeout_ms = max(1000, int(self.config.run.timeout_s * 800))
            if ("readtimeout" in lowered or "read timeout" in lowered) and int(latency_ms) >= near_timeout_ms:
                timed_out = True
                error = f"生成超时（旧版 Agent 只报 ReadTimeout，无部分输出）：{error}"[:RAW_ERROR_LIMIT]

        # timed_out 必须按失败处理，绝不能用部分输出去判分（即使客户端漏传 error）
        if timed_out and not error:
            error = "生成超时：Agent 标记 timed_out 但未提供 error 说明"

        # 模型可能对同一任务先提交答案、再报告题目问题（重复领取）：
        # 报告优先，所以 done 的快速 duplicate 只对"非报告"结果生效。
        # error 优先于题目报告：超时/请求失败时 raw 里即使带了 {"error": ...}，
        # 也是部分输出，不应该被当成"题目有问题"而隔离题目。
        problem = None if error else detect_problem(raw)
        if row["state"] == "done" and problem is None:
            return 200, {
                "status": "duplicate",
                "task_id": task_id,
                "correct": row["correct"],
                "wrong": row["wrong"],
            }

        if raw is not None and len(raw.encode("utf-8")) > self.config.raw_hard_limit:
            return 413, {
                "status": "error",
                "error": f"raw 过大：{len(raw.encode('utf-8'))} bytes > {self.config.raw_hard_limit}",
                "task_id": task_id,
            }

        # 题目已被隔离（模型报告 / 人工隔离）时，在途结果不再记分，避免"停派"后
        # 仍被已经领走任务的 Agent 写成 done。
        if row["item_quarantined"]:
            return 200, {
                "status": "quarantined",
                "task_id": task_id,
                "state": row["state"],
                "error": "题目已隔离，本次结果不记分",
            }

        if error:
            return self._fail_task(
                row,
                effective_name,
                error,
                raw=raw,
                thinking=thinking,
                done_reason=done_reason,
                latency_ms=latency_ms,
                timed_out=timed_out,
            )

        # 思维链只用于调试/分析，不参与判分：优先用 Agent 从 Ollama
        # `message.thinking` 拿到的；旧版/未标注思考能力的模型把思考混在正文里，
        # 再从 `<think>` 块兜底提取。超长按 thinking_limit 截断保存（不拒收）。
        thinking_text = str(thinking or "") or extract_thinking(raw)
        thinking_chars = len(thinking_text)
        stored_thinking = truncate_utf8(thinking_text, self.config.thinking_limit) or None
        stored_done_reason = str(done_reason)[:32] if done_reason else None

        if problem is not None:
            return self.report_problem(
                row,
                effective_name,
                problem,
                raw,
                latency_ms,
                thinking=thinking_text,
                done_reason=stored_done_reason,
            )

        record = json.loads(row["item_payload"])
        result = grade(raw or "", record)
        stored_raw = truncate_utf8(raw or "", self.config.raw_limit)
        result["parsed"]["raw_chars"] = len(raw or "")
        finished_at = iso(now())

        # 最终状态必须在写事务里重新判定：另一个 Agent 可能在同一任务被收回后
        # 也领到了它；如果它先提交了结果或先报告了题目，本次结果不能再覆盖。
        with self.db.transaction():
            current = self.db.query_one(
                """
                SELECT t.state AS state, i.quarantined AS item_quarantined
                FROM tasks t JOIN items i ON i.item_id = t.item_id
                WHERE t.id = ?
                """,
                (task_id,),
            )
            if current is None:  # pragma: no cover - 任务不会在事务里消失
                return 409, {"status": "error", "error": "task not found", "task_id": task_id}
            if current["state"] == "done":
                done_row = self.db.query_one(
                    "SELECT correct, wrong FROM tasks WHERE id = ?", (task_id,)
                )
                return 200, {
                    "status": "duplicate",
                    "task_id": task_id,
                    "correct": done_row["correct"],
                    "wrong": done_row["wrong"],
                }
            if current["item_quarantined"] or current["state"] == "reported":
                return 200, {
                    "status": "quarantined",
                    "task_id": task_id,
                    "state": current["state"],
                    "error": "题目已隔离，本次结果不记分",
                }
            if current["state"] not in ("running", "pending"):
                return 200, {
                    "status": current["state"],
                    "task_id": task_id,
                    "state": current["state"],
                    "error": "任务状态已变化，本次结果不记分",
                }
            updated = self.db.execute(
                """
                UPDATE tasks
                SET state = 'done', correct = ?, wrong = ?, raw = ?, parsed = ?,
                    latency_ms = ?, finished_at = ?, error = NULL, claimed_at = NULL,
                    thinking = ?, thinking_chars = ?, done_reason = ?,
                    agent = COALESCE(agent, ?)
                WHERE id = ? AND state IN ('running', 'pending')
                  AND (SELECT quarantined FROM items WHERE item_id = tasks.item_id) = 0
                """,
                (
                    result["correct"],
                    result["wrong"],
                    stored_raw,
                    json.dumps(result["parsed"], ensure_ascii=False),
                    int(latency_ms) if latency_ms is not None else None,
                    finished_at,
                    stored_thinking,
                    thinking_chars if thinking_text else None,
                    stored_done_reason,
                    effective_name or None,
                    task_id,
                ),
            )
            if updated.rowcount != 1:  # pragma: no cover - 有 BEGIN IMMEDIATE 时不应发生
                return 200, {
                    "status": "stale",
                    "task_id": task_id,
                    "error": "任务状态已变化，本次结果不记分",
                }
            if effective_name:
                self.db.execute("UPDATE agents SET note = '' WHERE name = ?", (effective_name,))
        return 200, {
            "status": "ok",
            "task_id": task_id,
            "state": "done",
            "correct": result["correct"],
            "wrong": result["wrong"],
            "parse_status": result["parse_status"],
        }

    def report_problem(
        self,
        row,
        name: str,
        reason: str,
        raw: str | None,
        latency_ms: int | None = None,
        thinking: str | None = None,
        done_reason: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """模型上报"题目有问题"：立即停派该题，后端校验只区分 confirmed / unconfirmed。

        - `confirmed`：后端结构校验也发现问题；
        - `unconfirmed`：后端结构校验没发现可确认的问题，但按当前策略仍隔离停派，
          记录证据待人工复核（数据修复或确认题目正常后用 `clear_quarantine` 解除）。

        两种状态都会把题目 `quarantined=1`，并把该题其他模型 pending/running 的任务置
        `reported`。如果同一任务已经被另一个 Agent 写成了 `done`（掉线收回后重复领取），
        **报告优先**：该任务转为 `reported`、清掉正确/错误计数，避免同一任务同时
        "已完成"和"报告失败"。
        """
        record = json.loads(row["item_payload"])
        item_type = str(record.get("type") or "")
        is_valid, issues = validate_item(record)
        status = "confirmed" if not is_valid else "unconfirmed"
        reported_at = iso(now())
        stored_raw = truncate_utf8(raw or "", self.config.raw_limit)
        thinking_text = str(thinking or "") or extract_thinking(raw)
        thinking_chars = len(thinking_text)
        stored_thinking = truncate_utf8(thinking_text, self.config.thinking_limit) or None
        stored_done_reason = str(done_reason)[:32] if done_reason else None
        validation_json = json.dumps(issues, ensure_ascii=False)
        parsed = {
            "parse_status": "problem",
            "problem": reason,
            "validation": issues,
        }
        issue_summary = "；".join(issues[:5]) if issues else "无"
        if not is_valid:
            task_error = f"题目已隔离（后端结构校验确认）：{reason}；结构校验：{issue_summary}"
            quarantine_reason = f"{reason}；结构校验：{issue_summary}"
        else:
            task_error = (
                f"题目已隔离（模型报告，后端未确认结构问题，待人工复核）：{reason}；"
                "数据修复或确认题目正常后用 clear_quarantine 解除"
            )
            quarantine_reason = f"模型报告（后端未确认结构问题）：{reason}"
        task_error = task_error[:RAW_ERROR_LIMIT]

        with self.db.transaction():
            # 事务内重新读取：同一任务可能已被收回后另一个 Agent 领走并提交
            current = self.db.query_one(
                """
                SELECT t.state AS state, i.quarantined AS item_quarantined
                FROM tasks t JOIN items i ON i.item_id = t.item_id
                WHERE t.id = ?
                """,
                (row["id"],),
            )
            if current is None:  # pragma: no cover
                return 409, {"status": "error", "error": "task not found", "task_id": row["id"]}
            if current["state"] == "reported" or current["item_quarantined"]:
                return 200, {
                    "status": "quarantined",
                    "confirmed": not is_valid,
                    "duplicate": True,
                    "task_id": row["id"],
                    "item_id": row["item_id"],
                    "reason": reason,
                    "validation": issues,
                    "stopped_tasks": 0,
                }

            was_done = current["state"] == "done"
            self.db.execute(
                """
                INSERT INTO item_issues(item_id, model, agent, reported_at, status, reason, validation, raw)
                VALUES(?,?,?,?,?,?,?,?)
                """,
                (row["item_id"], row["model"], name or None, reported_at, status, reason[:1000], validation_json, stored_raw),
            )

            if was_done:
                # 报告优先：保留原始答案的 raw/parsed 供复核，但不再计入完成/正确率
                self.db.execute(
                    """
                    UPDATE tasks
                    SET state = 'reported', correct = 0, wrong = 0, error = ?,
                        finished_at = ?, claimed_at = NULL
                    WHERE id = ?
                    """,
                    (task_error, reported_at, row["id"]),
                )
            else:
                self.db.execute(
                    """
                    UPDATE tasks
                    SET state = 'reported', error = ?, finished_at = ?, claimed_at = NULL,
                        agent = COALESCE(agent, ?), raw = ?, parsed = ?, correct = 0, wrong = 0,
                        latency_ms = ?, thinking = ?, thinking_chars = ?, done_reason = ?
                    WHERE id = ?
                    """,
                    (
                        task_error,
                        reported_at,
                        name or None,
                        stored_raw,
                        json.dumps(parsed, ensure_ascii=False),
                        int(latency_ms) if latency_ms is not None else None,
                        stored_thinking,
                        thinking_chars if thinking_text else None,
                        stored_done_reason,
                        row["id"],
                    ),
                )

            self.db.execute(
                """
                UPDATE items
                SET quarantined = 1,
                    quarantine_reason = COALESCE(quarantine_reason, ?),
                    quarantined_at = COALESCE(quarantined_at, ?)
                WHERE item_id = ?
                """,
                (quarantine_reason[:1000], reported_at, row["item_id"]),
            )
            cursor = self.db.execute(
                """
                UPDATE tasks
                SET state = 'reported', error = ?, finished_at = ?, claimed_at = NULL, agent = NULL
                WHERE item_id = ? AND id <> ? AND state IN ('pending', 'running')
                """,
                (
                    (
                        f"题目已隔离（{row['model']} 报告，"
                        f"{'结构校验确认' if not is_valid else '后端未确认'}）：{reason}"
                    )[:RAW_ERROR_LIMIT],
                    reported_at,
                    row["item_id"],
                    row["id"],
                ),
            )
            stopped = int(cursor.rowcount or 0)
            if not is_valid:
                self._event(
                    "warn",
                    f"题目已隔离：{row['item_id']}（{item_type}），{row['model']} 报告「{reason}」，"
                    f"结构校验 {len(issues)} 项，另停派 {stopped} 条任务"
                    + ("；同题已完成的结果转为报告失败" if was_done else ""),
                )
            else:
                self._event(
                    "warn",
                    f"题目已隔离（模型报告，后端未确认）：{row['item_id']}（{item_type}），"
                    f"{row['model']} 报告「{reason}」，另停派 {stopped} 条任务；"
                    + ("同题已完成的结果转为报告失败；" if was_done else "")
                    + "数据修复或确认题目正常后用 clear_quarantine 解除",
                )

        return 200, {
            "status": "quarantined",
            "confirmed": not is_valid,
            "duplicate": False,
            "task_id": row["id"],
            "item_id": row["item_id"],
            "reason": reason,
            "validation": issues,
            "stopped_tasks": stopped,
        }

    def _fail_task(
        self,
        row,
        name: str,
        error: str,
        *,
        raw: str | None = None,
        thinking: str | None = None,
        done_reason: str | None = None,
        latency_ms: int | None = None,
        timed_out: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """记录一次失败。

        超时是例外：不再回队。超时通常意味着模型已经陷入重复输出，重排只会再浪费
        一个完整超时窗口；而且第二次领取是从零开始，拿不到第一次已生成的片段。
        因此超时一次性标记 `failed`，并把 Agent 回传的部分输出/思维链落库供分析。
        """
        attempts = int(row["attempts"] or 0)
        message = str(error)[:RAW_ERROR_LIMIT]
        if timed_out or attempts >= self.config.run.max_attempts:
            state = "failed"
            not_before = None
            finished_at = iso(now())
            level = "error"
        else:
            state = "pending"
            not_before = iso_after(self.config.run.backoff_s)
            finished_at = None
            level = "warn"

        # 部分输出也是证据：超时/失败时同样保存正文与思维链（按落库上限截断）
        thinking_text = str(thinking or "") or extract_thinking(raw)
        thinking_chars = len(thinking_text)
        stored_thinking = truncate_utf8(thinking_text, self.config.thinking_limit) or None
        stored_raw = truncate_utf8(raw or "", self.config.raw_limit) or None
        stored_done_reason = "timeout" if timed_out else (str(done_reason)[:32] if done_reason else None)
        parsed_failure = (
            json.dumps(
                {
                    "parse_status": "timeout",
                    "error": message,
                    "raw_chars": len(raw or ""),
                    "thinking_chars": thinking_chars,
                },
                ensure_ascii=False,
            )
            if timed_out
            else None
        )

        with self.db.transaction():
            # 事务内重新判定：同一任务可能已被另一个 Agent 报告（reported）或完成（done）
            current = self.db.query_one(
                """
                SELECT t.state AS state, t.done_reason AS done_reason, t.raw AS raw,
                       i.quarantined AS item_quarantined
                FROM tasks t JOIN items i ON i.item_id = t.item_id
                WHERE t.id = ?
                """,
                (row["id"],),
            )
            if current is not None and (
                current["item_quarantined"] or current["state"] in ("done", "reported")
            ):
                if current["state"] == "done":
                    done_row = self.db.query_one(
                        "SELECT correct, wrong FROM tasks WHERE id = ?", (row["id"],)
                    )
                    return 200, {
                        "status": "duplicate",
                        "task_id": row["id"],
                        "correct": done_row["correct"],
                        "wrong": done_row["wrong"],
                    }
                return 200, {
                    "status": "quarantined",
                    "task_id": row["id"],
                    "state": current["state"],
                    "error": "题目已隔离，本次失败不记入任务",
                }

            # 主机维护线程可能先一步把任务判成超时 failed（Agent 提交稍慢）。此时
            # 迟到的超时报告仍然把部分输出补进去：不改状态、不重排、不重复计时。
            if (
                current is not None
                and current["state"] == "failed"
                and timed_out
                and current["done_reason"] == "timeout"
            ):
                self.db.execute(
                    """
                    UPDATE tasks
                    SET raw = COALESCE(?, raw), parsed = COALESCE(?, parsed),
                        latency_ms = COALESCE(?, latency_ms),
                        thinking = COALESCE(?, thinking),
                        thinking_chars = COALESCE(?, thinking_chars),
                        done_reason = 'timeout'
                    WHERE id = ? AND state = 'failed'
                    """,
                    (
                        stored_raw,
                        parsed_failure,
                        int(latency_ms) if latency_ms is not None else None,
                        stored_thinking,
                        thinking_chars if thinking_text else None,
                        row["id"],
                    ),
                )
                if stored_raw or stored_thinking:
                    self._event(
                        "warn",
                        f"{row['model']} 任务超时后补收部分输出（{len(raw or '')} 字符，"
                        f"思维链 {thinking_chars} 字符）",
                    )
                return 200, {
                    "status": "error",
                    "task_id": row["id"],
                    "state": "failed",
                    "attempts": attempts,
                    "not_before": None,
                    "error": message,
                    "late": True,
                }

            updated = self.db.execute(
                """
                UPDATE tasks
                SET state = ?, error = ?, not_before = ?, finished_at = ?,
                    claimed_at = NULL, agent = NULL,
                    raw = ?, parsed = ?, latency_ms = ?,
                    thinking = ?, thinking_chars = ?, done_reason = ?
                WHERE id = ? AND state IN ('running', 'pending')
                  AND (SELECT quarantined FROM items WHERE item_id = tasks.item_id) = 0
                """,
                (
                    state,
                    message,
                    not_before,
                    finished_at,
                    stored_raw,
                    parsed_failure,
                    int(latency_ms) if latency_ms is not None else None,
                    stored_thinking,
                    thinking_chars if thinking_text else None,
                    stored_done_reason,
                    row["id"],
                ),
            )
            if updated.rowcount != 1:  # pragma: no cover - 有 BEGIN IMMEDIATE 时不应发生
                return 200, {
                    "status": "stale",
                    "task_id": row["id"],
                    "error": "任务状态已变化，本次失败未记账",
                }
            self.db.execute("UPDATE agents SET note = ? WHERE name = ?", (message, name))
            if timed_out:
                suffix = "，已标记 failed（超时，不自动重排）"
            elif state == "failed":
                suffix = "，已标记 failed"
            else:
                suffix = f"，退避 {self.config.run.backoff_s}s 后重排"
            self._event(
                level,
                f"{row['model']} 任务失败（第 {attempts} 次）：{message}{suffix}",
            )
        return 200, {
            "status": "error",
            "task_id": row["id"],
            "state": state,
            "attempts": attempts,
            "not_before": not_before,
            "error": message,
        }

    # ==================================================================
    # 维护线程：超时判失败 + 掉线 Agent 的任务收回
    # ==================================================================
    def _maintenance_loop(self) -> None:
        interval = max(1, self.config.run.maintenance_interval_s)
        while not self._stop.wait(interval):
            try:
                self.maintenance_once()
            except Exception as exc:  # pragma: no cover - 维护线程不能死
                self._event("error", f"维护线程异常：{type(exc).__name__}: {exc}")

    def maintenance_once(self) -> dict[str, int]:
        """执行一轮巡检，返回各类处理条数（测试直接调用）。"""
        result = {"timeout": 0, "offline": 0}

        with self.db.transaction():
            timed_out = self._expire_running()
            result["timeout"] = timed_out

            offline_cutoff = iso_before(self.config.run.heartbeat_timeout_s)
            agents = self.db.query(
                "SELECT name, model, last_seen FROM agents WHERE last_seen IS NOT NULL AND last_seen < ?",
                (offline_cutoff,),
            )
            offline_total = 0
            for agent in agents:
                rows = self.db.query(
                    "SELECT id, model FROM tasks WHERE agent = ? AND state = 'running'", (agent["name"],)
                )
                for task in rows:
                    self.db.execute(
                        """
                        UPDATE tasks
                        SET state = 'pending', agent = NULL, claimed_at = NULL,
                            error = ?
                        WHERE id = ?
                        """,
                        (f"Agent {agent['name']} 心跳超时（{self.config.run.heartbeat_timeout_s}s），任务收回", task["id"]),
                    )
                offline_total += len(rows)
            if offline_total:
                self._event("warn", f"{len(agents)} 台端点心跳超时，收回 {offline_total} 条 running 任务")
            result["offline"] = offline_total
        return result

    def _expire_running(self) -> int:
        """超时任务直接判执行失败，不回队。

        回队会重新消耗一个完整超时窗口，而且第二次领取拿不到第一次已经生成的
        片段。Agent 正常情况下会提前 RESULT_GRACE_S 收手并回传部分输出；这里
        处理的是 Agent 进程卡死/网络中断等完全收不到结果的情况。
        """
        timeout_s = self.config.run.timeout_s
        cutoff = iso_before(timeout_s)
        rows = self.db.query(
            "SELECT id, model, attempts FROM tasks WHERE state = 'running' AND claimed_at IS NOT NULL AND claimed_at < ?",
            (cutoff,),
        )
        if not rows:
            return 0
        finished_at = iso(now())
        for row in rows:
            message = (
                f"超时 {timeout_s}s：Agent 未在期限内回传结果（模型可能陷入重复输出），"
                "已标记执行失败，不自动重排；确认后可在页面用「重试失败」手动重跑"
            )[:RAW_ERROR_LIMIT]
            self.db.execute(
                """
                UPDATE tasks
                SET state = 'failed', finished_at = ?, agent = NULL, claimed_at = NULL,
                    not_before = NULL, error = ?, parsed = ?, done_reason = 'timeout',
                    raw = NULL, latency_ms = NULL, thinking = NULL, thinking_chars = NULL
                WHERE id = ? AND state = 'running'
                """,
                (
                    finished_at,
                    message,
                    json.dumps({"parse_status": "timeout", "error": message}, ensure_ascii=False),
                    row["id"],
                ),
            )
        self._event(
            "warn",
            f"{len(rows)} 条任务超时（>{timeout_s}s），已标记执行失败（不重排）",
        )
        return len(rows)

    def _requeue_running(self, reason: str) -> int:
        cursor = self.db.execute(
            """
            UPDATE tasks
            SET state = 'pending', agent = NULL, claimed_at = NULL,
                error = ?
            WHERE state = 'running'
            """,
            (reason,),
        )
        return int(cursor.rowcount or 0)

    # ==================================================================
    # 统计
    # ==================================================================
    def is_paused(self) -> bool:
        return self.db.get_meta("paused", "0") == "1"

    def _agent_health(self, row) -> dict[str, Any]:
        run = self.config.run
        if row is None:
            return {
                "status": "unknown",
                "online": False,
                "note": "",
                "last_seen": None,
                "last_seen_s": None,
            }
        last_seen = row["last_seen"]
        age = seconds_since(last_seen)
        note = (row["note"] or "").strip()

        # 可用性只看心跳时间与真实请求结果；不再比对 ollama /api/tags 模型清单，
        # 这样闭源、联网等不在本机 Ollama 里的模型也能正常显示为在线。
        if age is None:
            status = "unknown"
        elif age > run.heartbeat_timeout_s:
            status = "offline"
        elif age > run.degraded_after_s:
            status = "degraded"
        elif note:
            status = "degraded"
        else:
            status = "online"

        return {
            "status": status,
            "online": status != "offline",
            "note": note,
            "last_seen": last_seen,
            "last_seen_s": round(age, 1) if age is not None else None,
        }

    def _model_agent(self, rows):
        """同一模型可能有多个端点：优先选在线、心跳最新的那个代表模型状态。"""
        rank = {"online": 0, "degraded": 1, "unknown": 2, "offline": 3}
        best_row = None
        best_health = self._agent_health(None)
        best_key: tuple[Any, ...] | None = None
        for row in rows:
            health = self._agent_health(row)
            age = health["last_seen_s"]
            key = (
                rank.get(health["status"], 9),
                age if age is not None else float("inf"),
                row["name"],
            )
            if best_key is None or key < best_key:
                best_key, best_row, best_health = key, row, health
        return best_row, best_health

    def stats(self) -> dict[str, Any]:
        # 模型清单完全来自 Agent 注册（models 表），不再有 config.yaml 的预置项
        known_models = self._model_names()
        model_order = {model: index for index, model in enumerate(known_models)}

        per_model: dict[str, dict[str, Any]] = {
            model: {
                "items": 0, "done": 0, "correct": 0, "wrong": 0,
                "pending": 0, "running": 0, "failed": 0, "reported": 0, "latencies": [],
            }
            for model in known_models
        }
        per_type: dict[str, dict[str, Any]] = {
            record_type: {"items": 0, "done": 0, "correct": 0, "wrong": 0, "failed": 0, "reported": 0}
            for record_type in TYPE_LABELS
        }

        for row in self.db.query(
            """
            SELECT t.model AS model, t.state AS state,
                   COUNT(*) AS tasks,
                   SUM(i.item_count) AS items,
                   SUM(t.correct) AS correct,
                   SUM(t.wrong) AS wrong
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            GROUP BY t.model, t.state
            """
        ):
            bucket = per_model.setdefault(
                row["model"],
                {
                    "items": 0, "done": 0, "correct": 0, "wrong": 0,
                    "pending": 0, "running": 0, "failed": 0, "reported": 0, "latencies": [],
                },
            )
            count = int(row["items"] or 0)
            bucket["items"] += count
            if row["state"] == "done":
                bucket["done"] += count
                bucket["correct"] += int(row["correct"] or 0)
                bucket["wrong"] += int(row["wrong"] or 0)
            elif row["state"] in ("pending", "running", "failed", "reported"):
                bucket[row["state"]] += count

        for row in self.db.query(
            """
            SELECT t.model AS model, t.latency_ms AS latency_ms
            FROM tasks t
            WHERE t.state = 'done' AND t.latency_ms IS NOT NULL
            """
        ):
            if row["model"] in per_model:
                per_model[row["model"]]["latencies"].append(int(row["latency_ms"]))

        # 执行失败里再拆出"超时"（done_reason=timeout）：便于判断是不是模型重复输出
        timeouts_by_model: dict[str, int] = {}
        for row in self.db.query(
            """
            SELECT t.model AS model, COALESCE(SUM(i.item_count), 0) AS items
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            WHERE t.state = 'failed' AND t.done_reason = 'timeout'
            GROUP BY t.model
            """
        ):
            timeouts_by_model[str(row["model"])] = int(row["items"] or 0)

        for row in self.db.query(
            """
            SELECT i.type AS type, t.state AS state,
                   SUM(i.item_count) AS items,
                   SUM(t.correct) AS correct,
                   SUM(t.wrong) AS wrong
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            GROUP BY i.type, t.state
            """
        ):
            bucket = per_type.setdefault(
                row["type"],
                {"items": 0, "done": 0, "correct": 0, "wrong": 0, "failed": 0, "reported": 0},
            )
            count = int(row["items"] or 0)
            bucket["items"] += count
            if row["state"] == "done":
                bucket["done"] += count
                bucket["correct"] += int(row["correct"] or 0)
                bucket["wrong"] += int(row["wrong"] or 0)
            elif row["state"] in ("failed", "reported"):
                bucket[row["state"]] += count

        agent_rows = {row["name"]: row for row in self.db.query("SELECT * FROM agents")}
        running_by_agent = {
            row["agent"]: int(row["n"] or 0)
            for row in self.db.query(
                "SELECT agent, COUNT(*) AS n FROM tasks WHERE state = 'running' GROUP BY agent"
            )
        }

        models_out: list[dict[str, Any]] = []
        agents_out: list[dict[str, Any]] = []
        for model in sorted(per_model, key=lambda value: (model_order.get(value, 99), value)):
            bucket = per_model[model]
            candidates = [row for row in agent_rows.values() if row["model"] == model]
            agent_row, health = self._model_agent(candidates)
            latencies = bucket["latencies"]
            done = bucket["done"]
            failed = bucket["failed"]
            reported = bucket["reported"]
            pending = bucket["pending"]
            running = bucket["running"]
            processed = done + failed + reported
            items = bucket["items"]
            models_out.append(
                {
                    "model": model,
                    "agent": agent_row["name"] if agent_row is not None else "—",
                    "agents": [row["name"] for row in candidates],
                    "status": health["status"],
                    "online": health["status"] == "online",
                    "note": health["note"],
                    "items": items,
                    "done": done,
                    "correct": bucket["correct"],
                    "wrong": bucket["wrong"],
                    "failed": failed,
                    "reported": reported,
                    "timeouts": timeouts_by_model.get(model, 0),
                    "pending": pending,
                    "running": running,
                    "processed": processed,
                    "unfinished": pending + running,
                    "progress": (processed / items) if items else None,
                    "completion": (done / items) if items else None,
                    "accuracy": (bucket["correct"] / done) if done else None,
                    "p50_ms": percentile(latencies, 50),
                    "p95_ms": percentile(latencies, 95),
                    "mean_ms": int(sum(latencies) / len(latencies)) if latencies else None,
                }
            )

        # 端点清单同样来自注册表（含刚注册、尚未心跳的端点），按注册时间排序
        for row in sorted(
            agent_rows.values(), key=lambda item: (item["registered_at"] or "", item["name"])
        ):
            name = row["name"]
            health = self._agent_health(row)
            agents_out.append(
                {
                    "name": name,
                    "model": row["model"],
                    "status": health["status"],
                    "online": health["online"],
                    "last_seen_s": health["last_seen_s"],
                    "last_seen": health["last_seen"],
                    "note": health["note"],
                    "slots": {"used": running_by_agent.get(name, 0), "total": 1},
                }
            )

        totals = {
            key: sum(bucket[key] for bucket in per_model.values())
            for key in ("items", "done", "correct", "wrong", "pending", "running", "failed", "reported")
        }
        all_latencies = [value for bucket in per_model.values() for value in bucket["latencies"]]
        item_runs = totals["items"]
        done = totals["done"]
        total_correct = totals["correct"]
        total_wrong = totals["wrong"]
        exec_failed = totals["failed"]
        reported = totals["reported"]
        processed = done + exec_failed + reported
        unfinished = totals["pending"] + totals["running"]

        types_out = [
            {
                "type": record_type,
                "label": TYPE_LABELS[record_type],
                "items": bucket["items"],
                "done": bucket["done"],
                "correct": bucket["correct"],
                "wrong": bucket["wrong"],
                "failed": bucket["failed"],
                "reported": bucket["reported"],
                "progress": (
                    (bucket["done"] + bucket["failed"] + bucket["reported"]) / bucket["items"]
                    if bucket["items"] else None
                ),
                "completion": (bucket["done"] / bucket["items"]) if bucket["items"] else None,
                "accuracy": (bucket["correct"] / bucket["done"]) if bucket["done"] else None,
            }
            for record_type, bucket in per_type.items()
            if bucket["items"] > 0
        ]

        grammar_rows = self.db.query(
            """
            SELECT t.parsed AS parsed
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            WHERE t.state = 'done' AND i.type = 'grammar_fill' AND t.parsed IS NOT NULL
            """
        )
        parsed_list = []
        for row in grammar_rows:
            try:
                parsed_list.append(json.loads(row["parsed"]))
            except (TypeError, ValueError):
                continue

        dataset = dataset_mod.dataset_info(self.db, self.config)
        events = [
            {"ts": row["ts"], "level": row["level"], "msg": row["msg"]}
            for row in self.db.query("SELECT ts, level, msg FROM events ORDER BY id DESC LIMIT 8")
        ]

        quarantine_items = int(
            self.db.scalar("SELECT COUNT(*) FROM items WHERE quarantined = 1", default=0) or 0
        )
        quarantine_states: dict[str, tuple[int, int]] = {}
        for row in self.db.query(
            """
            SELECT t.state AS state, COUNT(*) AS tasks, SUM(i.item_count) AS item_runs
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            WHERE i.quarantined = 1
            GROUP BY t.state
            """
        ):
            quarantine_states[str(row["state"])] = (int(row["tasks"] or 0), int(row["item_runs"] or 0))
        issues = [
            {
                "id": row["id"],
                "item_id": row["item_id"],
                "model": row["model"],
                "status": row["status"],
                "reason": row["reason"],
                "reported_at": row["reported_at"],
            }
            for row in self.db.query(
                "SELECT id, item_id, model, status, reason, reported_at FROM item_issues ORDER BY id DESC LIMIT 10"
            )
        ]

        # 思维链覆盖度：确认 Agent 是否真的把思考发上来了，以及有多少条生成被截断
        thinking_totals = self.db.query_one(
            """
            SELECT COUNT(*) AS tasks, COALESCE(SUM(thinking_chars), 0) AS chars
            FROM tasks WHERE thinking IS NOT NULL AND thinking_chars IS NOT NULL
            """
        )
        generation_truncated = int(
            self.db.scalar("SELECT COUNT(*) FROM tasks WHERE done_reason = 'length'", default=0) or 0
        )

        return {
            "paused": self.is_paused(),
            "run": {
                "id": self.db.get_meta("run_id", self.config.run.id),
                "label": self.db.get_meta("run_label", self.config.run.label),
                "started_at": self.db.get_meta("run_started_at", ""),
            },
            "scope": {
                "passages": int(self.db.get_meta("scope_passages", "0") or 0),
                "items": int(self.db.get_meta("scope_items", "0") or 0),
                "models": len(per_model),
            },
            "dataset": dataset,
            "totals": {
                "item_runs": item_runs,
                "done": done,
                "correct": total_correct,
                "wrong": total_wrong,
                "failed_items": exec_failed,
                "timeout_items": sum(timeouts_by_model.values()),
                "reported_items": reported,
                "pending_items": totals["pending"],
                "running_items": totals["running"],
                "processed_items": processed,
                "unfinished": unfinished,
                "progress": (processed / item_runs) if item_runs else None,
                "completion": (done / item_runs) if item_runs else None,
                # 兼容旧字段：coverage 现在等同 completion（只含已完成）
                "coverage": (done / item_runs) if item_runs else None,
                "accuracy": (total_correct / done) if done else None,
                "latency_ms": {
                    "p50": percentile(all_latencies, 50),
                    "p95": percentile(all_latencies, 95),
                    "mean": int(sum(all_latencies) / len(all_latencies)) if all_latencies else None,
                },
            },
            "quarantine": {
                "items": quarantine_items,
                "reported_tasks": quarantine_states.get("reported", (0, 0))[0],
                "reported_item_runs": quarantine_states.get("reported", (0, 0))[1],
                "failed_tasks": quarantine_states.get("failed", (0, 0))[0],
                "failed_item_runs": quarantine_states.get("failed", (0, 0))[1],
                "done_tasks": quarantine_states.get("done", (0, 0))[0],
                "done_item_runs": quarantine_states.get("done", (0, 0))[1],
            },
            "issues": issues,
            "thinking": {
                "tasks": int(thinking_totals["tasks"] or 0) if thinking_totals else 0,
                "chars": int(thinking_totals["chars"] or 0) if thinking_totals else 0,
                "generation_truncated": generation_truncated,
            },
            "models": models_out,
            "agents": agents_out,
            "types": types_out,
            "scoring": {"grammar_fill": grammar_tiers(parsed_list)},
            "events": events,
            "server_time": iso(now()),
        }

    # ==================================================================
    # 任务查询
    # ==================================================================
    def _model_names(self) -> list[str]:
        """已注册模型，按首次注册顺序；兜底收敛库里有任务但未登记的模型。"""
        registered = [
            row["name"]
            for row in self.db.query("SELECT name FROM models ORDER BY registered_at, name")
        ]
        known = set(registered)
        extra = sorted(
            {
                str(row["model"])
                for row in self.db.query("SELECT DISTINCT model FROM tasks")
                if row["model"] not in known
            }
        )
        return registered + extra

    def _model_case(self) -> tuple[str, list[str]]:
        models = self._model_names()
        if not models:
            return "", []
        whens = " ".join("WHEN ? THEN ?" for _ in models)
        params: list[str] = []
        for index, model in enumerate(models):
            params.extend([model, str(index)])
        return f"CASE t.model {whens} ELSE 99 END", params

    def _stem_of(self, record: dict[str, Any]) -> str:
        record_type = record.get("type")
        if record_type in ("reading", "cloze"):
            questions = record.get("question") or []
            if questions:
                stem = questions[0].get("question_content") or ""
                if stem:
                    return preview(stem)
            return preview(record.get("text"))
        if record_type == "grammar_fill":
            return preview(record.get("text"))
        return "选句填空：" + preview(record.get("text"))

    def list_tasks(
        self,
        model: str | None = None,
        status: str | None = None,
        page: int = 1,
        page_size: int | None = None,
    ) -> dict[str, Any]:
        page_size = max(1, min(self.config.page_size_max, page_size or self.config.page_size))
        conditions: list[str] = []
        params: list[Any] = []
        if model:
            conditions.append("t.model = ?")
            params.append(model)
        if status == "unfinished":
            conditions.append("t.state IN ('pending', 'running')")
        elif status in TASK_STATES:
            conditions.append("t.state = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        total = int(self.db.scalar(f"SELECT COUNT(*) FROM tasks t {where}", params, default=0) or 0)
        pages = max(1, math.ceil(total / page_size))
        page = max(1, min(page, pages))
        offset = (page - 1) * page_size
        order_case, order_params = self._model_case()
        order = f"ORDER BY {order_case}, t.ord" if order_case else "ORDER BY t.model, t.ord"

        rows = self.db.query(
            f"""
            SELECT t.*, i.type AS item_type, i.item_count AS item_count, i.payload AS item_payload,
                   i.quarantined AS quarantined
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            {where}
            {order}
            LIMIT ? OFFSET ?
            """,
            [*params, *order_params, page_size, offset],
        )

        items_out = []
        for row in rows:
            try:
                record = json.loads(row["item_payload"])
            except (TypeError, ValueError):
                record = {}
            parsed: dict[str, Any] = {}
            if row["parsed"]:
                try:
                    parsed = json.loads(row["parsed"])
                except (TypeError, ValueError):
                    parsed = {}
            items_out.append(
                {
                    "task_id": row["id"],
                    "model": row["model"],
                    "item_id": row["item_id"],
                    "type": row["item_type"],
                    "type_label": type_label(row["item_type"]),
                    "ord": row["ord"],
                    "state": row["state"],
                    "attempts": row["attempts"],
                    "item_count": row["item_count"],
                    "correct": row["correct"],
                    "wrong": row["wrong"],
                    "latency_ms": row["latency_ms"],
                    "finished_at": row["finished_at"],
                    "error": row["error"],
                    "parse_status": parsed.get("parse_status"),
                    "thinking_chars": row["thinking_chars"],
                    "done_reason": row["done_reason"],
                    "quarantined": bool(row["quarantined"]),
                    "stem": self._stem_of(record),
                }
            )

        return {
            "page": page,
            "page_size": page_size,
            "pages": pages,
            "total": total,
            "model": model or "",
            "status": status or "",
            "items": items_out,
        }

    def task_detail(self, task_id: str) -> dict[str, Any] | None:
        row = self.db.query_one(
            """
            SELECT t.*, i.type AS item_type, i.item_count AS item_count,
                   i.payload AS item_payload, i.confidence AS confidence,
                   i.quarantined AS quarantined, i.quarantine_reason AS quarantine_reason
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            WHERE t.id = ?
            """,
            (task_id,),
        )
        if row is None:
            return None

        record: dict[str, Any] = {}
        if row["item_payload"]:
            try:
                record = json.loads(row["item_payload"])
            except (TypeError, ValueError):
                record = {}

        parsed: dict[str, Any] | None = None
        if row["parsed"]:
            try:
                parsed = json.loads(row["parsed"])
            except (TypeError, ValueError):
                parsed = None

        item_payload = dict(record)
        item_payload["item_count"] = row["item_count"]
        item_payload["confidence"] = row["confidence"]

        gold = dataset_mod.gold_of(record) if record else []
        raw = row["raw"]
        raw_length = (parsed or {}).get("raw_chars")
        raw_truncated = bool(raw_length and raw and len(raw) < raw_length)
        thinking = row["thinking"]
        thinking_chars = row["thinking_chars"]
        thinking_truncated = bool(
            thinking_chars and thinking and len(thinking) < int(thinking_chars)
        )

        return {
            "task_id": row["id"],
            "model": row["model"],
            "item_id": row["item_id"],
            "type": row["item_type"],
            "type_label": type_label(row["item_type"]),
            "ord": row["ord"],
            "state": row["state"],
            "attempts": row["attempts"],
            "agent": row["agent"],
            "claimed_at": row["claimed_at"],
            "not_before": row["not_before"],
            "finished_at": row["finished_at"],
            "latency_ms": row["latency_ms"],
            "correct": row["correct"],
            "wrong": row["wrong"],
            "error": row["error"],
            "item_count": row["item_count"],
            "parse_status": (parsed or {}).get("parse_status"),
            "quarantined": bool(row["quarantined"]),
            "quarantine_reason": row["quarantine_reason"],
            "scoring": "S1 主口径" if row["item_type"] == "grammar_fill" else None,
            "item": item_payload,
            "gold": gold,
            "raw": raw,
            "raw_truncated": raw_truncated,
            "thinking": thinking,
            "thinking_chars": int(thinking_chars) if thinking_chars is not None else None,
            "thinking_truncated": thinking_truncated,
            "done_reason": row["done_reason"],
            "parsed": parsed,
        }

    # ==================================================================
    # 导出
    # ==================================================================
    def export_csv(self) -> bytes:
        order_case, order_params = self._model_case()
        order = f"ORDER BY {order_case}, t.ord" if order_case else "ORDER BY t.model, t.ord"
        rows = self.db.query(
            f"""
            SELECT t.*, i.type AS item_type
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            {order}
            """,
            order_params,
        )

        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\r\n")
        writer.writerow(
            [
                "task_id", "model", "item_id", "type", "ord", "state", "q_no",
                "pred", "gold", "result", "latency_ms", "parse_status", "finished_at", "error",
            ]
        )
        for row in rows:
            parsed: dict[str, Any] = {}
            if row["parsed"]:
                try:
                    parsed = json.loads(row["parsed"])
                except (TypeError, ValueError):
                    parsed = {}
            results = parsed.get("results") or []
            if row["state"] == "done" and results:
                for entry in results:
                    writer.writerow(
                        [
                            row["id"], row["model"], row["item_id"], row["item_type"], row["ord"],
                            row["state"], entry.get("n"), entry.get("pred"), entry.get("gold"),
                            entry.get("status"), row["latency_ms"], parsed.get("parse_status"),
                            row["finished_at"], "",
                        ]
                    )
            else:
                writer.writerow(
                    [
                        row["id"], row["model"], row["item_id"], row["item_type"], row["ord"],
                        row["state"], "", "", "", row["state"], row["latency_ms"],
                        parsed.get("parse_status"), row["finished_at"], row["error"] or "",
                    ]
                )
        return b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8")

    def export_thinking_csv(self) -> bytes:
        """导出思维链（调试/分析用）：一条任务一行，`thinking` 放在最后一列。

        只导出有思维链的任务；`thinking_chars` 是截断前字符数，
        `thinking_truncated` 表示落库时被 `server.thinking_limit` 截断。
        """
        order_case, order_params = self._model_case()
        order = f"ORDER BY {order_case}, t.ord" if order_case else "ORDER BY t.model, t.ord"
        rows = self.db.query(
            f"""
            SELECT t.id AS id, t.model AS model, t.item_id AS item_id, t.state AS state,
                   t.thinking AS thinking, t.thinking_chars AS thinking_chars,
                   t.done_reason AS done_reason, t.finished_at AS finished_at,
                   i.type AS item_type
            FROM tasks t JOIN items i ON i.item_id = t.item_id
            WHERE t.thinking IS NOT NULL AND t.thinking <> ''
            {order}
            """,
            order_params,
        )

        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\r\n")
        writer.writerow(
            [
                "task_id", "model", "item_id", "type", "state", "thinking_chars",
                "thinking_truncated", "done_reason", "finished_at", "thinking",
            ]
        )
        for row in rows:
            thinking = row["thinking"] or ""
            chars = int(row["thinking_chars"] or 0)
            writer.writerow(
                [
                    row["id"], row["model"], row["item_id"], row["item_type"], row["state"],
                    chars or "", "1" if chars and len(thinking) < chars else "0",
                    row["done_reason"] or "", row["finished_at"] or "", thinking,
                ]
            )
        return b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8")

    # ==================================================================
    # 题目异常记录
    # ==================================================================
    def list_issues(
        self,
        status: str | None = None,
        page: int = 1,
        page_size: int | None = None,
    ) -> dict[str, Any]:
        page_size = max(1, min(self.config.page_size_max, page_size or self.config.page_size))
        conditions: list[str] = []
        params: list[Any] = []
        # rejected 是旧状态名（v2 早期"不隔离"策略），兼容为 unconfirmed
        requested_status = "unconfirmed" if status == "rejected" else status
        if requested_status in ("confirmed", "unconfirmed"):
            conditions.append("x.status = ?")
            params.append(requested_status)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        total = int(self.db.scalar(f"SELECT COUNT(*) FROM item_issues x {where}", params, default=0) or 0)
        pages = max(1, math.ceil(total / page_size))
        page = max(1, min(page, pages))
        rows = self.db.query(
            f"""
            SELECT x.*, i.type AS item_type, i.quarantined AS quarantined
            FROM item_issues x LEFT JOIN items i ON i.item_id = x.item_id
            {where}
            ORDER BY x.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, page_size, (page - 1) * page_size],
        )
        items_out = []
        for row in rows:
            try:
                validation = json.loads(row["validation"]) if row["validation"] else []
            except (TypeError, ValueError):
                validation = []
            items_out.append(
                {
                    "id": row["id"],
                    "item_id": row["item_id"],
                    "type": row["item_type"],
                    "type_label": type_label(row["item_type"]),
                    "model": row["model"],
                    "agent": row["agent"],
                    "status": row["status"],
                    "reason": row["reason"],
                    "validation": validation,
                    "quarantined": bool(row["quarantined"]),
                    "reported_at": row["reported_at"],
                }
            )
        return {
            "page": page,
            "page_size": page_size,
            "pages": pages,
            "total": total,
            "status": requested_status or "",
            "items": items_out,
        }

    def issues_csv(self) -> bytes:
        rows = self.db.query(
            """
            SELECT x.*, i.type AS item_type
            FROM item_issues x LEFT JOIN items i ON i.item_id = x.item_id
            ORDER BY x.id ASC
            """
        )
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\r\n")
        writer.writerow(
            ["id", "item_id", "type", "model", "agent", "status", "reason", "validation", "reported_at"]
        )
        for row in rows:
            writer.writerow(
                [
                    row["id"],
                    row["item_id"],
                    row["item_type"] or "",
                    row["model"] or "",
                    row["agent"] or "",
                    row["status"],
                    row["reason"],
                    row["validation"] or "",
                    row["reported_at"],
                ]
            )
        return b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8")

    # ==================================================================
    # 控制
    # ==================================================================
    def control(self, action: str) -> dict[str, Any]:
        action = (action or "").strip()
        timestamp = iso(now())
        affected = 0

        if action == "pause":
            with self.db.transaction():
                self.db.set_meta("paused", "1")
                self._event("info", "评测已暂停：/next 返回 204，已领任务照常做完")
        elif action == "start":
            with self.db.transaction():
                self.db.set_meta("paused", "0")
                self._event("info", "评测已继续派发")
        elif action == "retry_failed":
            with self.db.transaction():
                cursor = self.db.execute(
                    """
                    UPDATE tasks
                    SET state = 'pending', attempts = 0, error = NULL, agent = NULL,
                        claimed_at = NULL, not_before = NULL, finished_at = NULL,
                        correct = 0, wrong = 0, latency_ms = NULL, raw = NULL, parsed = NULL,
                        thinking = NULL, thinking_chars = NULL, done_reason = NULL
                    WHERE state = 'failed'
                      AND item_id NOT IN (SELECT item_id FROM items WHERE quarantined = 1)
                    """
                )
                affected = int(cursor.rowcount or 0)
                self._event("info", f"重试失败：{affected} 条任务改回 pending（已隔离题目除外）")
        elif action == "clear_quarantine":
            with self.db.transaction():
                quarantined = [row["item_id"] for row in self.db.query("SELECT item_id FROM items WHERE quarantined = 1")]
                self.db.execute(
                    "UPDATE items SET quarantined = 0, quarantine_reason = NULL, quarantined_at = NULL WHERE quarantined = 1"
                )
                if quarantined:
                    placeholders = ",".join("?" for _ in quarantined)
                    cursor = self.db.execute(
                        f"""
                        UPDATE tasks
                        SET state = 'pending', attempts = 0, error = NULL, agent = NULL,
                            claimed_at = NULL, not_before = NULL, finished_at = NULL,
                            correct = 0, wrong = 0, latency_ms = NULL, raw = NULL, parsed = NULL,
                            thinking = NULL, thinking_chars = NULL, done_reason = NULL
                        WHERE item_id IN ({placeholders}) AND state IN ('failed', 'reported')
                        """,
                        quarantined,
                    )
                    affected = int(cursor.rowcount or 0)
                self._event(
                    "info",
                    f"解除隔离：{len(quarantined)} 个题目恢复，{affected} 条任务回队（适合数据修复后重跑）",
                )
        elif action == "rescore":
            with self.db.transaction():
                rows = self.db.query(
                    """
                    SELECT t.id AS id, t.raw AS raw, i.payload AS item_payload
                    FROM tasks t JOIN items i ON i.item_id = t.item_id
                    WHERE t.state = 'done' AND t.raw IS NOT NULL
                    """
                )
                for row in rows:
                    record = json.loads(row["item_payload"])
                    result = grade(row["raw"], record)
                    result["parsed"]["raw_chars"] = len(row["raw"])
                    self.db.execute(
                        "UPDATE tasks SET correct = ?, wrong = ?, parsed = ? WHERE id = ?",
                        (
                            result["correct"],
                            result["wrong"],
                            json.dumps(result["parsed"], ensure_ascii=False),
                            row["id"],
                        ),
                    )
                    affected += 1
                self._event("info", f"重新判分：{affected} 条已完成任务（S0/S1/S2 重算）")
        else:
            raise ServiceError(
                f"未知 action: {action!r}（可用：start / pause / retry_failed / rescore / clear_quarantine）",
                400,
            )

        return {
            "ok": True,
            "action": action,
            "paused": self.is_paused(),
            "affected": affected,
            "server_time": timestamp,
        }

    # ==================================================================
    # 事件 / 启动日志
    # ==================================================================
    def _event(self, level: str, message: str) -> None:
        self.db.execute(
            "INSERT INTO events(ts, level, msg) VALUES(?,?,?)",
            (iso(now()), level, message),
        )
        self.db.execute(
            "DELETE FROM events WHERE id <= (SELECT MAX(id) - 1000 FROM events)"
        )

    def _print_banner(self, recovered: int) -> None:
        config = self.config
        passages = self.db.get_meta("scope_passages", "0")
        items = self.db.get_meta("scope_items", "0")
        models = self._model_names()
        tasks = int(self.db.scalar("SELECT COUNT(*) FROM tasks", default=0) or 0)
        urls = [f"http://127.0.0.1:{config.port}/"]
        for address in self._lan_addresses():
            urls.append(f"http://{address}:{config.port}/")
        print()
        print("  K12 英语基准评测台 · 服务端")
        print(f"  页面：     {urls[0]}")
        for url in urls[1:]:
            print(f"  局域网：   {url}")
        print(f"  数据库：   {config.db_path}")
        print(f"  数据集：   {passages} 篇 / {items} 小题")
        if models:
            print(f"  已注册：   {len(models)} 个模型（{', '.join(models)}）= {tasks} 条任务")
        else:
            print("  已注册：   暂无模型 · Agent 启动后会自动注册 name/model 并生成任务")
        predict_label = "不限" if config.run.num_predict < 0 else str(config.run.num_predict)
        think_label = "模型默认" if config.run.think is None else str(config.run.think)
        print(
            f"  提示词：   v{config.run.prompt_version} · num_ctx={config.run.num_ctx} · "
            f"num_predict={predict_label} · think={think_label}"
        )
        print(f"  超时/重试：{config.run.timeout_s}s · 最多 {config.run.max_attempts} 次 · 退避 {config.run.backoff_s}s")
        quarantined = int(self.db.scalar("SELECT COUNT(*) FROM items WHERE quarantined = 1", default=0) or 0)
        if quarantined:
            print(f"  已隔离：   {quarantined} 个题目（数据修复后可用 clear_quarantine 解除）")
        print(f"  启动恢复： {recovered} 条 running 回 pending")
        if self.import_info.get("declared_sha256") and self.import_info.get("sha256") != self.import_info.get("declared_sha256"):
            print("  警告：数据集 sha256 与 docs/exclusions.json 声明值不一致，请确认数据集版本")
        print()

    @staticmethod
    def _lan_addresses() -> list[str]:
        addresses: set[str] = set()
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                address = info[4][0]
                if not address.startswith("127."):
                    addresses.add(address)
        except OSError:  # pragma: no cover
            pass
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("8.8.8.8", 80))
                addresses.add(probe.getsockname()[0])
        except OSError:  # pragma: no cover
            pass
        return sorted(address for address in addresses if address and not address.startswith("127."))
