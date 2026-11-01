"""数据集导入：final_dataset/dataset.json → items。

规则（docs/DESIGN.md §1、§4、§7）：

- 剔除 `docs/exclusions.json` 里的 17 条问题记录，剩 709 篇 / 4,379 小题；
- `items.ord` 用 `sha256(seed + item_id)` 洗一次，所有模型共用同一顺序；
- 导入只落 `items`，**不预生成任务**：模型与任务由 Agent 注册时上报的
  `model` 决定，服务端按模型把 `items` 物化成任务（任务 ID `f"{model}|{item_id}"`）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import Config
from .db import Database
from .util import now, iso, type_label


class DatasetError(RuntimeError):
    """数据集/剔除文件不可用。"""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gold_of(record: dict[str, Any]) -> list[Any]:
    """一篇语篇的标准答案数组（顺序与小题一致）。"""
    if record.get("type") in ("reading", "cloze"):
        return [question.get("answer") for question in record.get("question") or []]
    return list(record.get("answer") or [])


def item_count_of(record: dict[str, Any]) -> int:
    if record.get("type") in ("reading", "cloze"):
        return len(record.get("question") or [])
    return len(record.get("answer") or [])


def load_dataset(config: Config) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取数据集并剔除问题记录，返回 (保留记录, 数据集信息)。"""
    dataset_path = config.dataset_path
    if not dataset_path.exists():
        raise DatasetError(f"找不到数据集：{dataset_path}")

    try:
        records = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - 数据文件损坏
        raise DatasetError(f"数据集不是合法 JSON：{exc}") from exc
    if not isinstance(records, list):
        raise DatasetError("dataset.json 顶层应为数组")

    excluded_ids: set[str] = set()
    exclude_payload: dict[str, Any] = {}
    if config.exclude_file.exists():
        exclude_payload = json.loads(config.exclude_file.read_text(encoding="utf-8")) or {}
        excluded_ids = {str(entry.get("id")) for entry in exclude_payload.get("items") or []}

    kept = [record for record in records if str(record.get("id")) not in excluded_ids]
    actual_sha = file_sha256(dataset_path)
    declared_sha = str(exclude_payload.get("dataset_sha256") or "")

    kept.sort(key=lambda record: hashlib.sha256((config.seed + str(record["id"])).encode("utf-8")).hexdigest())
    kept = [record for record in kept if item_count_of(record) > 0]

    info = {
        "name": config.dataset_name,
        "sha256": actual_sha,
        "declared_sha256": declared_sha,
        "records_total": len(records),
        "excluded_passages": len(excluded_ids),
        "excluded_items": int(exclude_payload.get("excluded_items") or 0),
        "kept_passages": len(kept),
        "kept_items": sum(item_count_of(record) for record in kept),
        "prompt_version": config.run.prompt_version,
        "seed": config.seed,
        "exclude_file": str(config.exclude_file),
    }
    return kept, info


def import_dataset(db: Database, config: Config, *, force: bool = False) -> dict[str, Any]:
    records, info = load_dataset(config)

    existing_items = int(db.scalar("SELECT COUNT(*) FROM items", default=0) or 0)
    existing_tasks = int(db.scalar("SELECT COUNT(*) FROM tasks", default=0) or 0)
    existing_sha = db.get_meta("dataset_sha256")
    if existing_items and not force:
        info["imported"] = False
        info["reason"] = "db_not_empty"
        info["db_dataset_sha256"] = existing_sha
        info["db_tasks"] = existing_tasks
        info["db_items"] = existing_items
        return info

    with db.transaction():
        if force:
            db.execute("DELETE FROM tasks")
            db.execute("DELETE FROM items")
            db.execute("DELETE FROM events")
            db.execute("DELETE FROM agents")
            db.execute("DELETE FROM models")
            db.execute("DELETE FROM item_issues")
            db.execute("DELETE FROM meta")

        db.executemany(
            "INSERT INTO items(item_id, type, confidence, ord, item_count, payload) VALUES(?,?,?,?,?,?)",
            [
                (
                    str(record["id"]),
                    str(record["type"]),
                    record.get("qa_confidence"),
                    order,
                    item_count_of(record),
                    json.dumps(record, ensure_ascii=False),
                )
                for order, record in enumerate(records, start=1)
            ],
        )

        imported_at = iso(now())
        meta_values = {
            "paused": "0",
            "dataset_name": info["name"],
            "dataset_sha256": info["sha256"],
            "dataset_declared_sha256": info["declared_sha256"],
            "excluded_passages": info["excluded_passages"],
            "excluded_items": info["excluded_items"],
            "scope_passages": info["kept_passages"],
            "scope_items": info["kept_items"],
            "seed": config.seed,
            "prompt_version": info["prompt_version"],
            "imported_at": imported_at,
            "run_id": config.run.id,
            "run_label": config.run.label,
            "run_started_at": imported_at,
        }
        for key, value in meta_values.items():
            db.execute("INSERT INTO meta(k, v) VALUES(?, ?)", (key, str(value)))

        levels = {"reading": 0, "cloze": 0, "seven choose five": 0, "grammar_fill": 0}
        for record in records:
            levels[record["type"]] = levels.get(record["type"], 0) + 1
        db.execute(
            "INSERT INTO events(ts, level, msg) VALUES(?,?,?)",
            (
                iso(now()),
                "info",
                "数据集导入完成：{passages} 篇 / {items} 小题（{detail}）；"
                "任务将在 Agent 注册模型时自动生成".format(
                    passages=info["kept_passages"],
                    items=info["kept_items"],
                    detail=" / ".join(
                        f"{type_label(name)} {count}" for name, count in levels.items() if count
                    ),
                ),
            ),
        )

    info["imported"] = True
    info["tasks"] = 0
    info["models"] = 0
    return info


def dataset_info(db: Database, config: Config) -> dict[str, Any]:
    """给 /api/stats 的 dataset 字段。"""
    return {
        "name": db.get_meta("dataset_name", config.dataset_name),
        "sha256": db.get_meta("dataset_sha256", ""),
        "prompt_version": db.get_meta("prompt_version", config.run.prompt_version),
        "excluded_passages": int(db.get_meta("excluded_passages", "0") or 0),
        "excluded_items": int(db.get_meta("excluded_items", "0") or 0),
        "passages": int(db.get_meta("scope_passages", "0") or 0),
        "items": int(db.get_meta("scope_items", "0") or 0),
        # 模型完全由 Agent 注册决定，不再读 config.yaml
        "models": int(db.scalar("SELECT COUNT(*) FROM models", default=0) or 0),
        "quarantined_items": int(db.scalar("SELECT COUNT(*) FROM items WHERE quarantined = 1", default=0) or 0),
    }
