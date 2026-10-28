#!/usr/bin/env python3
"""K12 英语基准评测台 — 前端 mock 后端（仅标准库）。

只实现设计文档 §5.1 的五个前端接口，用来在真实后端就绪前驱动
`web/` 单页；同时读取真实 `final_dataset/dataset.json`，所以明细抽屉里
看到的是真实语篇、题干与标准答案，判分结果是合成出来的。

启动：
    python mock/mock_server.py                 # http://127.0.0.1:8010
    python mock/mock_server.py --port 8010 --simulate
    python mock/mock_server.py --host 0.0.0.0  # 让同一局域网的其他机器看

--simulate 会每秒把 pending 任务推成 running / done，方便观察 2s 轮询刷新。
数据全部在内存里，退出即丢弃，不写库。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import sys
import threading
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
DATASET_PATH = ROOT / "final_dataset" / "dataset.json"
EXCLUSIONS_PATH = ROOT / "docs" / "exclusions.json"

SEED = "k12-2026-11-baseline"
PAGE_SIZE_DEFAULT = 50
PAGE_SIZE_MAX = 200
RAW_LIMIT = 64 * 1024

MODELS = [
    {"agent": "laptop-1", "model": "llama3.1:8b", "frac": 1.00},
    {"agent": "laptop-2", "model": "deepseek-r1:14b", "frac": 0.85},
    {"agent": "laptop-3", "model": "qwen3.8:27b", "frac": 0.59},
]

BASE_ACCURACY = {
    "llama3.1:8b": 0.56,
    "deepseek-r1:14b": 0.70,
    "qwen3.8:27b": 0.64,
}

TYPE_DELTA = {
    "reading": -0.015,
    "cloze": 0.005,
    "seven choose five": -0.02,
    "grammar_fill": 0.14,
}

LATENCY_MEDIAN = {
    "llama3.1:8b": 9200,
    "deepseek-r1:14b": 14600,
    "qwen3.8:27b": 22400,
}

TYPE_LABELS = {
    "reading": "阅读理解",
    "cloze": "完形填空",
    "seven choose five": "七选五",
    "grammar_fill": "语法填空",
}

LETTER_TYPES = ("reading", "cloze", "seven choose five")

S2_ALIASES = {
    "concerne d": "concerned",
    "between?us": "between",
}

LOCK = threading.RLock()
ITEMS: dict[str, dict] = {}
TASKS: dict[str, dict] = {}
EVENTS: list[dict] = []
AGENTS: list[dict] = []
META = {"paused": False, "prompt_version": "1"}
DATASET_INFO: dict = {}
SIM_RNG = random.Random(20261118)


# ---------------------------------------------------------------------------
# 时间 / 序列化小工具
# ---------------------------------------------------------------------------

def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def preview(text: str, limit: int = 120) -> str:
    flat = re.sub(r"\s+", " ", str(text or "")).strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# 判分（S0/S1/S2 的简化实现，够 mock 用）
# ---------------------------------------------------------------------------

def norm_s1(value) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def s1_candidates(gold: str) -> list[str]:
    parts = [norm_s1(piece) for piece in str(gold).split("/")]
    return [p for p in parts if p]


def correct_s0(pred, gold) -> bool:
    return pred is not None and str(pred) == str(gold)


def correct_s1(pred, gold) -> bool:
    if pred is None:
        return False
    return norm_s1(pred) in s1_candidates(gold)


def correct_s2(pred, gold) -> bool:
    if correct_s1(pred, gold):
        return True
    if pred is None:
        return False
    text = norm_s1(pred).rstrip("。.,;:!?")
    text = S2_ALIASES.get(text, text)
    return text in s1_candidates(gold)


# ---------------------------------------------------------------------------
# 数据装载
# ---------------------------------------------------------------------------

def gold_of(record: dict) -> list:
    if record["type"] in ("reading", "cloze"):
        return [question["answer"] for question in record["question"]]
    return list(record["answer"])


def item_count_of(record: dict) -> int:
    if record["type"] in ("reading", "cloze"):
        return len(record["question"])
    return len(record["answer"])


def load_dataset() -> None:
    if not DATASET_PATH.exists():
        raise SystemExit(f"找不到数据集：{DATASET_PATH}")

    records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    excluded_payload = json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8"))
    excluded = {entry["id"] for entry in excluded_payload.get("items", [])}
    kept = [record for record in records if record["id"] not in excluded]

    kept.sort(key=lambda record: hashlib.sha256((SEED + record["id"]).encode("utf-8")).hexdigest())
    for order, record in enumerate(kept, start=1):
        ITEMS[record["id"]] = {
            "item_id": record["id"],
            "type": record["type"],
            "ord": order,
            "item_count": item_count_of(record),
            "confidence": record.get("qa_confidence"),
            "payload": record,
        }

    DATASET_INFO.update(
        {
            "name": "final_dataset",
            "sha256": excluded_payload.get("dataset_sha256", ""),
            "prompt_version": META["prompt_version"],
            "excluded_passages": excluded_payload.get("excluded_passages", 0),
            "excluded_items": excluded_payload.get("excluded_items", 0),
            "records_total": len(records),
        }
    )

    total_items = sum(item["item_count"] for item in ITEMS.values())
    print(f"数据集：{len(records)} 条记录，排除 {len(excluded)} 条，保留 {len(ITEMS)} 篇 / {total_items} 小题")
    if total_items != 4379:
        print(f"⚠ 小题数 {total_items} ≠ 设计值 4379，请检查 exclusions.json")


def accuracy_for(rng: random.Random, model: str, record_type: str) -> float:
    value = BASE_ACCURACY.get(model, 0.6) + TYPE_DELTA.get(record_type, 0)
    return min(0.95, max(0.25, value + rng.uniform(-0.04, 0.04)))


def correct_variant(rng: random.Random, gold: str) -> str:
    base = rng.choice([piece for piece in str(gold).split("/")] or [str(gold)])
    roll = rng.random()
    if roll < 0.10:
        return base.upper()          # S0 会判错、S1 判对
    if roll < 0.15:
        return "  " + base + " "     # S1 归一化掉空白
    return base


def wrong_answer(rng: random.Random, record: dict, gold: str) -> str:
    if record["type"] in LETTER_TYPES:
        pool = "ABCDEFG" if record["type"] == "seven choose five" else "ABCD"
        choices = [letter for letter in pool if letter.upper() != str(gold).upper()]
        return rng.choice(choices)

    base = rng.choice([piece for piece in str(gold).split("/")] or [str(gold)])
    mutations = [base.upper(), base.capitalize(), base + "s", "to " + base]
    if len(base) > 4:
        mutations.append(base[:-1])
    for candidate in mutations:
        if not correct_s1(candidate, gold):
            return candidate
    return base + "x"


def gen_latency(rng: random.Random, model: str) -> int:
    median = LATENCY_MEDIAN.get(model, 12000)
    return int(max(1200, rng.lognormvariate(math.log(median), 0.45)))


def make_result(rng: random.Random, entry: dict, item: dict) -> dict:
    record = item["payload"]
    gold = gold_of(record)
    accuracy = accuracy_for(rng, entry["model"], record["type"])
    unparseable = rng.random() < 0.012

    answers: list = []
    results: list[dict] = []
    correct_count = 0

    for index, expected in enumerate(gold):
        if unparseable:
            answers.append("")
            results.append({"n": index + 1, "pred": "", "gold": expected, "status": "unparsed"})
            continue
        roll = rng.random()
        if roll < accuracy:
            predicted = correct_variant(rng, expected) if record["type"] == "grammar_fill" else str(expected)
            status = "correct" if correct_s1(predicted, expected) else "wrong"
        elif roll < accuracy + 0.01:
            predicted = ""
            status = "blank"
        else:
            predicted = wrong_answer(rng, record, expected)
            status = "wrong"
        answers.append(predicted)
        results.append({"n": index + 1, "pred": predicted, "gold": expected, "status": status})
        if status == "correct":
            correct_count += 1

    if unparseable:
        raw = "Let me work through the passage. " * 4 + "The answers appear to be A, B, C and D."
        parse_status = "unparseable"
    else:
        payload = json.dumps(answers, ensure_ascii=False)
        raw = f"```json\n{payload}\n```" if rng.random() < 0.08 else payload
        parse_status = "ok"

    return {
        "correct": correct_count,
        "wrong": len(gold) - correct_count,
        "raw": raw[:RAW_LIMIT],
        "parsed": {"parse_status": parse_status, "answers": answers, "results": results},
        "latency_ms": gen_latency(rng, entry["model"]),
    }


def apply_result(task: dict, result: dict, agent_name: str | None = None) -> None:
    task["state"] = "done"
    task["correct"] = result["correct"]
    task["wrong"] = result["wrong"]
    task["raw"] = result["raw"]
    task["parsed"] = result["parsed"]
    task["latency_ms"] = result["latency_ms"]
    task["error"] = None
    task["finished_at"] = iso(time.time())
    task["agent"] = agent_name or task.get("agent") or "laptop-1"
    task["attempts"] = max(1, int(task.get("attempts") or 0))
    task["claimed_at"] = None
    task["claim_epoch"] = None


def build_tasks() -> None:
    rng = random.Random(20261118)
    now = time.time()
    ordered_items = sorted(ITEMS.values(), key=lambda item: item["ord"])

    for entry in MODELS:
        model = entry["model"]
        total = len(ordered_items)
        done_count = int(round(total * entry["frac"]))
        running_count = 0 if entry["frac"] >= 1 else rng.choice([1, 1, 2])
        failed_count = 0 if entry["frac"] >= 1 else rng.choice([1, 2, 3])

        for item in ordered_items:
            task_id = f"{model}|{item['item_id']}"
            TASKS[task_id] = {
                "task_id": task_id,
                "model": model,
                "item_id": item["item_id"],
                "ord": item["ord"],
                "state": "pending",
                "attempts": 0,
                "agent": None,
                "claimed_at": None,
                "claim_epoch": None,
                "not_before": None,
                "finished_at": None,
                "correct": 0,
                "wrong": 0,
                "latency_ms": None,
                "raw": None,
                "parsed": None,
                "error": None,
            }

        # 已完成的按 ord 顺序均匀铺在过去几小时里
        for position, item in enumerate(ordered_items[:done_count]):
            task = TASKS[f"{model}|{item['item_id']}"]
            apply_result(task, make_result(rng, entry, item))
            span = 6 * 3600
            task["finished_at"] = iso(now - span + span * (position + 1) / max(1, done_count))
            task["attempts"] = 1

        offset = done_count
        for index in range(running_count):
            item = ordered_items[offset + index]
            task = TASKS[f"{model}|{item['item_id']}"]
            task["state"] = "running"
            task["agent"] = entry["agent"]
            task["claimed_at"] = iso(now - 20 - 10 * index)
            task["claim_epoch"] = now - 20 - 10 * index
            task["attempts"] = 1
        offset += running_count

        errors = [
            "Ollama 连接失败：connection refused (127.0.0.1:11434)",
            "模型返回 500：model requires more system memory than is available",
            "超时 900s，任务被主机收回并重排",
        ]
        for index in range(failed_count):
            item = ordered_items[offset + index]
            task = TASKS[f"{model}|{item['item_id']}"]
            task["state"] = "failed"
            task["attempts"] = 3
            task["error"] = errors[index % len(errors)]
            task["agent"] = entry["agent"]
        offset += failed_count

        # 少量任务处于退避期
        for index in range(offset, min(offset + 3, total)):
            item = ordered_items[index]
            task = TASKS[f"{model}|{item['item_id']}"]
            task["not_before"] = iso(now + 25 + index)
            task["attempts"] = 1

    print(f"任务：{len(TASKS)} 条（{len(MODELS)} 模型 × {len(ITEMS)} 篇）")


def build_agents() -> None:
    now = time.time()
    specs = [
        ("laptop-1", "llama3.1:8b", "online", 2, ""),
        ("laptop-2", "deepseek-r1:14b", "online", 1, ""),
        ("laptop-3", "qwen3.8:27b", "degraded", 42, "单条 96s · 模型已加载"),
    ]
    for name, model, status, seen_ago, note in specs:
        AGENTS.append(
            {
                "name": name,
                "model": model,
                "status": status,
                "last_seen_epoch": now - seen_ago,
                "note": note,
                "slots": {"used": 1, "total": 1},
            }
        )


def build_events() -> None:
    now = time.time()
    rows = [
        (120, "info", "服务启动：恢复 3 条 running 为 pending"),
        (330, "info", "qwen3.8:27b 领取任务 #2841"),
        (540, "warn", "qwen3.8:27b 超时 1 条，已回待跑（attempts=2）"),
        (780, "info", "laptop-2 心跳恢复，继续派发"),
        (900, "warn", "deepseek-r1:14b 结果提交失败（HTTP 500），Agent 原地重试成功"),
        (1200, "info", "数据集导入完成：709 篇 / 4,379 小题，生成 13,137 条任务"),
        (1500, "info", "已跳过 17 条问题记录（13,137 = 4,379 × 3）"),
        (1800, "error", "qwen3.8:27b 一次请求失败：model requires more system memory"),
        (2400, "info", "run 2026-11 基线开始，prompt_version=1，num_ctx=16384"),
        (3000, "info", "laptop-1 / llama3.1:8b 注册成功，模型清单 3 个 tag"),
    ]
    for seconds_ago, level, message in rows:
        EVENTS.append({"ts": iso(now - seconds_ago), "level": level, "msg": message})
    EVENTS.sort(key=lambda event: event["ts"], reverse=True)


def add_event(level: str, message: str) -> None:
    EVENTS.append({"ts": iso(time.time()), "level": level, "msg": message})
    if len(EVENTS) > 300:
        del EVENTS[:-300]


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------

def percentile(values: list[int], p: float):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(math.ceil(p / 100 * len(ordered))) - 1))
    return ordered[index]


def grammar_scoring() -> dict:
    stats = {"s0": [0, 0], "s1": [0, 0], "s2": [0, 0]}
    for task in TASKS.values():
        item = ITEMS[task["item_id"]]
        if item["type"] != "grammar_fill" or task["state"] != "done":
            continue
        parsed = task.get("parsed") or {}
        answers = parsed.get("answers") or []
        gold = gold_of(item["payload"])
        for index, expected in enumerate(gold):
            predicted = answers[index] if index < len(answers) else None
            stats["s0"][1] += 1
            stats["s1"][1] += 1
            stats["s2"][1] += 1
            if correct_s0(predicted, expected):
                stats["s0"][0] += 1
            if correct_s1(predicted, expected):
                stats["s1"][0] += 1
            if correct_s2(predicted, expected):
                stats["s2"][0] += 1
    return {
        "grammar_fill": {
            tier: (values[0] / values[1] if values[1] else None)
            for tier, values in stats.items()
        }
    }


def build_stats() -> dict:
    now = time.time()
    per_model = {
        entry["model"]: {
            "items": 0, "done": 0, "correct": 0, "wrong": 0,
            "latencies": [], "pending": 0, "running": 0, "failed": 0, "reported": 0,
        }
        for entry in MODELS
    }
    per_type = {
        record_type: {"items": 0, "done": 0, "correct": 0, "wrong": 0, "failed": 0, "reported": 0}
        for record_type in TYPE_LABELS
    }
    all_latencies: list[int] = []

    for task in TASKS.values():
        item = ITEMS[task["item_id"]]
        count = item["item_count"]
        model_bucket = per_model[task["model"]]
        type_bucket = per_type[item["type"]]
        model_bucket["items"] += count
        type_bucket["items"] += count

        if task["state"] == "done":
            model_bucket["done"] += count
            model_bucket["correct"] += task["correct"]
            model_bucket["wrong"] += task["wrong"]
            type_bucket["done"] += count
            type_bucket["correct"] += task["correct"]
            type_bucket["wrong"] += task["wrong"]
            if task["latency_ms"]:
                model_bucket["latencies"].append(task["latency_ms"])
                all_latencies.append(task["latency_ms"])
        elif task["state"] == "running":
            model_bucket["running"] += count
        elif task["state"] == "failed":
            model_bucket["failed"] += count
            type_bucket["failed"] += count
        elif task["state"] == "reported":
            model_bucket["reported"] += count
            type_bucket["reported"] += count
        else:
            model_bucket["pending"] += count

    agents_by_name = {agent["name"]: agent for agent in AGENTS}
    models_out = []
    for entry in MODELS:
        bucket = per_model[entry["model"]]
        agent = agents_by_name.get(entry["agent"], {})
        done = bucket["done"]
        processed = done + bucket["failed"] + bucket["reported"]
        models_out.append(
            {
                "model": entry["model"],
                "agent": entry["agent"],
                "status": agent.get("status", "unknown"),
                "online": agent.get("status") == "online",
                "note": agent.get("note") or "",
                "items": bucket["items"],
                "done": done,
                "correct": bucket["correct"],
                "wrong": bucket["wrong"],
                "failed": bucket["failed"],
                "reported": bucket["reported"],
                "timeouts": 0,
                "pending": bucket["pending"],
                "running": bucket["running"],
                "processed": processed,
                "unfinished": bucket["pending"] + bucket["running"],
                "progress": (processed / bucket["items"]) if bucket["items"] else None,
                "completion": (done / bucket["items"]) if bucket["items"] else None,
                "accuracy": (bucket["correct"] / done) if done else None,
                "p50_ms": percentile(bucket["latencies"], 50),
                "p95_ms": percentile(bucket["latencies"], 95),
                "mean_ms": int(sum(bucket["latencies"]) / len(bucket["latencies"])) if bucket["latencies"] else None,
            }
        )

    types_out = []
    for record_type, bucket in per_type.items():
        done = bucket["done"]
        types_out.append(
            {
                "type": record_type,
                "label": TYPE_LABELS[record_type],
                "items": bucket["items"],
                "done": done,
                "correct": bucket["correct"],
                "wrong": bucket["wrong"],
                "failed": bucket["failed"],
                "reported": bucket["reported"],
                "progress": (
                    (done + bucket["failed"] + bucket["reported"]) / bucket["items"]
                    if bucket["items"] else None
                ),
                "completion": (done / bucket["items"]) if bucket["items"] else None,
                "accuracy": (bucket["correct"] / done) if done else None,
            }
        )

    total_items = sum(bucket["items"] for bucket in per_model.values())
    total_done = sum(bucket["done"] for bucket in per_model.values())
    total_correct = sum(bucket["correct"] for bucket in per_model.values())
    total_wrong = sum(bucket["wrong"] for bucket in per_model.values())
    total_failed = sum(bucket["failed"] for bucket in per_model.values())
    total_reported = sum(bucket["reported"] for bucket in per_model.values())
    total_pending = sum(bucket["pending"] for bucket in per_model.values())
    total_running = sum(bucket["running"] for bucket in per_model.values())
    total_processed = total_done + total_failed + total_reported

    agents_out = []
    for agent in AGENTS:
        online = agent["status"] != "offline"
        if agent["status"] == "online":
            # mock 没有真的 Agent 在跑：每次请求前把在线端点的心跳刷到 2s 前
            agent["last_seen_epoch"] = now - 2
        elif agent["status"] == "degraded":
            # 降级端点保持在设计里的"心跳 30–60s"区间
            agent["last_seen_epoch"] = now - 42
        agents_out.append(
            {
                "name": agent["name"],
                "model": agent["model"],
                "status": agent["status"],
                "online": online,
                "last_seen_s": max(0, round(now - agent["last_seen_epoch"], 1)) if online else None,
                "last_seen": iso(agent["last_seen_epoch"]),
                "note": agent.get("note") or "",
                "slots": agent.get("slots"),
            }
        )

    recent_events = sorted(EVENTS, key=lambda event: event["ts"], reverse=True)[:8]

    paused = bool(META["paused"])

    return {
        "paused": paused,
        "run": {"id": "mock-2026-11", "label": "2026-11 基线 · mock", "started_at": iso(now - 6 * 3600)},
        "scope": {
            "passages": len(ITEMS),
            "items": total_items // max(1, len(MODELS)),
            "models": len(MODELS),
        },
        "dataset": DATASET_INFO,
        "totals": {
            "item_runs": total_items,
            "done": total_done,
            "correct": total_correct,
            "wrong": total_wrong,
            "failed_items": total_failed,
            "timeout_items": 0,
            "reported_items": total_reported,
            "pending_items": total_pending,
            "running_items": total_running,
            "processed_items": total_processed,
            "unfinished": total_pending + total_running,
            "progress": (total_processed / total_items) if total_items else None,
            "completion": (total_done / total_items) if total_items else None,
            "accuracy": (total_correct / total_done) if total_done else None,
            "coverage": (total_done / total_items) if total_items else None,
            "latency_ms": {
                "p50": percentile(all_latencies, 50),
                "p95": percentile(all_latencies, 95),
                "mean": int(sum(all_latencies) / len(all_latencies)) if all_latencies else None,
            },
        },
        "models": models_out,
        "agents": agents_out,
        "types": types_out,
        "scoring": grammar_scoring(),
        "events": recent_events,
        "server_time": iso(now),
    }


# ---------------------------------------------------------------------------
# 任务查询
# ---------------------------------------------------------------------------

def stem_of(item: dict) -> str:
    record = item["payload"]
    record_type = record["type"]
    if record_type in ("reading", "cloze"):
        question = record["question"][0]
        return question.get("question_content") or preview(record["text"])
    if record_type == "grammar_fill":
        return preview(record["text"])
    return "选句填空：" + preview(record["text"])


def task_summary(task: dict) -> dict:
    item = ITEMS[task["item_id"]]
    parsed = task.get("parsed") or {}
    return {
        "task_id": task["task_id"],
        "model": task["model"],
        "item_id": task["item_id"],
        "type": item["type"],
        "type_label": TYPE_LABELS.get(item["type"], item["type"]),
        "ord": item["ord"],
        "state": task["state"],
        "attempts": task["attempts"],
        "item_count": item["item_count"],
        "correct": task["correct"],
        "wrong": task["wrong"],
        "latency_ms": task["latency_ms"],
        "finished_at": task["finished_at"],
        "error": task["error"],
        "parse_status": parsed.get("parse_status"),
        "stem": stem_of(item),
    }


def query_tasks(query: dict) -> dict:
    model = (query.get("model") or [""])[0]
    status = (query.get("status") or [""])[0]
    try:
        page = max(1, int((query.get("page") or ["1"])[0]))
    except ValueError:
        page = 1
    try:
        page_size = min(PAGE_SIZE_MAX, max(1, int((query.get("page_size") or [str(PAGE_SIZE_DEFAULT)])[0])))
    except ValueError:
        page_size = PAGE_SIZE_DEFAULT

    model_order = {entry["model"]: index for index, entry in enumerate(MODELS)}
    rows = []
    for task in TASKS.values():
        if model and task["model"] != model:
            continue
        if status == "unfinished":
            if task["state"] not in ("pending", "running"):
                continue
        elif status and task["state"] != status:
            continue
        rows.append(task)

    rows.sort(key=lambda task: (model_order.get(task["model"], 99), task["ord"]))
    total = len(rows)
    pages = max(1, math.ceil(total / page_size))
    page = min(page, pages)
    start = (page - 1) * page_size
    slice_rows = rows[start:start + page_size]

    return {
        "page": page,
        "page_size": page_size,
        "pages": pages,
        "total": total,
        "model": model,
        "status": status,
        "items": [task_summary(task) for task in slice_rows],
    }


def task_detail(task_id: str):
    task = TASKS.get(task_id)
    if not task:
        return None
    item = ITEMS[task["item_id"]]
    record = item["payload"]
    gold = gold_of(record)

    item_payload = dict(record)
    item_payload["item_count"] = item["item_count"]
    item_payload["confidence"] = item.get("confidence")

    return {
        "task_id": task["task_id"],
        "model": task["model"],
        "item_id": task["item_id"],
        "type": item["type"],
        "type_label": TYPE_LABELS.get(item["type"], item["type"]),
        "ord": item["ord"],
        "state": task["state"],
        "attempts": task["attempts"],
        "agent": task["agent"],
        "claimed_at": task["claimed_at"],
        "not_before": task["not_before"],
        "finished_at": task["finished_at"],
        "latency_ms": task["latency_ms"],
        "correct": task["correct"],
        "wrong": task["wrong"],
        "error": task["error"],
        "item_count": item["item_count"],
        "parse_status": (task.get("parsed") or {}).get("parse_status"),
        "scoring": "S1 主口径" if item["type"] == "grammar_fill" else None,
        "item": item_payload,
        "gold": gold,
        "raw": task["raw"],
        "raw_truncated": bool(task["raw"] and len(task["raw"]) > RAW_LIMIT),
        "parsed": task["parsed"],
    }


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------

def csv_bytes() -> bytes:
    model_order = {entry["model"]: index for index, entry in enumerate(MODELS)}
    rows = sorted(TASKS.values(), key=lambda task: (model_order.get(task["model"], 99), task["ord"]))

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(
        ["task_id", "model", "item_id", "type", "ord", "state", "q_no",
         "pred", "gold", "result", "latency_ms", "parse_status", "finished_at", "error"]
    )

    for task in rows:
        item = ITEMS[task["item_id"]]
        parsed = task.get("parsed") or {}
        results = parsed.get("results") or []
        if task["state"] == "done" and results:
            for entry in results:
                writer.writerow(
                    [task["task_id"], task["model"], task["item_id"], item["type"], item["ord"],
                     task["state"], entry.get("n"), entry.get("pred"), entry.get("gold"),
                     entry.get("status"), task["latency_ms"], parsed.get("parse_status"),
                     task["finished_at"], ""]
                )
        else:
            writer.writerow(
                [task["task_id"], task["model"], task["item_id"], item["type"], item["ord"],
                 task["state"], "", "", "", task["state"], task["latency_ms"],
                 parsed.get("parse_status"), task["finished_at"], task["error"] or ""]
            )

    return b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# 控制
# ---------------------------------------------------------------------------

def control(action: str) -> tuple[int, dict]:
    now = time.time()
    affected = 0

    with LOCK:
        if action == "pause":
            META["paused"] = True
            add_event("info", "评测已暂停：/next 返回 204，已领任务照常做完")
        elif action == "start":
            META["paused"] = False
            add_event("info", "评测已继续派发")
        elif action == "retry_failed":
            for task in TASKS.values():
                if task["state"] == "failed":
                    task["state"] = "pending"
                    task["attempts"] = 0
                    task["error"] = None
                    task["not_before"] = None
                    task["agent"] = None
                    affected += 1
            add_event("info", f"重试失败：{affected} 条任务改回 pending")
        elif action == "rescore":
            for task in TASKS.values():
                if task["state"] != "done":
                    continue
                results = []
                answers = []
                parsed = task.get("parsed") or {}
                gold = gold_of(ITEMS[task["item_id"]]["payload"])
                for index, expected in enumerate(gold):
                    raw_answers = parsed.get("answers") or []
                    predicted = raw_answers[index] if index < len(raw_answers) else None
                    answers.append(predicted)
                    if predicted is None:
                        status = "unparsed"
                    elif correct_s1(predicted, expected):
                        status = "correct"
                    else:
                        status = "wrong"
                    results.append({"n": index + 1, "pred": predicted, "gold": expected, "status": status})
                correct = sum(1 for entry in results if entry["status"] == "correct")
                task["correct"] = correct
                task["wrong"] = len(gold) - correct
                parsed["results"] = results
                parsed.setdefault("parse_status", "ok")
                parsed["answers"] = answers
                task["parsed"] = parsed
                affected += 1
            add_event("info", f"重新判分：{affected} 条已完成任务（S0/S1/S2 重算）")
        else:
            return 400, {"error": f"未知 action: {action}", "allowed": ["start", "pause", "retry_failed", "rescore"]}

    return 200, {
        "ok": True,
        "action": action,
        "paused": bool(META["paused"]),
        "affected": affected,
        "server_time": iso(now),
    }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class Handler(SimpleHTTPRequestHandler):
    server_version = "K12Mock/0.1"
    verbose = False

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path.startswith("/api/"):
            try:
                self.route_get(path, parse_qs(parsed.query))
            except Exception as exc:  # noqa: BLE001 - mock 里直接回错误体
                self.send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/control":
            self.send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError) as exc:
            self.send_json(400, {"error": f"请求体不是合法 JSON: {exc}"})
            return
        action = str(payload.get("action") or "")
        status, body = control(action)
        self.send_json(status, body)

    def route_get(self, path: str, query: dict) -> None:
        if path == "/api/stats":
            with LOCK:
                payload = build_stats()
            self.send_json(200, payload)
        elif path == "/api/tasks":
            with LOCK:
                payload = query_tasks(query)
            self.send_json(200, payload)
        elif path.startswith("/api/tasks/"):
            task_id = unquote(path[len("/api/tasks/"):])
            with LOCK:
                detail = task_detail(task_id) if task_id else None
            if detail is None:
                self.send_json(404, {"error": "task not found", "task_id": task_id})
            else:
                self.send_json(200, detail)
        elif path == "/api/export.csv":
            with LOCK:
                body = csv_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="k12_bench_export.csv"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_json(404, {"error": "not found"})

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        if self.verbose:
            super().log_message(fmt, *args)


# ---------------------------------------------------------------------------
# 模拟推进
# ---------------------------------------------------------------------------

def simulate(stop: threading.Event) -> None:
    """每秒推进一点：running 做完、pending 被领取。"""
    while not stop.wait(1.0):
        with LOCK:
            if META["paused"]:
                continue
            now = time.time()
            for agent in AGENTS:
                if agent["status"] == "offline":
                    continue
                if agent["status"] == "degraded":
                    # 降级端点的"心跳 30–60s"区间保持稳定，别被模拟线程刷成 0s
                    agent["last_seen_epoch"] = now - 42
                else:
                    agent["last_seen_epoch"] = now
                model = agent["model"]

                for task in [t for t in TASKS.values() if t["model"] == model and t["state"] == "running"]:
                    claimed = task.get("claim_epoch") or now
                    if now - claimed < 2.5:
                        continue
                    item = ITEMS[task["item_id"]]
                    entry = next(m for m in MODELS if m["model"] == model)
                    apply_result(task, make_result(SIM_RNG, entry, item), agent["name"])
                    if SIM_RNG.random() < 0.08:
                        add_event("info", f"{model} 完成 #{task['ord']}（{item['item_count']} 小题）")

                busy = any(t["model"] == model and t["state"] == "running" for t in TASKS.values())
                if busy:
                    continue
                candidates = [
                    t for t in TASKS.values()
                    if t["model"] == model and t["state"] == "pending"
                    and (not t["not_before"] or t["not_before"] <= iso(now))
                ]
                if not candidates:
                    continue
                task = min(candidates, key=lambda t: t["ord"])
                task["state"] = "running"
                task["agent"] = agent["name"]
                task["claimed_at"] = iso(now)
                task["claim_epoch"] = now
                task["attempts"] = int(task["attempts"] or 0) + 1


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="K12 英语基准评测台 mock 后端")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8010, help="监听端口（默认 8010，避开生产的 8000）")
    parser.add_argument("--simulate", action="store_true", help="每秒推进任务，方便看轮询刷新")
    parser.add_argument("--verbose", action="store_true", help="打印每个 HTTP 请求")
    args = parser.parse_args()

    load_dataset()
    build_tasks()
    build_agents()
    build_events()

    Handler.verbose = args.verbose
    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=str(WEB_DIR)))
    server.daemon_threads = True

    stop = threading.Event()
    if args.simulate:
        threading.Thread(target=simulate, args=(stop,), daemon=True).start()

    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    print("")
    print("  K12 英语基准评测台 · mock 后端")
    print(f"  页面：{url}/")
    print(f"  接口：{url}/api/stats  {url}/api/tasks?model=&status=&page=1")
    print(f"  静态：{WEB_DIR}")
    print(f"  任务：{len(TASKS)} 条；模拟推进：{'开' if args.simulate else '关'}")
    print("  Ctrl+C 退出（数据只在内存里）")
    print("")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n再见。")
    finally:
        stop.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
