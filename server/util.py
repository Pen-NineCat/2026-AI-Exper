"""通用小工具：UTC 时间、百分位、文本预览。"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

TYPE_LABELS: dict[str, str] = {
    "reading": "阅读理解",
    "cloze": "完形填空",
    "seven choose five": "七选五",
    "grammar_fill": "语法填空",
}

LETTER_TYPES = ("reading", "cloze", "seven choose five")
GRAMMAR_TYPE = "grammar_fill"


def now() -> datetime:
    """当前 UTC 时间。"""
    return datetime.now(timezone.utc)


def iso(moment: datetime | None = None) -> str:
    """ISO-8601 UTC 字符串（毫秒精度，以 Z 结尾），前后端统一用它排序/展示。"""
    value = moment or now()
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def iso_after(seconds: float) -> str:
    return iso(now() + timedelta(seconds=seconds))


def iso_before(seconds: float) -> str:
    return iso(now() - timedelta(seconds=seconds))


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def seconds_since(value: str | None) -> float | None:
    """距某个 ISO 时刻的秒数；无法解析时返回 None。"""
    parsed = parse_iso(value)
    if parsed is None:
        return None
    return max(0.0, (now() - parsed).total_seconds())


def percentile(values: Iterable[int], p: float) -> int | None:
    """最近秩百分位（与 docs/FRONTEND.md 的 p50/p95 口径一致）。"""
    ordered = sorted(int(v) for v in values if v is not None)
    if not ordered:
        return None
    index = max(0, min(len(ordered) - 1, int(math.ceil(p / 100.0 * len(ordered))) - 1))
    return ordered[index]


def preview(text: Any, limit: int = 120) -> str:
    flat = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(flat) <= limit:
        return flat
    return flat[: max(0, limit - 1)] + "…"


def truncate_utf8(text: Any, limit_bytes: int) -> str:
    """按 UTF-8 字节数截断，避免把多字节字符切成半个。"""
    data = str(text or "").encode("utf-8")
    if len(data) <= limit_bytes:
        return str(text or "")
    return data[:limit_bytes].decode("utf-8", "ignore")


def type_label(record_type: str | None) -> str:
    return TYPE_LABELS.get(record_type or "", record_type or "")


def split_alternatives(gold: Any) -> list[str]:
    """`When/As` → ["When", "As"]；非字符串统一转成字符串。"""
    return [part for part in str(gold).split("/") if part != ""]
