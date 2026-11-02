"""判分：解析 + 语法填空 S0/S1/S2（docs/DESIGN.md §7）。

v2 起模型按题号返回 JSON 对象 `{"1":"B","2":"A",...}`，也兼容旧的数组和
`{"answers": [...]}`：

- 解析：去代码围栏 / `<think>` 思考块 → 取第一个平衡 JSON 结构 → 长度/键集合必须
  等于小题数；只有响应 < 200 字符且提取数量正好相等时才做字母/字符串回退；
  仍失败记 `unparseable`，全错。
- 题目结构异常：模型返回 `{"error":"..."}` 由 `detect_problem()` 识别，交给服务端
  做独立结构校验，不当作答案。
- 字母题（阅读/完形/七选五）按去空白、大小写不敏感比较。
- 语法填空以 S1 为主口径：NFKC、合并空白、小写、弯引号→直引号、`/` 拆开任一命中；
  S2 额外去尾部标点、忽略单空格断词、应用 OCR 别名表，只用于敏感性分析。
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from .dataset import gold_of
from .util import split_alternatives

THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
THINK_CONTENT_RE = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", re.IGNORECASE | re.DOTALL)
THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*")
TRAILING_PUNCT_RE = re.compile(r"[\s。.,;:!?，；：！？'\"]+$")

LETTER_POOL = "ABCDEFGH"

#: 模型"题目有问题"上报对象的键
PROBLEM_KEYS = ("error", "problem", "invalid")

#: S2 别名表：数据集里 OCR/断词产生的标准答案写法 → 正常写法
S2_ALIASES: dict[str, str] = {
    "concerne d": "concerned",
    "between?us": "between",
    "sitting?a brand new iphone 4?sit": "sitting",
}


# ---------------------------------------------------------------------------
# 归一化
# ---------------------------------------------------------------------------

def normalize_s1(value: Any) -> str:
    text = unicodedata.normalize("NFKC", "" if value is None else str(value))
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("\u00a0", " ")
    )
    return re.sub(r"\s+", " ", text).strip().lower()


def normalize_s2(value: Any) -> str:
    text = normalize_s1(value)
    # 别名表按"原始归一化"键匹配（如 between?us），再清 ? 与尾部标点
    text = S2_ALIASES.get(text, text)
    text = text.replace("?", "")
    return TRAILING_PUNCT_RE.sub("", text)


def _variants(value: Any, normalizer) -> set[str]:
    base = normalizer(value)
    variants = {base, base.replace(" ", "")}
    stripped = TRAILING_PUNCT_RE.sub("", base)
    variants.add(stripped)
    return {item for item in variants if item}


def _gold_variants(gold: Any, normalizer) -> set[str]:
    variants: set[str] = set()
    for alternative in split_alternatives(gold):
        variants |= _variants(alternative, normalizer)
    return variants


def correct_s0(pred: Any, gold: Any) -> bool:
    """原始字符串完全相等（对照组）。"""
    if pred is None:
        return False
    return str(pred) == str(gold)


def correct_s1(pred: Any, gold: Any) -> bool:
    """S1 主口径：去空白、大小写不敏感、`/` 拆开任一命中。"""
    if pred is None or str(pred).strip() == "":
        return False
    return normalize_s1(pred) in _gold_variants(gold, normalize_s1)


def correct_s2(pred: Any, gold: Any) -> bool:
    """S2 宽松口径：S1 + 去尾部标点 + 忽略单空格断词 + 别名表。"""
    if pred is None or str(pred).strip() == "":
        return False
    return bool(_variants(pred, normalize_s2) & _gold_variants(gold, normalize_s2))


def correct_letter(pred: Any, gold: Any) -> bool:
    if pred is None:
        return False
    return str(pred).strip().upper() == str(gold).strip().upper()


def is_correct(pred: Any, gold: Any, item_type: str, tier: str = "s1") -> bool:
    if item_type == "grammar_fill":
        if tier == "s0":
            return correct_s0(pred, gold)
        if tier == "s2":
            return correct_s2(pred, gold)
        return correct_s1(pred, gold)
    return correct_letter(pred, gold)


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------

def strip_wrappers(raw: Any) -> str:
    """去 `…` 思考块、代码围栏，去首尾空白。"""
    text = "" if raw is None else str(raw)
    text = THINK_BLOCK_RE.sub(" ", text)
    text = THINK_TAG_RE.sub(" ", text)
    text = FENCE_RE.sub(" ", text)
    text = text.replace("```", " ").replace("~~~", " ")
    return text.strip()


def extract_thinking(raw: Any) -> str:
    """从内联 `<think>…</think>` 输出里提取思维链。

    新版 Ollama 对思考模型会把思维链放在 `message.thinking` 单独返回；旧版/未标注
    思考能力的模型仍会把 `<think>` 块混在正文里。服务端在 `thinking` 为空时用它
    兜底，保证两种形态都能落库分析（`raw` 保持原样，判分前仍会剥离思考块）。
    """
    text = "" if raw is None else str(raw)
    blocks = [match.group(1).strip() for match in THINK_CONTENT_RE.finditer(text)]
    return "\n\n".join(block for block in blocks if block)


def _balanced_json_end(text: str, start: int, opener: str, closer: str) -> int | None:
    """从 `start` 开始找匹配的闭合位置（跳过字符串里的括号）。"""
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return index
    return None


def _balanced_json(text: str, opener: str, closer: str) -> Any:
    """找第一个能解析的平衡 JSON 结构（跳过字符串里的括号）。"""
    start = text.find(opener)
    while start != -1:
        end = _balanced_json_end(text, start, opener, closer)
        if end is not None:
            try:
                return json.loads(text[start : end + 1])
            except (ValueError, TypeError):
                pass
        start = text.find(opener, start + 1)
    return None


def _iter_balanced_json(text: str, opener: str, closer: str):
    """按出现顺序产出所有顶层平衡 JSON 结构（不进入已解析对象的内部）。"""
    start = text.find(opener)
    while start != -1:
        end = _balanced_json_end(text, start, opener, closer)
        if end is None:
            return
        try:
            yield json.loads(text[start : end + 1])
        except (ValueError, TypeError):
            start = text.find(opener, start + 1)
            continue
        start = text.find(opener, end + 1)


def extract_answers(text: str) -> list[Any] | None:
    """第一个平衡 JSON 数组；或 `{"answers": [...]}`（v1 格式，继续兼容）。"""
    value = _balanced_json(text, "[", "]")
    if isinstance(value, list):
        return value
    value = _balanced_json(text, "{", "}")
    if isinstance(value, dict):
        for key in ("answers", "answer", "Answers"):
            candidate = value.get(key)
            if isinstance(candidate, list):
                return candidate
    return None


def detect_problem(raw: Any) -> str | None:
    """识别模型的结构异常上报：`{"error": "..."}` / problem / invalid。

    返回原因字符串；不是上报则返回 None。真正的"是否隔离"由服务端独立校验决定。

    注意：模型可能先大段推理、甚至在推理里引用提示词的示例
    `{"error":"short reason"}`，真正的输出在最后。因此这里只看**最后一个**顶层
    JSON 对象；如果最后输出的是答案对象，就不算上报，避免把提示词示例/中间草稿
    当成最终原因。
    """
    text = strip_wrappers(raw)
    if not text:
        return None
    last: Any = None
    for value in _iter_balanced_json(text, "{", "}"):
        last = value
    if not isinstance(last, dict):
        return None
    for key in PROBLEM_KEYS:
        if key not in last:
            continue
        reason = last[key]
        if isinstance(reason, (dict, list)):
            reason = json.dumps(reason, ensure_ascii=False)
        reason = str(reason or "").strip()
        if reason:
            return reason[:1000]
    return None


def _numbered_answers(value: dict[str, Any], count: int) -> tuple[list[str] | None, str]:
    """v2：`{"1": "B", ..., "20": "D"}`，键必须恰好是 1..count。"""
    mapping: dict[int, str] = {}
    for key, item in value.items():
        key_text = str(key).strip()
        if not re.fullmatch(r"\d+", key_text):
            return None, f"non_numeric_key:{key_text[:20]}"
        mapping[int(key_text)] = _coerce(item)

    expected = set(range(1, count + 1))
    actual = set(mapping)
    if actual == expected:
        return [mapping[index] for index in range(1, count + 1)], ""

    parts: list[str] = []
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        parts.append(f"missing_keys:{missing[:8]}")
    if extra:
        parts.append(f"extra_keys:{extra[:8]}")
    return None, ";".join(parts) or "key_mismatch"


def _fallback_letters(text: str) -> list[str]:
    return [letter.upper() for letter in re.findall(r"(?<![A-Za-z])([A-Ga-g])(?![A-Za-z])", text)]


def _fallback_strings(text: str) -> list[str]:
    matches = re.findall(r'"([^"\n]*)"|\'([^\'\n]*)\'', text)
    values = [(first or second).strip() for first, second in matches]
    return [value for value in values if value]


def _coerce(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).strip()


def parse_response(raw: Any, item_type: str, count: int) -> tuple[str, list[str], str]:
    """返回 (parse_status, answers, note)。

    parse_status ∈ ok / fallback / unparseable。v2 编号对象要求键恰好是 1..count；
    缺键/多键算解析失败（与设计"长度必须等于小题数"一致，不做自动补空）。
    """
    text = strip_wrappers(raw)
    if not text:
        return "unparseable", [], "empty_response"

    answers: list[str] = []
    note = "no_json"
    object_seen = False

    array_value = _balanced_json(text, "[", "]")
    if isinstance(array_value, list):
        answers = [_coerce(item) for item in array_value]
        if len(answers) == count:
            return "ok", answers, ""
        note = f"length_mismatch:{len(answers)}!={count}"
    else:
        # 模型可能先引用提示词示例/中间草稿，再给最终 JSON；取最后一个顶层对象
        object_value = None
        for candidate in _iter_balanced_json(text, "{", "}"):
            object_value = candidate
        if isinstance(object_value, dict):
            object_seen = True
            if detect_problem(text) is not None:
                return "unparseable", [], "problem_report"
            if isinstance(object_value.get("answers"), list):
                answers = [_coerce(item) for item in object_value["answers"]]
                if len(answers) == count:
                    return "ok", answers, ""
                note = f"length_mismatch:{len(answers)}!={count}"
            else:
                numbered, numbered_note = _numbered_answers(object_value, count)
                if numbered is not None:
                    return "ok", numbered, ""
                answers = []
                note = numbered_note

    # 回退：仅当响应很短、且提取数量正好相等（避免在长解释里扫字母）。
    # 结构化对象缺键不参与回退，否则会把键/选项误当成答案。
    if not object_seen and len(str(raw or "")) < 200:
        fallback = _fallback_letters(text) if item_type != "grammar_fill" else _fallback_strings(text)
        if len(fallback) == count and count > 0:
            return "fallback", fallback, note

    return "unparseable", answers, note


# ---------------------------------------------------------------------------
# 判分
# ---------------------------------------------------------------------------

def grade(raw: Any, record: dict[str, Any]) -> dict[str, Any]:
    """对一条任务输出判分，返回可直接写进 tasks.parsed 的结构。"""
    item_type = str(record.get("type") or "")
    gold = gold_of(record)
    parse_status, answers, note = parse_response(raw, item_type, len(gold))

    parsed_ok = parse_status in ("ok", "fallback")
    results: list[dict[str, Any]] = []
    correct = 0

    for index, expected in enumerate(gold):
        pred = answers[index] if parsed_ok and index < len(answers) else None
        if not parsed_ok:
            status = "unparsed"
        elif pred is None or str(pred).strip() == "":
            status = "blank"
        elif is_correct(pred, expected, item_type):
            status = "correct"
        else:
            status = "wrong"
        if status == "correct":
            correct += 1
        results.append(
            {
                "n": index + 1,
                "pred": pred if pred is not None else "",
                "gold": expected,
                "status": status,
            }
        )

    payload: dict[str, Any] = {
        "parse_status": parse_status,
        "answers": answers,
        "results": results,
    }
    if note:
        payload["parse_note"] = note
    return {
        "correct": correct,
        "wrong": len(gold) - correct,
        "parse_status": parse_status,
        "parsed": payload,
    }


def grammar_tiers(parsed_list: list[dict[str, Any]]) -> dict[str, float | None]:
    """按 S0/S1/S2 重算语法填空正确率（只传已完成的语法填空任务）。

    每项形如 `{"answers": [...], "results": [{"n", "gold"}, ...]}`；
    用 results 里的 gold 而不是重新读 items，保持与落库判分完全一致。
    """
    tiers = {"s0": [0, 0], "s1": [0, 0], "s2": [0, 0]}
    for parsed in parsed_list:
        record_answers = (parsed or {}).get("answers") or []
        for entry in (parsed or {}).get("results") or []:
            gold = entry.get("gold")
            index = int(entry.get("n", 1)) - 1
            pred = record_answers[index] if index < len(record_answers) else None
            for tier, check in (("s0", correct_s0), ("s1", correct_s1), ("s2", correct_s2)):
                tiers[tier][1] += 1
                if check(pred, gold):
                    tiers[tier][0] += 1
    return {
        tier: (values[0] / values[1] if values[1] else None) for tier, values in tiers.items()
    }
