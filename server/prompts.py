"""提示词模板（docs/DESIGN.md §6）。

v2 起统一改用「按题号索引的 JSON 对象」，而不是数组：

    {"1":"B","2":"A",...,"20":"D"}

这样题号本身就是对齐依据，模型不需要靠"数数组长度"；同时约定：
题目结构有问题时，模型必须输出 `{"error":"..."}` 而不是硬猜。
`PROMPT_VERSION` 写进 meta，报表里用它标注口径。
"""

from __future__ import annotations

from typing import Any

PROMPT_VERSION = "2"

SYSTEM_PROMPT = (
    "You are a precise English exam answer engine.\n"
    "Output ONLY the requested JSON. No explanations, no markdown.\n"
    "Answer every question; never leave a blank.\n"
    "If the passage, options, or question numbering are structurally broken "
    "(for example missing or empty options, blank numbers that do not match the questions, "
    "duplicated questions, or text from another passage mixed in), do NOT guess: "
    'output exactly {"error":"short reason"} and nothing else. '
    "Do not report a problem just because a question is difficult."
)

_OPTION_KEYS = ("a", "b", "c", "d")


def _key_list(count: int) -> str:
    return ", ".join(f'"{index}"' for index in range(1, count + 1))


def _question_lines(record: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for index, question in enumerate(record.get("question") or [], start=1):
        stem = str(question.get("question_content") or "").strip()
        if not stem:
            stem = f"Blank __{index}__"
        lines.append(f"{index}. {stem}")
        for key in _OPTION_KEYS:
            value = str(question.get(f"option_{key}") or "").strip()
            if value:
                lines.append(f"   {key.upper()}. {value}")
    return lines


def _seven_options(record: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key in ("a", "b", "c", "d", "e", "f", "g"):
        value = str(record.get(f"option_{key}") or "").strip()
        if value:
            lines.append(f"{key.upper()}. {value}")
    return lines


def build_prompt(record: dict[str, Any]) -> tuple[str, str]:
    record_type = str(record.get("type") or "")
    text = str(record.get("text") or "").strip()
    count = len(record.get("question") or []) if record_type in ("reading", "cloze") else len(record.get("answer") or [])
    keys = _key_list(count)
    broken_hint = 'If this item is structurally broken, output {"error":"short reason"} instead of answers.'

    if record_type in ("reading", "cloze"):
        questions = "\n".join(_question_lines(record))
        prompt = (
            "Passage:\n"
            f"{text}\n\n"
            "Questions (each numbered item has its own options):\n"
            f"{questions}\n\n"
            "Return ONLY a JSON object that maps each question number to one answer letter.\n"
            f"Required keys: {keys} (exactly {count} keys, no omissions).\n"
            'Example: {"1":"B","2":"A","3":"D","4":"C"}\n'
            f"{broken_hint}"
        )
        return SYSTEM_PROMPT, prompt

    if record_type == "seven choose five":
        options = "\n".join(_seven_options(record))
        prompt = (
            "Passage (the five numbered blanks are marked __1__ to __5__):\n"
            f"{text}\n\n"
            "Options (A-G):\n"
            f"{options}\n\n"
            "Return ONLY a JSON object that maps each blank number to one distinct letter (A-G).\n"
            f"Required keys: {keys} (exactly {count} keys, no omissions).\n"
            'Example: {"1":"C","2":"A","3":"G","4":"B","5":"D"}\n'
            f"{broken_hint}"
        )
        return SYSTEM_PROMPT, prompt

    if record_type == "grammar_fill":
        prompt = (
            "Passage:\n"
            f"{text}\n\n"
            f"Fill the {count} numbered blanks (__1__ to __{count}__) with the correct word or phrase.\n"
            "Return ONLY a JSON object that maps each blank number to its answer string.\n"
            f"Required keys: {keys} (exactly {count} keys, no omissions).\n"
            'Example: {"1":"being","2":"to stop","3":"which"}\n'
            f"{broken_hint}"
        )
        return SYSTEM_PROMPT, prompt

    raise ValueError(f"未知题型：{record_type!r}")
