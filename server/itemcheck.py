"""题目结构校验：模型上报"题目有问题"时，由后端独立判定是否隔离。

这里只做**客观、可复现**的结构检查，不依赖模型的说法：

- 正文、题目、选项、答案是否存在且不为空；
- 选项是否被截断/污染（超长、混入答案键或其他大题内容）；
- 空格编号是否与小题/答案一一对应；
- 七选五答案是否 5 个且互不相同；
- 语法填空答案是否与空格数一致、是否整篇误标成 A/B/C/D。

只有这里确认有问题的题目才会标成 `confirmed`；**未确认（`unconfirmed`）的报告也会
按当前策略隔离停派、待人工复核**（见 `Service.report_problem`），因为 OCR 缺词、
选项截断等语义问题无法用高精度规则自动确认。`validate_item()` 的结果只用于区分
报告是「后端确认」还是「待复核」，不再决定是否继续派发。
"""

from __future__ import annotations

import re
from typing import Any

MAX_OPTION_CHARS = 200
MAX_STEM_CHARS = 500
MAX_TEXT_CHARS = 60_000
MIN_TEXT_CHARS = 40

_CONTAMINATION_MARKERS = (
    re.compile(r"\?II"),
    re.compile(r"\b\d{1,2}-\d{1,2}\s*[A-D]{4,}"),  # 1-5 CBACC 6-10 ...
    re.compile(r"(?<![\w.])\d{1,2}[.)]\s"),  # 61. / 36) 下一大题
    re.compile(r"参考\s*答案|答案\s*[:：]"),
)

ANSWER_LETTERS = ("A", "B", "C", "D")
SEVEN_LETTERS = ("A", "B", "C", "D", "E", "F", "G")


def _blank_numbers(text: str) -> list[int]:
    return [int(number) for number in re.findall(r"__(\d+)__", text)]


def _option_values(record: dict[str, Any], keys: str = "abcd") -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    for question_index, question in enumerate(record.get("question") or [], start=1):
        for key in keys:
            value = str(question.get(f"option_{key}") or "").strip()
            values.append((f"q{question_index}.{key}", value))
    return values


def _check_option(label: str, value: str, issues: list[str]) -> None:
    if not value:
        issues.append(f"empty_option:{label}")
        return
    if len(value) > MAX_OPTION_CHARS:
        issues.append(f"option_too_long:{label}={len(value)}")
        return
    for marker in _CONTAMINATION_MARKERS:
        if marker.search(value):
            issues.append(f"option_contaminated:{label}")
            return


def validate_item(record: dict[str, Any]) -> tuple[bool, list[str]]:
    """返回 (结构是否正常, 问题列表)。

    False 表示后端确认有结构问题（`confirmed`）；True 表示未发现可确认的问题
    （`unconfirmed`，仍会按策略隔离停派待复核）。
    """
    issues: list[str] = []
    record_type = str(record.get("type") or "")
    text = str(record.get("text") or "").strip()
    if not text:
        issues.append("empty_text")
    elif len(text) < MIN_TEXT_CHARS:
        issues.append(f"short_text:{len(text)}")
    elif len(text) > MAX_TEXT_CHARS:
        issues.append(f"text_too_long:{len(text)}")

    blanks = _blank_numbers(text)

    if record_type in ("reading", "cloze"):
        questions = list(record.get("question") or [])
        expected = len(questions)
        if expected == 0:
            issues.append("no_questions")
        if record_type == "reading" and not 2 <= expected <= 5:
            issues.append(f"question_count:{expected}")
        if record_type == "cloze" and not 10 <= expected <= 20:
            issues.append(f"question_count:{expected}")

        for label, value in _option_values(record):
            _check_option(label, value, issues)

        for index, question in enumerate(questions, start=1):
            answer = str(question.get("answer") or "").strip().upper()
            if answer not in ANSWER_LETTERS:
                issues.append(f"bad_answer:q{index}={answer!r}")
            stem = str(question.get("question_content") or "")
            if len(stem) > MAX_STEM_CHARS:
                issues.append(f"stem_too_long:q{index}={len(stem)}")

        if record_type == "cloze":
            if len(blanks) != expected:
                issues.append(f"blank_count:{len(blanks)}!={expected}")
            if sorted(set(blanks)) != list(range(1, expected + 1)):
                issues.append("blank_numbering")

    elif record_type == "seven choose five":
        if len(blanks) != 5:
            issues.append(f"blank_count:{len(blanks)}!=5")
        if sorted(set(blanks)) != [1, 2, 3, 4, 5]:
            issues.append("blank_numbering")
        answers = [str(answer).strip().upper() for answer in record.get("answer") or []]
        if len(answers) != 5:
            issues.append(f"answer_count:{len(answers)}!=5")
        if len(set(answers)) != len(answers):
            issues.append("duplicate_answers")
        if any(answer not in SEVEN_LETTERS for answer in answers):
            issues.append("bad_answer")
        for key in "abcdefg":
            value = str(record.get(f"option_{key}") or "").strip()
            _check_option(f"option_{key}", value, issues)

    elif record_type == "grammar_fill":
        answers = [str(answer).strip() for answer in record.get("answer") or []]
        if not answers:
            issues.append("no_answers")
        if len(blanks) != len(answers):
            issues.append(f"blank_count:{len(blanks)}!={len(answers)}")
        if answers and sorted(set(blanks)) != list(range(1, len(answers) + 1)):
            issues.append("blank_numbering")
        if answers and all(re.fullmatch(r"[A-Da-d]", answer) for answer in answers):
            issues.append("answers_are_letters")
        for index, answer in enumerate(answers, start=1):
            if not answer:
                issues.append(f"empty_answer:{index}")
            elif len(answer) > MAX_OPTION_CHARS:
                issues.append(f"answer_too_long:{index}={len(answer)}")

    else:
        issues.append(f"unknown_type:{record_type}")

    return (not issues), issues
