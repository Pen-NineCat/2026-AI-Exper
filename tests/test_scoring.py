"""判分与解析单测（docs/DESIGN.md §7）。"""

from __future__ import annotations

import json

import pytest

from server.scoring import (
    correct_s0,
    correct_s1,
    correct_s2,
    detect_problem,
    extract_answers,
    grade,
    normalize_s1,
    parse_response,
    strip_wrappers,
)


def test_strip_think_and_fences():
    raw = '<think>\nsecret reasoning ["Z"]\n</think>\n```json\n["B","A"]\n```'
    assert extract_answers(strip_wrappers(raw)) == ["B", "A"]


def test_extract_first_balanced_array_with_prose():
    raw = 'Here is my answer: ["B", "A"] because the passage says so.'
    assert extract_answers(strip_wrappers(raw)) == ["B", "A"]


def test_extract_answers_object():
    assert extract_answers('{"answers": ["C", "D"]}') == ["C", "D"]


def test_numbered_object_answers():
    status, answers, _ = parse_response('{"2":"A","1":"B"}', "reading", 2)
    assert status == "ok"
    assert answers == ["B", "A"]


def test_numbered_object_missing_key_is_unparseable():
    status, answers, note = parse_response('{"1":"B"}', "reading", 2)
    assert status == "unparseable"
    assert answers == []
    assert "missing_keys" in note


def test_numbered_object_extra_key_is_unparseable():
    status, _, note = parse_response('{"1":"A","2":"B","3":"C"}', "reading", 2)
    assert status == "unparseable"
    assert "extra_keys" in note


def test_numbered_object_grammar():
    status, answers, _ = parse_response('{"1":"being","2":"to stop"}', "grammar_fill", 2)
    assert status == "ok"
    assert answers == ["being", "to stop"]


def test_detect_problem_report():
    assert detect_problem('{"error":"option_d is another passage"}') == "option_d is another passage"
    assert detect_problem('```json\n{"problem": "blank count mismatch"}\n```') == "blank count mismatch"
    assert detect_problem('{"1":"A","2":"B"}') is None
    assert detect_problem('["A","B"]') is None
    assert detect_problem("I am not sure.") is None


def test_detect_problem_uses_last_report_not_prompt_example():
    """模型常在推理里引用提示词示例 {"error":"short reason"}，真正上报在最后。"""
    raw = (
        "The instruction says I should output {\"error\":\"short reason\"}.\n"
        "Let me check the options again...\n"
        "Therefore the real reason is:\n"
        '{"error":"Options for question 3 do not fit the context"}'
    )
    assert detect_problem(raw) == "Options for question 3 do not fit the context"
    # 引用了错误示例、但最后给出了答案：按答案处理，不算题目报告
    answered = (
        "The instruction says {\"error\":\"short reason\"}, but the item looks fine.\n"
        '{"1":"A","2":"B"}'
    )
    assert detect_problem(answered) is None


def test_problem_report_is_not_an_answer():
    status, _, note = parse_response('{"error":"broken item"}', "reading", 2)
    assert status == "unparseable"
    assert note == "problem_report"


def test_parse_uses_last_object_after_quoted_example():
    """推理里引用错误示例、最后才给答案时，应解析最后的答案对象。"""
    raw = (
        "The instruction says {\"error\":\"short reason\"}, but I can answer.\n"
        '{"1":"A","2":"B"}'
    )
    status, answers, _ = parse_response(raw, "reading", 2)
    assert status == "ok"
    assert answers == ["A", "B"]


def test_extract_skips_unparseable_array():
    raw = 'example [not json] then [1,2,3]'
    assert extract_answers(raw) == [1, 2, 3]


def test_length_mismatch_is_unparseable():
    status, answers, note = parse_response('["A","B","C"]', "reading", 2)
    assert status == "unparseable"
    assert len(answers) == 3
    assert "length_mismatch" in note


def test_short_letter_fallback():
    status, answers, _ = parse_response("B, A", "reading", 2)
    assert status == "fallback"
    assert answers == ["B", "A"]


def test_long_prose_never_scanned_for_letters():
    raw = "The answer to question one is B and to question two is A. " * 5
    status, _, _ = parse_response(raw, "reading", 2)
    assert status == "unparseable"


def test_grammar_s0_s1_s2():
    assert not correct_s0("when", "When/As")
    assert correct_s1(" WHEN ", "When/As")
    assert correct_s1("as", "When/As")
    assert correct_s1("  to   stop ", "to stop")
    assert correct_s0("To stop", "to stop") is False
    assert correct_s1("To stop", "to stop")
    assert correct_s1("person’s", "person's")
    # S2 额外救回 OCR/断词
    assert not correct_s1("concerne d", "concerned")
    assert correct_s2("concerne d", "concerned")
    assert correct_s2("concerned", "concerne d")
    assert correct_s2("between", "between?us")
    # 别名表按归一化后的原样匹配；"between us" 不会被折叠成 "between"
    assert correct_s2("between us", "between?us") is False


def test_letters_case_insensitive():
    record = {
        "type": "reading",
        "text": "x",
        "question": [
            {"question_content": "q1", "option_a": "a", "option_b": "b", "answer": "B"},
            {"question_content": "q2", "option_a": "a", "option_b": "b", "answer": "A"},
        ],
    }
    result = grade('["b", "a"]', record)
    assert result["correct"] == 2
    assert result["wrong"] == 0
    assert result["parse_status"] == "ok"


def test_grade_grammar_primary_s1():
    record = {
        "type": "grammar_fill",
        "text": "He is __1__ (be) late. We plan __2__ (make) a cake.",
        "answer": ["being", "to make"],
    }
    result = grade('["Being", "to make"]', record)
    assert result["correct"] == 2
    assert [row["status"] for row in result["parsed"]["results"]] == ["correct", "correct"]

    result = grade('["being", "make"]', record)
    assert result["correct"] == 1
    assert result["parsed"]["results"][1]["status"] == "wrong"


def test_grade_unparseable_marks_all_unparsed():
    record = {"type": "cloze", "text": "x", "question": [{"answer": "A"}, {"answer": "B"}]}
    result = grade("I am not sure.", record)
    assert result["correct"] == 0
    assert result["wrong"] == 2
    assert result["parse_status"] == "unparseable"
    assert all(row["status"] == "unparsed" for row in result["parsed"]["results"])


def test_blank_answer_status():
    record = {
        "type": "grammar_fill",
        "text": "__1__",
        "answer": ["being"],
    }
    result = grade('[""]', record)
    assert result["parsed"]["results"][0]["status"] == "blank"
    assert result["correct"] == 0


def test_normalize_s1_nfkc():
    assert normalize_s1("  Ａ  Ｂ ") == "a b"
    assert normalize_s1("“Hi”") == '"hi"'
