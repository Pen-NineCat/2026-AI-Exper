"""独立题目结构校验器：只对客观缺陷判 False（应隔离）。"""

from __future__ import annotations

from server.itemcheck import validate_item


def reading(**overrides):
    record = {
        "type": "reading",
        "text": "Tom went to the park and saw a friendly dog. He played with it all afternoon.",
        "question": [
            {
                "question_content": "Where did Tom go?",
                "option_a": "The park",
                "option_b": "The school",
                "option_c": "The zoo",
                "option_d": "The shop",
                "answer": "A",
            },
            {
                "question_content": "What did he see?",
                "option_a": "A cat",
                "option_b": "A dog",
                "option_c": "A bird",
                "option_d": "A fish",
                "answer": "B",
            },
        ],
        "qa_confidence": "High",
    }
    record.update(overrides)
    return record


def cloze():
    text = " ".join(f"My friend is __{index}__ and loves books." for index in range(1, 11))
    return {
        "type": "cloze",
        "text": text,
        "question": [
            {
                "option_a": "teacher",
                "option_b": "doctor",
                "option_c": "driver",
                "option_d": "cook",
                "answer": "A",
            }
            for _ in range(10)
        ],
    }


def test_valid_records_pass():
    assert validate_item(reading()) == (True, [])
    assert validate_item(cloze()) == (True, [])


def test_contaminated_option_is_flagged():
    record = reading()
    record["question"][1]["option_d"] = "A dog. " + "next passage " * 100
    ok, issues = validate_item(record)
    assert ok is False
    assert any(issue.startswith("option_too_long") for issue in issues)


def test_empty_option_is_flagged():
    record = reading()
    record["question"][0]["option_c"] = ""
    ok, issues = validate_item(record)
    assert ok is False
    assert "empty_option:q1.c" in issues


def test_cloze_blank_count_mismatch_is_flagged():
    record = cloze()
    record["text"] = "My mother is a __1__ and she loves books."
    ok, issues = validate_item(record)
    assert ok is False
    assert any(issue.startswith("blank_count") for issue in issues)


def test_grammar_letter_answers_are_flagged():
    record = {
        "type": "grammar_fill",
        "text": "He is __1__ late and __2__ a cake.",
        "answer": ["A", "B"],
    }
    ok, issues = validate_item(record)
    assert ok is False
    assert "answers_are_letters" in issues


def test_seven_duplicate_answers_are_flagged():
    record = {
        "type": "seven choose five",
        "text": " __1__ __2__ __3__ __4__ __5__ ",
        **{f"option_{key}": f"Option {key.upper()}" for key in "abcdefg"},
        "answer": ["A", "A", "C", "D", "E"],
    }
    ok, issues = validate_item(record)
    assert ok is False
    assert "duplicate_answers" in issues


def test_answer_key_contamination_in_option_is_flagged():
    record = reading()
    record["question"][0]["option_a"] = "The park 1-5 CBACC 6-10 BACAC"
    ok, issues = validate_item(record)
    assert ok is False
    assert any(issue.startswith("option_contaminated") for issue in issues)
