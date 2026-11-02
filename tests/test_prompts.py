"""v2 提示词：按题号返回 JSON 对象，并约定题目异常上报。"""

from __future__ import annotations

from server.prompts import SYSTEM_PROMPT, build_prompt


def _reading(count=2):
    return {
        "type": "reading",
        "text": "Tom went to the park and saw a friendly dog.",
        "question": [
            {
                "question_content": f"Question {index}?",
                "option_a": "A",
                "option_b": "B",
                "option_c": "C",
                "option_d": "D",
                "answer": "A",
            }
            for index in range(1, count + 1)
        ],
    }


def test_v2_reading_prompt_uses_numbered_object():
    system, prompt = build_prompt(_reading(4))
    assert "JSON object" in prompt
    assert 'Required keys: "1", "2", "3", "4"' in prompt
    assert "exactly 4 keys" in prompt
    assert '{"error":"short reason"}' in prompt
    assert '"error":"short reason"' in system
    assert "never leave a blank" in system


def test_v2_cloze_prompt_lists_all_keys():
    record = {"type": "cloze", "text": " ".join(f"__{index}__" for index in range(1, 21))}
    record["question"] = [
        {
            "option_a": "a",
            "option_b": "b",
            "option_c": "c",
            "option_d": "d",
            "answer": "A",
        }
        for _ in range(20)
    ]
    _, prompt = build_prompt(record)
    assert '"1"' in prompt and '"20"' in prompt
    assert "exactly 20 keys" in prompt


def test_v2_seven_and_grammar_shapes():
    seven = {
        "type": "seven choose five",
        "text": " ".join(f"__{index}__" for index in range(1, 6)),
        **{f"option_{key}": key.upper() for key in "abcdefg"},
        "answer": ["A", "B", "C", "D", "E"],
    }
    _, prompt = build_prompt(seven)
    assert 'Required keys: "1", "2", "3", "4", "5"' in prompt
    assert "distinct letter" in prompt

    grammar = {
        "type": "grammar_fill",
        "text": "He is __1__ (be) late and __2__ (make) a cake.",
        "answer": ["being", "to make"],
    }
    _, prompt = build_prompt(grammar)
    assert "maps each blank number to its answer string" in prompt
    assert 'Required keys: "1", "2"' in prompt
