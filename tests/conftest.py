"""测试夹具：临时小数据集 + 临时数据库 + FastAPI TestClient。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.config import build_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_ROOT / "web"


def sample_records() -> list[dict]:
    return [
        {
            "id": "11111111-1111-1111-1111-111111111111",
            "type": "reading",
            "source_site": "shijuan1",
            "source": "test-reading",
            "text": "Tom went to the park. He saw a dog. The dog was friendly.",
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
                    "question_content": "What did Tom see?",
                    "option_a": "A cat",
                    "option_b": "A dog",
                    "option_c": "A bird",
                    "option_d": "A fish",
                    "answer": "B",
                },
            ],
            "qa_confidence": "High",
        },
        {
            "id": "22222222-2222-2222-2222-222222222222",
            "type": "cloze",
            "source_site": "shijuan1",
            "source": "test-cloze",
            "text": "My mother is a __1__ and she loves __2__ books.",
            "question": [
                {"option_a": "teacher", "option_b": "doctor", "option_c": "driver", "option_d": "cook", "answer": "A"},
                {"option_a": "to read", "option_b": "reading", "option_c": "reads", "option_d": "read", "answer": "B"},
            ],
            "qa_confidence": "Medium",
        },
        {
            "id": "33333333-3333-3333-3333-333333333333",
            "type": "seven choose five",
            "source_site": "shijuan1",
            "source": "test-seven",
            "text": "Online learning __1__ is common. __2__ is important. __3__ helps. __4__ matters. __5__ ends.",
            "option_a": "Option A",
            "option_b": "Option B",
            "option_c": "Option C",
            "option_d": "Option D",
            "option_e": "Option E",
            "option_f": "Option F",
            "option_g": "Option G",
            "answer": ["E", "G", "A", "C", "F"],
            "qa_confidence": "High",
        },
        {
            "id": "44444444-4444-4444-4444-444444444444",
            "type": "grammar_fill",
            "source_site": "shijuan1",
            "source": "test-grammar",
            "text": "He is __1__ (be) late. We plan __2__ (make) a cake. The book __3__ is new.",
            "answer": ["being", "to make", "which"],
            "qa_confidence": "Low",
        },
    ]


@pytest.fixture()
def config(tmp_path: Path):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(sample_records(), ensure_ascii=False), encoding="utf-8")
    exclude_path = tmp_path / "exclusions.json"
    exclude_path.write_text(
        json.dumps({"dataset_sha256": "unused", "excluded_passages": 0, "excluded_items": 0, "items": []}),
        encoding="utf-8",
    )
    return build_config(
        {
            "server": {
                "host": "127.0.0.1",
                "port": 8001,
                "db": "data/test.sqlite3",
                "web_dir": str(WEB_DIR),
                "raw_limit": 1024,
                "raw_hard_limit": 2048,
                "thinking_limit": 1024,
            },
            "dataset": {"path": "dataset.json", "name": "tiny", "seed": "test-seed"},
            "scope": {"exclude_file": "exclusions.json"},
            "run": {
                "id": "test-run",
                "label": "测试 run",
                "prompt_version": "2",
                "timeout_s": 900,
                "max_attempts": 3,
                "backoff_s": 30,
                "heartbeat_timeout_s": 60,
                "degraded_after_s": 30,
                "maintenance_interval_s": 3600,
            },
        },
        config_path=tmp_path / "config.yaml",
        root=tmp_path,
    )


@pytest.fixture()
def client(config) -> Iterator[TestClient]:
    application = create_app(config)
    with TestClient(application) as test_client:
        yield test_client


@pytest.fixture()
def service(client: TestClient):
    return client.app.state.service


def gold_by_item(service, item_id: str) -> list:
    row = service.db.query_one("SELECT payload FROM items WHERE item_id = ?", (item_id,))
    record = json.loads(row["payload"])
    if record["type"] in ("reading", "cloze"):
        return [question["answer"] for question in record["question"]]
    return list(record["answer"])
