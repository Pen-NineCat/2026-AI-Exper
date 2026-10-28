#!/usr/bin/env python3
"""Mock Ollama 模型设备（仅标准库）。

设计里三台模型笔记本各自跑 `ollama serve`。没有真模型时，用这个脚本在同一台
机器上扮演三个 Ollama：每个实例一个模型 tag、一套速度/正确率画像，实现
`GET /api/tags` 与 `POST /api/chat`，按 prompt 里的正文去 `final_dataset/dataset.json`
查标准答案，合成"像模型一样"的响应（JSON 数组、偶发思考内容、代码围栏、
偶发不可解析），并按 `--speed` 缩放真实耗时。请求带 `think`（且不为 false）时，
思考内容放在 `message.thinking` 里单独返回；否则退化成正文里的 `<think>` 块。

它只是模型设备的替身：所有评测流程（注册、心跳、领取、判分、断点续跑）
跑的都是真实服务端与 Agent 代码。

    python mock/mock_ollama.py --port 11434 --model llama3.1:8b --speed 0.02
    python mock/mock_ollama.py --port 11435 --model deepseek-r1:14b --speed 0.02
    python mock/mock_ollama.py --port 11436 --model qwen3.8:27b --speed 0.02
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "final_dataset" / "dataset.json"

#: 与 docs/DESIGN.md §1.2 的估计值一致（真实耗时，用 --speed 缩放）
MODEL_PROFILES: dict[str, dict[str, float]] = {
    "llama3.1:8b": {"accuracy": 0.56, "latency_ms": 9200},
    "deepseek-r1:14b": {"accuracy": 0.70, "latency_ms": 14600},
    "qwen3.8:27b": {"accuracy": 0.64, "latency_ms": 22400},
}

LETTER_TYPES = ("reading", "cloze", "seven choose five")

PASSAGE_RE = re.compile(
    r"Passage[^\n]*:\n(.*?)(?:\n\nQuestions \(each|\n\nOptions \(A-G\)|\n\nFill the )",
    re.DOTALL,
)
COUNT_RE_LETTERS = re.compile(r"exactly\s+(\d+)\s+answer\s+letters", re.IGNORECASE)
COUNT_RE_SEVEN = re.compile(r"exactly\s+5\s+distinct\s+letters", re.IGNORECASE)
COUNT_RE_STRINGS = re.compile(r"exactly\s+(\d+)\s+strings", re.IGNORECASE)


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def gold_of(record: dict) -> list:
    if record.get("type") in ("reading", "cloze"):
        return [question.get("answer") for question in record.get("question") or []]
    return list(record.get("answer") or [])


def load_index(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise SystemExit(f"找不到数据集：{path}")
    records = json.loads(path.read_text(encoding="utf-8"))
    index: dict[str, dict] = {}
    for record in records:
        index[normalize_text(record.get("text") or "")] = record
    print(f"mock 设备载入数据集：{len(records)} 篇（按正文精确匹配答案）")
    return index


class Generator:
    """按模型画像合成响应。"""

    def __init__(self, args: argparse.Namespace, index: dict[str, dict]) -> None:
        self.model = args.model
        self.index = index
        profile = MODEL_PROFILES.get(self.model, {"accuracy": 0.6, "latency_ms": 12000})
        self.accuracy = args.accuracy if args.accuracy is not None else profile["accuracy"]
        self.latency_ms = args.latency_ms if args.latency_ms is not None else profile["latency_ms"]
        self.speed = max(0.0, args.speed)
        self.think_rate = args.think_rate
        self.fence_rate = args.fence_rate
        self.object_rate = args.object_rate
        self.unparseable_rate = args.unparseable_rate
        self.error_rate = args.error_rate
        self.seed = args.seed
        self._lock = threading.Lock()
        self._counter = 0
        self._rng = random.Random(args.seed)

    # ------------------------------------------------------------------
    @property
    def rng(self) -> random.Random:
        return self._rng

    def next_request_id(self) -> int:
        with self._lock:
            self._counter += 1
            return self._counter

    # ------------------------------------------------------------------
    def _record_from_prompt(self, prompt: str) -> dict | None:
        match = PASSAGE_RE.search(prompt)
        if not match:
            return None
        return self.index.get(normalize_text(match.group(1)))

    def _fallback_shape(self, prompt: str) -> tuple[str, int, bool]:
        """找不到正文时按 prompt 里的约束猜 (类型, 小题数, 是否字母题)。"""
        if COUNT_RE_SEVEN.search(prompt) or "Options (A-G)" in prompt:
            return "seven choose five", 5, True
        if "numbered blanks" in prompt:
            match = COUNT_RE_STRINGS.search(prompt)
            return "grammar_fill", int(match.group(1)) if match else 5, False
        match = COUNT_RE_LETTERS.search(prompt)
        return "reading", int(match.group(1)) if match else 4, True

    # ------------------------------------------------------------------
    def generate(self, prompt: str, separate_thinking: bool = False) -> tuple[str, str]:
        object_mode = "JSON object" in prompt or "Required keys" in prompt
        record = self._record_from_prompt(prompt)
        if record is not None:
            record_type = str(record.get("type"))
            gold = gold_of(record)
        else:
            record_type, count, _ = self._fallback_shape(prompt)
            if record_type in LETTER_TYPES:
                pool = "ABCDEFG" if record_type == "seven choose five" else "ABCD"
                answers = [self._rng.choice(pool) for _ in range(count)]
                return self._with_thinking(self._format(answers, object_mode), separate_thinking)
            gold = ["" for _ in range(count)]

        answers: list[str] = []
        for expected in gold:
            hit = self._rng.random() < self.accuracy
            if record_type == "grammar_fill":
                answers.append(self._grammar_correct(expected) if hit else self._grammar_wrong(expected))
            elif hit:
                answers.append(str(expected).strip().upper() or self._letter_wrong(expected, record_type))
            else:
                answers.append(self._letter_wrong(expected, record_type))
        return self._with_thinking(self._format(answers, object_mode), separate_thinking)

    def _with_thinking(self, content: str, separate_thinking: bool) -> tuple[str, str]:
        """按概率加思考：请求要求思考时用 `message.thinking` 单独返回（新版 Ollama），
        否则退化成正文里的 `<think>…</think>` 块（旧版/未标注思考能力的模型）。
        """
        if self._rng.random() >= self.think_rate:
            return content, ""
        reasoning = (
            "First I read the passage and every question. I compare each option with the text, "
            "then decide the answer letter for each question. No explanations in the final output."
        )
        if separate_thinking:
            return content, reasoning
        return "<think>\n" + reasoning + "\n</think>\n\n" + content, ""

    def _format(self, answers: list[str], object_mode: bool = False) -> str:
        if self._rng.random() < self.unparseable_rate:
            return (
                "Let me read the passage carefully and work through the questions one by one. "
                "The first question seems to ask about the main idea, and the second about a detail. "
                "I would answer A for the first and C for the second, but I am not fully certain."
            )

        if object_mode:
            payload: object = {str(index): answer for index, answer in enumerate(answers, start=1)}
        else:
            payload = answers
            if self._rng.random() < self.object_rate:
                payload = {"answers": answers}
        body = json.dumps(payload, ensure_ascii=False)

        if self._rng.random() < self.fence_rate:
            body = f"```json\n{body}\n```"
        return body

    # ------------------------------------------------------------------
    def _grammar_correct(self, gold: str) -> str:
        alternatives = [part for part in str(gold).split("/") if part] or [str(gold)]
        answer = self._rng.choice(alternatives)
        roll = self._rng.random()
        if roll < 0.06:
            return answer.upper()
        if roll < 0.12:
            return f"  {answer} "
        return answer

    def _grammar_wrong(self, gold: str) -> str:
        base = self._rng.choice([part for part in str(gold).split("/") if part] or [str(gold)])
        candidates = [base.capitalize() if base[:1].islower() else base.lower(), base + "s", "to " + base]
        if len(base) > 4:
            candidates.append(base[:-1])
        for candidate in candidates:
            if candidate.strip().lower() != str(gold).strip().lower():
                return candidate
        return base + "x"

    def _letter_wrong(self, gold: str, record_type: str) -> str:
        pool = "ABCDEFG" if record_type == "seven choose five" else "ABCD"
        choices = [letter for letter in pool if letter != str(gold).strip().upper()]
        return self._rng.choice(choices or ["A"])

    # ------------------------------------------------------------------
    def latency_seconds(self) -> float:
        if self.latency_ms <= 0 or self.speed <= 0:
            return 0.0
        jitter = math.exp(self._rng.gauss(0.0, 0.25))
        return max(0.0, self.latency_ms * self.speed * jitter / 1000.0)


class Handler(BaseHTTPRequestHandler):
    server_version = "ollama/0.0.0-mock"
    generator: Generator
    verbose = False

    # ------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/tags":
            self.send_json(200, {"models": [self._tag_entry(self.generator.model)]})
        elif path == "/api/ps":
            self.send_json(
                200,
                {"models": [{**self._tag_entry(self.generator.model), "expires_at": "2099-01-01T00:00:00Z"}]},
            )
        elif path == "/api/version":
            self.send_json(200, {"version": "0.0.0-mock"})
        elif path == "/":
            self.send_text(
                200,
                f"mock ollama · model={self.generator.model} · "
                f"accuracy={self.generator.accuracy} · speed={self.generator.speed}\n",
            )
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in ("/api/chat", "/api/generate"):
            self.send_json(404, {"error": "not found"})
            return
        try:
            payload = self._read_json()
        except ValueError as exc:
            self.send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        model = str(payload.get("model") or "")
        if model and model != self.generator.model:
            self.send_json(404, {"error": f'model "{model}" not found, try pulling it first'})
            return

        prompt = self._prompt_of(payload)
        if self.generator.error_rate and self.generator.rng.random() < self.generator.error_rate:
            self.send_json(500, {"error": "model requires more system memory than is available"})
            return

        delay = self.generator.latency_seconds()
        if delay:
            time.sleep(delay)

        # 请求顶层 think=false 时模拟"关闭思考"；缺省/true 按思考模型处理，
        # 把思维链放进 message.thinking（与新版 Ollama 一致）
        think_enabled = payload.get("think", True) is not False
        content, thinking = self.generator.generate(prompt, separate_thinking=think_enabled)
        message = {"role": "assistant", "content": content}
        if thinking:
            message["thinking"] = thinking
        request_id = self.generator.next_request_id()
        if self.verbose:
            print(
                f"[mock] #{request_id} {self.generator.model} {delay * 1000:.0f}ms → "
                f"content={content[:60]!r} thinking={len(thinking)} chars"
            )

        created_at = "2026-11-18T00:00:00Z"
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.end_headers()
            chunk = {
                "model": self.generator.model,
                "created_at": created_at,
                "message": message,
                "done": False,
            }
            self.wfile.write((json.dumps(chunk, ensure_ascii=False) + "\n").encode("utf-8"))
            final = {
                "model": self.generator.model,
                "created_at": created_at,
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "total_duration": int(delay * 1_000_000_000),
                "prompt_eval_count": max(1, len(prompt) // 4),
                "eval_count": max(1, len(content) // 4),
            }
            self.wfile.write((json.dumps(final, ensure_ascii=False) + "\n").encode("utf-8"))
            return

        self.send_json(
            200,
            {
                "model": self.generator.model,
                "created_at": created_at,
                "message": message,
                "done": True,
                "done_reason": "stop",
                "total_duration": int(delay * 1_000_000_000),
                "load_duration": 0,
                "prompt_eval_count": max(1, len(prompt) // 4),
                "eval_count": max(1, len(content) // 4),
            },
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _tag_entry(model: str) -> dict:
        return {
            "name": model,
            "model": model,
            "modified_at": "2026-11-18T00:00:00Z",
            "size": 4_700_000_000,
            "digest": "mock0000000000000000000000000000000000000000000000000000000000",
            "details": {
                "format": "gguf",
                "family": "mock",
                "parameter_size": "8B",
                "quantization_level": "Q4_K_M",
            },
        }

    @staticmethod
    def _prompt_of(payload: dict) -> str:
        messages = payload.get("messages")
        if isinstance(messages, list):
            parts = [
                str(message.get("content") or "")
                for message in messages
                if isinstance(message, dict) and message.get("role") != "system"
            ]
            return "\n".join(parts)
        return str(payload.get("prompt") or "")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(str(exc)) from exc
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        return payload

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, status: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        if self.verbose:
            super().log_message(fmt, *args)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mock Ollama 模型设备（评测用）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--model", required=True, help="模型 tag，如 llama3.1:8b")
    parser.add_argument("--dataset", default=str(DATASET_PATH))
    parser.add_argument("--accuracy", type=float, default=None, help="单题正确率（默认按模型画像）")
    parser.add_argument("--latency-ms", type=float, default=None, help="基础耗时毫秒（默认按模型画像）")
    parser.add_argument("--speed", type=float, default=1.0, help="耗时缩放系数：0.02 相当于 50 倍速")
    parser.add_argument("--think-rate", type=float, default=0.25, help="输出 `…` 思考块的概率")
    parser.add_argument("--fence-rate", type=float, default=0.08, help="输出代码围栏的概率")
    parser.add_argument("--object-rate", type=float, default=0.05, help='输出 {"answers": [...]} 的概率')
    parser.add_argument("--unparseable-rate", type=float, default=0.01, help="不可解析响应的概率")
    parser.add_argument("--error-rate", type=float, default=0.0, help="模拟 HTTP 500（OOM 等）的概率")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover
        pass
    args = parse_args(argv)
    index = load_index(Path(args.dataset))
    Handler.generator = Generator(args, index)
    Handler.verbose = args.verbose

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    profile = MODEL_PROFILES.get(args.model, {"accuracy": 0.6, "latency_ms": 12000})
    print()
    print("  Mock Ollama 模型设备")
    print(f"  地址：    http://{args.host}:{args.port}")
    print(f"  模型：    {args.model}")
    print(f"  画像：    accuracy={Handler.generator.accuracy:.2f} · latency={Handler.generator.latency_ms:.0f}ms · speed={args.speed}")
    print(f"  默认值：  accuracy={profile['accuracy']:.2f} · latency={profile['latency_ms']:.0f}ms")
    print("  Ctrl+C 退出")
    print()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n再见。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
