"""Agent 侧行为：不上报 ollama 模型清单，可用性由真实请求结果体现；思维链回传。"""

from __future__ import annotations

import argparse
import json

import httpx

from agent import Agent, ChatResult, OllamaClient, _BoundedText, _compact_text


class _Response:
    status_code = 200

    def __init__(self, payload: dict | None = None) -> None:
        self._payload = payload or {
            "paused": False,
            "poll_interval_s": 2,
            "tasks_created": 4,
        }

    def json(self) -> dict:
        return self._payload


def _agent(model: str = "qwen3.8-27b-iq2s", last_error: str = "") -> Agent:
    args = argparse.Namespace(
        server="http://127.0.0.1:1",
        name="node-test",
        model=model,
        limit=0,
        poll=2.0,
        heartbeat=10.0,
        timeout=5.0,
        ollama="http://127.0.0.1:1",
    )
    agent = Agent(args)
    agent.last_error = last_error
    return agent


def _capture_posts(monkeypatch, agent: Agent) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []

    def fake_post(path: str, json: dict | None = None) -> _Response:
        calls.append((path, json or {}))
        return _Response()

    monkeypatch.setattr(agent.http, "post", fake_post)
    return calls


def test_register_payload_has_no_tags(monkeypatch):
    agent = _agent()
    try:
        calls = _capture_posts(monkeypatch, agent)
        agent._register()
        path, body = calls[0]
        assert path == "/api/agent/register"
        assert body == {
            "name": "node-test",
            "model": "qwen3.8-27b-iq2s",
            "status": "ok",
            "note": "",
        }
    finally:
        agent.http.close()
        agent.ollama.close()


def test_heartbeat_reports_failure_without_tags(monkeypatch):
    agent = _agent(last_error="Ollama 请求失败：timeout")
    try:
        calls = _capture_posts(monkeypatch, agent)
        agent._heartbeat_once()
        path, body = calls[0]
        assert path == "/api/agent/heartbeat"
        assert body["status"] == "error"
        assert "timeout" in body["note"]
        assert "tags" not in body
    finally:
        agent.http.close()
        agent.ollama.close()


def test_explicit_model_is_reported_verbatim(monkeypatch):
    """显式 --model 不应探测 /api/tags：闭源、联网模型可能根本没有本地 Ollama。"""
    agent = _agent("gpt-5.1-cloud")
    try:
        def fail() -> list[str]:
            raise AssertionError("显式 --model 不应调用 /api/tags")

        monkeypatch.setattr(agent.ollama, "tags", fail)
        agent._resolve_model()
        assert agent.model == "gpt-5.1-cloud"
    finally:
        agent.http.close()
        agent.ollama.close()


# ---------------------------------------------------------------------------
# 思维链：解析 Ollama message.thinking、think 兼容回退、随结果回传
# ---------------------------------------------------------------------------

class _StubStream:
    """替代 httpx 流式响应：按行返回预置 chunk，并支持 think 400 回退。"""

    def __init__(self, status_code: int = 200, lines: list[str] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._lines = list(lines or [])
        self._text = text

    def __enter__(self) -> "_StubStream":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._text.encode("utf-8")

    @property
    def text(self) -> str:
        return self._text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=request,
                response=httpx.Response(self.status_code, request=request, text=self._text),
            )

    def iter_lines(self):
        for line in self._lines:
            yield line


class _StubOllamaHttp:
    """替代 httpx.Client：按顺序返回预置流式响应，并记录请求体。"""

    def __init__(self, responses: list[_StubStream]) -> None:
        self.responses = list(responses)
        self.bodies: list[dict] = []
        self.timeouts: list[httpx.Timeout] = []

    def stream(self, method: str, url: str, *, json: dict, timeout: httpx.Timeout) -> _StubStream:
        # 记录快照：chat() 在 think 回退时会原地 pop，引用会把历史请求也改掉
        self.bodies.append(dict(json))
        self.timeouts.append(timeout)
        return self.responses.pop(0)

    def post(self, path: str, json: dict) -> httpx.Response:
        raise AssertionError("流式实现不应再调用 client.post")

    def close(self) -> None:
        pass


def _chunk(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _ollama_stream(*chunks: dict, status_code: int = 200, text: str = "") -> _StubStream:
    return _StubStream(status_code=status_code, lines=[_chunk(chunk) for chunk in chunks], text=text)


def test_chat_streams_thinking_and_done_reason():
    ollama = OllamaClient("http://127.0.0.1:11434", timeout_s=5.0)
    stub = _StubOllamaHttp(
        [
            _ollama_stream(
                {"message": {"content": '{"1":'}, "done": False},
                {"message": {"thinking": "先定位第二段，再排除 B/C。"}, "done": False},
                {
                    "message": {"content": '"A"}'},
                    "done": True,
                    "done_reason": "stop",
                    "eval_count": 42,
                    "prompt_eval_count": 3000,
                },
            )
        ]
    )
    ollama.client = stub  # type: ignore[assignment]
    try:
        result = ollama.chat(
            "qwen3.8:27b",
            "system",
            "prompt",
            {"num_predict": -1, "think": True, "keep_alive": "30m"},
        )
    finally:
        ollama.close()

    assert result.timed_out is False
    assert result.content == '{"1":"A"}'
    assert result.thinking == "先定位第二段，再排除 B/C。"
    assert result.done_reason == "stop"
    assert result.eval_count == 42
    assert result.prompt_eval_count == 3000
    assert result.content_chars == len('{"1":"A"}')
    body = stub.bodies[0]
    assert body["think"] is True  # think 在顶层
    assert "think" not in body["options"]  # 不能混进 options
    assert body["options"]["num_predict"] == -1
    assert body["keep_alive"] == "30m"
    assert body["stream"] is True


def test_chat_falls_back_when_model_rejects_think():
    """非思考模型对顶层 think 返回 400：去掉 think 重试一次并记住。"""
    ollama = OllamaClient("http://127.0.0.1:11434", timeout_s=5.0)
    stub = _StubOllamaHttp(
        [
            _StubStream(400, text="llama3.1:8b does not support thinking"),
            _ollama_stream({"message": {"content": "[]"}, "done": True, "done_reason": "stop"}),
            _ollama_stream({"message": {"content": "[]"}, "done": True, "done_reason": "stop"}),
        ]
    )
    ollama.client = stub  # type: ignore[assignment]
    try:
        first = ollama.chat("llama3.1:8b", "", "prompt", {"think": True})
        second = ollama.chat("llama3.1:8b", "", "prompt", {"think": True})
    finally:
        ollama.close()

    assert first.content == "[]" and second.content == "[]"
    assert ollama.think_supported is False
    assert "think" in stub.bodies[0]
    assert "think" not in stub.bodies[1]  # 回退请求
    assert "think" not in stub.bodies[2]  # 后续请求不再白试


def test_bounded_text_keeps_head_and_tail():
    bounded = _BoundedText(limit=10)
    bounded.add("a" * 6)
    bounded.add("b" * 6)
    text = bounded.text()
    assert bounded.total == 12
    assert text.startswith("aaaaa")
    assert text.endswith("bbbbb")
    assert "省略 2 字符" in text


def test_compact_text_keeps_tail_for_partial_upload():
    compact = _compact_text("a" * 40_000 + "b" * 40_000, limit=100)
    assert compact.startswith("a" * 50)
    assert compact.endswith("b" * 50)
    assert "省略 79900 字符" in compact
    assert _compact_text("short", limit=100) == "short"


def test_chat_omits_think_when_not_configured():
    ollama = OllamaClient("http://127.0.0.1:11434", timeout_s=5.0)
    stub = _StubOllamaHttp(
        [_ollama_stream({"message": {"content": "[]"}, "done": True, "done_reason": "stop"})]
    )
    ollama.client = stub  # type: ignore[assignment]
    try:
        result = ollama.chat("llama3.1:8b", "", "prompt", {"num_predict": -1})
    finally:
        ollama.close()
    assert result.thinking == ""
    assert "think" not in stub.bodies[0]


def test_chat_timeout_keeps_partial_output():
    """到墙钟期限就中止，但已收到的片段必须保留，done_reason 标记 timeout。"""
    ollama = OllamaClient("http://127.0.0.1:11434", timeout_s=5.0)
    stub = _StubOllamaHttp(
        [
            _ollama_stream(
                {"message": {"content": "重复"}, "done": False},
                {"message": {"content": "重复"}, "done": False},
                {"message": {"content": "重复"}, "done": False},
            )
        ]
    )
    ollama.client = stub  # type: ignore[assignment]
    try:
        result = ollama.chat("qwen3.8:27b", "", "prompt", {}, timeout_s=0.0)
    finally:
        ollama.close()

    assert result.timed_out is True
    assert result.done_reason == "timeout"
    assert result.content == "重复"  # 只收到第一个 chunk 就到期限
    assert result.content_chars == 2
    assert "超时" in result.error


def test_chat_timeout_on_read_exception_keeps_partial_output():
    """流式读到一半抛 ReadTimeout 也不能丢已经累积的内容。"""

    class _TimedOutStream(_StubStream):
        def iter_lines(self):
            yield _chunk({"message": {"content": "已生成"}, "done": False})
            raise httpx.ReadTimeout("read timed out")

    ollama = OllamaClient("http://127.0.0.1:11434", timeout_s=5.0)
    stub = _StubOllamaHttp([_TimedOutStream()])
    ollama.client = stub  # type: ignore[assignment]
    try:
        result = ollama.chat("qwen3.8:27b", "", "prompt", {}, timeout_s=5.0)
    finally:
        ollama.close()

    assert result.timed_out is True
    assert result.content == "已生成"
    assert result.content_chars == 3
    assert "ReadTimeout" in result.error


def test_chat_connection_drop_keeps_partial_output():
    """Ollama 中途断连不是超时，但已经收到的片段同样要保留。"""

    class _DroppedStream(_StubStream):
        def iter_lines(self):
            yield _chunk({"message": {"content": "已生成"}, "done": False})
            raise httpx.RemoteProtocolError("peer closed connection")

    ollama = OllamaClient("http://127.0.0.1:11434", timeout_s=5.0)
    stub = _StubOllamaHttp([_DroppedStream()])
    ollama.client = stub  # type: ignore[assignment]
    try:
        result = ollama.chat("qwen3.8:27b", "", "prompt", {}, timeout_s=5.0)
    finally:
        ollama.close()

    assert result.timed_out is False
    assert result.content == "已生成"
    assert result.content_chars == 3
    assert "RemoteProtocolError" in result.error


def test_run_task_submits_thinking_and_done_reason(monkeypatch):
    agent = _agent("qwen3.8-27b-iq2s")
    try:
        monkeypatch.setattr(
            agent.ollama,
            "chat",
            lambda **kwargs: ChatResult(
                content='{"1":"A"}',
                thinking="先读第二段，再排除干扰项。",
                done_reason="stop",
                eval_count=64,
            ),
        )
        calls = _capture_posts(monkeypatch, agent)
        agent._run_task({"task_id": "task-1", "item_count": 1, "params": {"num_predict": -1}})

        path, body = calls[0]
        assert path == "/api/agent/result"
        assert body["task_id"] == "task-1"
        assert body["raw"] == '{"1":"A"}'
        assert body["thinking"] == "先读第二段，再排除干扰项。"
        assert body["done_reason"] == "stop"
        assert body["latency_ms"] >= 0
        assert agent.completed == 1
    finally:
        agent.http.close()
        agent.ollama.close()


def test_chat_connect_timeout_is_normal_error_not_generation_timeout():
    """连接超时是传输问题，应保留普通错误语义（服务端退避重试），不能当生成超时。"""

    class _ConnectTimeoutHttp(_StubOllamaHttp):
        def stream(self, method, url, *, json, timeout):
            raise httpx.ConnectTimeout("connect timed out")

    ollama = OllamaClient("http://127.0.0.1:11434", timeout_s=5.0)
    stub = _ConnectTimeoutHttp([])
    ollama.client = stub  # type: ignore[assignment]
    try:
        result = ollama.chat("qwen3.8:27b", "", "prompt", {}, timeout_s=5.0)
    finally:
        ollama.close()

    assert result.timed_out is False
    assert result.content == ""
    assert "ConnectTimeout" in result.error


def test_run_task_stream_error_submits_partial_output(monkeypatch):
    agent = _agent("qwen3.8-27b-iq2s")
    try:
        monkeypatch.setattr(
            agent.ollama,
            "chat",
            lambda **kwargs: ChatResult(
                content="断连前的输出",
                error="RemoteProtocolError: peer closed",
                content_chars=7,
            ),
        )
        calls = _capture_posts(monkeypatch, agent)
        agent._run_task({"task_id": "task-drop", "item_count": 1, "timeout_s": 900, "params": {}})

        path, body = calls[0]
        assert path == "/api/agent/result"
        assert body["error"].startswith("Ollama 流式请求失败")
        assert "timed_out" not in body
        assert body["raw"] == "断连前的输出"
        assert agent.failed == 1
    finally:
        agent.http.close()
        agent.ollama.close()


def test_run_task_timeout_submits_partial_output(monkeypatch):
    """超时必须带 timed_out + done_reason=timeout + 部分输出回传，不能只报错。"""
    agent = _agent("qwen3.8-27b-iq2s")
    try:
        seen: dict = {}

        def fake_chat(**kwargs):
            seen.update(kwargs)
            return ChatResult(
                content="重复输出" * 50,
                thinking="先读题，然后一直重复…",
                done_reason="timeout",
                timed_out=True,
                error="生成超时",
                content_chars=400,
                thinking_chars=20,
            )

        monkeypatch.setattr(agent.ollama, "chat", fake_chat)
        calls = _capture_posts(monkeypatch, agent)
        agent._run_task(
            {"task_id": "task-timeout", "item_count": 1, "timeout_s": 900, "params": {}}
        )

        path, body = calls[0]
        assert path == "/api/agent/result"
        assert body["timed_out"] is True
        assert body["done_reason"] == "timeout"
        assert body["error"].startswith("生成超时")
        assert body["raw"] == "重复输出" * 50
        assert body["thinking"] == "先读题，然后一直重复…"
        assert body["latency_ms"] >= 0
        assert agent.failed == 1 and agent.completed == 1
        # 预留 RESULT_GRACE_S 收尾时间，避免主机先判超时
        assert 0 < seen["timeout_s"] <= 880
    finally:
        agent.http.close()
        agent.ollama.close()
