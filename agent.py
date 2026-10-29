#!/usr/bin/env python3
"""K12 英语基准评测台 · 模型机 Agent（docs/DESIGN.md §3、§5.2、§10.2）。

一台模型机跑一个 Agent：注册 → 心跳（只上报最近一次真实请求的状态）→ 循环领取任务 →
调本机 Ollama `/api/chat` → 把原始输出、思维链（`message.thinking`）和墙钟耗时提交回
主机。模型机只需要 Python + httpx（见 requirements.txt）。

    python agent.py --server http://192.168.137.1:8000
    python agent.py --server http://192.168.137.1:8000 --model llama3.1:8b --limit 5

端点的 id 与模型由 Agent 自己上报给服务器，主机 config.yaml 不需要预先登记：

- `--name` 默认取本机主机名（同一个 id 重复注册会更新登记）；
- `--model` 原样上报，不校验它是否出现在 `ollama /api/tags` 里——闭源、联网模型
  可能根本不在本机 Ollama 中；不给 `--model` 时才自动探测本机 Ollama（唯一模型直接用，
  多个模型时要求显式指定）。

思维链（调试/分析用）：
- 思考模型返回的 `message.thinking` 会随结果一起 POST 回主机，落 `tasks.thinking`；
- `run.think` 若配置为 true/false/low/medium/high，会作为 `/api/chat` 顶层 `think`
  下发；不支持思考的模型返回 400，Agent 自动去掉 `think` 重试并记住，不影响评测；
- `done_reason=length` 表示生成被上下文/token 上限截断，Agent 会打 warning；
  此时答案可能还没输出，需要放大 `num_ctx`（`num_predict=-1` 时不再有独立 token 上限）；
- 生成超时（常见原因是模型陷入重复输出）：Agent 主动中止流式请求，把已经生成的
  正文/思维链作为部分输出回传，`done_reason=timeout`，主机标记为执行失败且不回队。

设计要点：
- 可用性只看"心跳 + 最近一次真实请求是否失败"，不依赖 `ollama list` / `/api/tags`；
- Ollama 走流式（`stream=true`），到墙钟期限主动中止并回传已生成的部分输出；
  超时结果标记为执行失败，主机不再把超时任务回队；
- 结果 POST 失败原地重试 3 次（2 s / 5 s / 10 s）；仍失败就丢弃，
  主机会在超时后标记执行失败（可手动「重试失败」）；
- Ollama 连接错误直接 POST 一条 error，任务回 pending 并退避；
- 收到 204 表示暂停或队列已空，退避后继续轮询；
- 主机重置数据库后会返回"尚未注册"，Agent 自动重新注册。
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx

LOG = logging.getLogger("k12-agent")

RESULT_RETRY_DELAYS = (2.0, 5.0, 10.0)
# 在主机超时（run.timeout_s）之前留出的收尾时间：用于中止流式请求、把已经生成的
# 部分输出 POST 回主机。主机侧不再把超时任务回队，所以这个余量必须够提交结果。
RESULT_GRACE_S = 20.0
# 流式输出最多保留多少字符（开头一半 + 结尾一半）。模型陷入重复输出时，超时前
# 可能已经生成几十万字符；先按这个上限在内存里保留头尾，避免内存被吃满。
MAX_STREAM_CHARS = 200_000
# 超时/断连时真正回传的部分输出上限。取 60k 是因为中文按 UTF-8 最多 3 字节/字符、
# emoji 最多 4 字节/字符，60k 字符仍小于服务端 raw_limit（256 KB），不会被服务端
# 再次从头部截断而丢掉“重复输出”的结尾证据。
PARTIAL_CAPTURE_CHARS = 60_000


class FatalError(RuntimeError):
    """配置/注册错误，重试没有意义。"""


@dataclass
class ChatResult:
    """一次 Ollama `/api/chat` 的产出（正文 + 思维链 + 终止原因）。

    `timed_out=True` 表示到墙钟期限时模型还没结束。此时 `content` / `thinking`
    是已经收到的部分输出，`done_reason` 为 `timeout`，不是正常结束。
    """

    content: str = ""
    thinking: str = ""
    done_reason: str = ""
    eval_count: int | None = None
    prompt_eval_count: int | None = None
    timed_out: bool = False
    error: str = ""
    content_chars: int = 0
    thinking_chars: int = 0


class _BoundedText:
    """累积流式片段，只保留开头和结尾，避免失控输出把内存吃满。

    中间省略的字符数会写进返回文本，便于判断模型从哪一段开始重复。
    """

    def __init__(self, limit: int = MAX_STREAM_CHARS) -> None:
        self.limit = max(0, int(limit))
        self.head_limit = self.limit // 2
        self.tail_limit = self.limit - self.head_limit
        self._head: list[str] = []
        self._head_chars = 0
        self._tail = ""
        self.total = 0

    def add(self, text: str) -> None:
        if not text:
            return
        self.total += len(text)
        if self._head_chars < self.head_limit:
            take = min(len(text), self.head_limit - self._head_chars)
            if take:
                self._head.append(text[:take])
                self._head_chars += take
            text = text[take:]
        if text and self.tail_limit:
            self._tail = (self._tail + text)[-self.tail_limit :]

    def text(self) -> str:
        omitted = self.total - self._head_chars - len(self._tail)
        marker = f"\n…[中间省略 {omitted} 字符]…\n" if omitted > 0 else ""
        return "".join(self._head) + marker + self._tail


def _compact_text(text: str, limit: int = PARTIAL_CAPTURE_CHARS) -> str:
    """把超长文本压成"开头 + 省略标记 + 结尾"，确保服务端落库时保留尾部证据。"""
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return text[:head] + f"\n…[中间省略 {len(text) - limit} 字符]…\n" + text[-tail:]


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class OllamaClient:
    def __init__(self, base_url: str, timeout_s: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        # trust_env=False：模型机在主机热点局域网内，不能走系统/环境里的 HTTP 代理
        self.client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=60.0, pool=10.0),
            trust_env=False,
        )
        # 顶层 think 只有思考模型支持：非思考模型会 400。试过一次后记住结果，
        # 避免每条任务都白试一次。
        self.think_supported: bool | None = None

    def close(self) -> None:
        self.client.close()

    def tags(self) -> list[str]:
        response = self.client.get("/api/tags")
        response.raise_for_status()
        models = response.json().get("models") or []
        return [str(entry.get("name") or entry.get("model")) for entry in models if entry.get("name") or entry.get("model")]

    def chat(
        self,
        model: str,
        system: str,
        prompt: str,
        params: dict[str, Any],
        timeout_s: float | None = None,
    ) -> ChatResult:
        """流式调用 `/api/chat`，在墙钟期限内尽量收集输出。

        不能再用 `stream=False`：模型陷入重复输出时，Ollama 可能几分钟都不返回
        一个完整响应，httpx 超时会把已经生成的内容全部丢掉。改成流式后，超时
        可以主动中止，并把已收到的正文/思维链作为部分结果交回上层。
        """
        # think 不是 options 里的参数（放 options 里会被忽略或报错），单独放顶层
        options = {key: value for key, value in params.items() if key not in ("keep_alive", "think")}
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": options,
            "keep_alive": params.get("keep_alive", "30m"),
        }
        think = params.get("think")
        use_think = think is not None and self.think_supported is not False
        if use_think:
            body["think"] = think

        budget = float(timeout_s if timeout_s is not None else self.timeout_s)
        deadline = time.monotonic() + max(0.0, budget)
        content = _BoundedText()
        thinking = _BoundedText()
        done_reason = ""
        eval_count: int | None = None
        prompt_eval_count: int | None = None
        timed_out = False
        error_message = ""

        while True:
            # 读超时跟着剩余预算走：既能在模型完全不吐字时醒来，又不会在
            # prompt eval（大上下文冷启动）阶段过早打断。
            read_timeout = max(1.0, deadline - time.monotonic())
            request_timeout = httpx.Timeout(
                connect=10.0, read=read_timeout, write=60.0, pool=10.0
            )
            try:
                with self.client.stream(
                    "POST", "/api/chat", json=body, timeout=request_timeout
                ) as response:
                    if use_think and response.status_code == 400:
                        response.read()
                        if "thinking" in response.text.lower():
                            # 非思考模型："<model> does not support thinking" → 去掉 think 重试
                            self.think_supported = False
                            LOG.warning(
                                "模型 %s 不支持 think=%r（HTTP 400），改为模型默认思考行为"
                                "（后续请求不再发送 think）",
                                model,
                                think,
                            )
                            body.pop("think", None)
                            use_think = False
                            continue
                    response.raise_for_status()
                    if use_think:
                        self.think_supported = True

                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except ValueError:
                            LOG.debug("忽略无法解析的流式片段：%r", line[:200])
                            continue
                        message = chunk.get("message") or {}
                        content.add(str(message.get("content") or chunk.get("response") or ""))
                        thinking.add(str(message.get("thinking") or chunk.get("thinking") or ""))
                        if chunk.get("done"):
                            done_reason = str(chunk.get("done_reason") or "")
                            eval_count = _optional_int(chunk.get("eval_count"))
                            prompt_eval_count = _optional_int(chunk.get("prompt_eval_count"))
                            break
                        if time.monotonic() >= deadline:
                            timed_out = True
                            break
            except httpx.TimeoutException as exc:
                # 只有"读取超时"代表模型在期限内没有结束（或流中断），按生成超时处理；
                # 连接/写入/连接池超时是传输问题，保留普通错误语义（服务端会退避重试）。
                if isinstance(exc, httpx.ReadTimeout):
                    timed_out = True
                    error_message = f"流式读取超时：{type(exc).__name__}: {exc}"
                    LOG.warning("模型 %s 流式输出超时（%.0fs 预算）：%s", model, budget, exc)
                else:
                    error_message = f"{type(exc).__name__}: {exc}"
                    LOG.warning("模型 %s 请求超时（传输层，将重试）：%s", model, exc)
            except httpx.HTTPError as exc:
                # Ollama 崩溃/断连：同样保留已经收到的片段，交给上层按普通执行失败处理
                error_message = f"{type(exc).__name__}: {exc}"
                LOG.warning(
                    "模型 %s 流式请求失败（已保留 %s 字符输出）：%s",
                    model,
                    content.total,
                    exc,
                )
            break

        if timed_out:
            done_reason = "timeout"
            if not error_message:
                error_message = f"生成超时（{budget:.0f}s 内未结束，已中止流式请求）"

        return ChatResult(
            content=content.text(),
            thinking=thinking.text().strip(),
            done_reason=done_reason,
            eval_count=eval_count,
            prompt_eval_count=prompt_eval_count,
            timed_out=timed_out,
            error=error_message,
            content_chars=content.total,
            thinking_chars=thinking.total,
        )


class Agent:
    def __init__(self, args: argparse.Namespace) -> None:
        self.server = args.server.rstrip("/")
        self.name = (str(args.name).strip() if args.name else "") or default_name()
        self.model = str(args.model or "").strip()
        self.limit = max(0, args.limit)
        self.poll_s = args.poll
        self.heartbeat_s = args.heartbeat
        self.timeout_s = args.timeout
        self.http = httpx.Client(
            base_url=self.server,
            timeout=httpx.Timeout(30.0, connect=10.0),
            # 主机在热点局域网内，必须绕过系统代理（Windows 上 httpx 会读注册表代理）
            trust_env=False,
        )
        self.ollama = OllamaClient(args.ollama, timeout_s=args.timeout)
        self.stop = threading.Event()
        self.last_error = ""
        self.completed = 0
        self.failed = 0
        self.paused_seen = False
        self._heartbeat_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    def run(self) -> int:
        try:
            self._resolve_model()
            LOG.info(
                "Agent 启动：server=%s name=%s model=%s ollama=%s",
                self.server,
                self.name,
                self.model,
                self.ollama.base_url,
            )
            self._register()

            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop, name="k12-heartbeat", daemon=True
            )
            self._heartbeat_thread.start()

            while not self.stop.is_set():
                if self.limit and self.completed >= self.limit:
                    LOG.info("已达到 --limit %s，退出", self.limit)
                    break
                if not self._step():
                    break
        except KeyboardInterrupt:
            LOG.info("收到 Ctrl+C，正在退出")
        finally:
            self.stop.set()
            self._final_report()
            self.http.close()
            self.ollama.close()
        return 0

    def _final_report(self) -> None:
        LOG.info("结束：%s / %s，完成 %s 条，失败 %s 条", self.name, self.model or "?", self.completed, self.failed)

    # ------------------------------------------------------------------
    def _resolve_model(self) -> None:
        """确定要上报的模型名。

        - 给了 `--model`：原样上报，不再去 `/api/tags` 校验（闭源/联网模型不一定在
          Ollama 里，存在性校验没有意义）；
        - 没给：自动探测本机 Ollama，唯一模型直接用，多个模型时要求显式指定。
        """
        if self.model:
            return

        delay = 5.0
        while not self.stop.is_set():
            try:
                tags = self.ollama.tags()
            except httpx.HTTPError as exc:
                LOG.warning("探测本机模型失败（%s），%.0fs 后重试", exc, delay)
                self.stop.wait(delay)
                delay = min(30.0, delay * 2)
                continue
            if len(tags) == 1:
                self.model = tags[0]
                LOG.info("自动探测到本机唯一模型：%s", self.model)
                return
            if not tags:
                LOG.warning("本机 Ollama 还没有模型（先 ollama pull），%.0fs 后重试", delay)
                self.stop.wait(delay)
                delay = min(30.0, delay * 2)
                continue
            raise FatalError(
                f"本机 Ollama 有 {len(tags)} 个模型，请用 --model 指定其中一个：\n  "
                + "\n  ".join(tags)
            )
        raise FatalError("在探测到模型之前收到停止信号")

    # ------------------------------------------------------------------
    def _register(self) -> None:
        # 不再上报 /api/tags 模型清单：模型是否存在由真实请求结果体现
        body = {
            "name": self.name,
            "model": self.model,
            "status": "error" if self.last_error else "ok",
            "note": self.last_error,
        }
        delay = 2.0
        while not self.stop.is_set():
            try:
                response = self.http.post("/api/agent/register", json=body)
            except httpx.HTTPError as exc:
                LOG.warning("注册失败（%s），%.0fs 后重试", exc, delay)
                self.stop.wait(delay)
                delay = min(30.0, delay * 2)
                continue
            if response.status_code == 200:
                payload = response.json()
                self.poll_s = float(payload.get("poll_interval_s") or self.poll_s)
                created = payload.get("tasks_created")
                LOG.info(
                    "注册成功：%s / %s（服务端 paused=%s，新增任务 %s 条，轮询 %.0fs）",
                    payload.get("name"),
                    payload.get("model"),
                    payload.get("paused"),
                    created,
                    self.poll_s,
                )
                return
            detail = _detail(response)
            if 400 <= response.status_code < 500:
                raise FatalError(f"注册被拒绝（HTTP {response.status_code}）：{detail}")
            LOG.warning("注册返回 HTTP %s：%s，%.0fs 后重试", response.status_code, detail, delay)
            self.stop.wait(delay)
            delay = min(30.0, delay * 2)
        raise FatalError("在注册成功前收到停止信号")

    # ------------------------------------------------------------------
    def _heartbeat_loop(self) -> None:
        while not self.stop.wait(self.heartbeat_s):
            self._heartbeat_once()

    def _heartbeat_once(self) -> None:
        # 可用性只看"最近一次真实请求是否失败"，不查 /api/tags 模型清单
        payload = {
            "name": self.name,
            "model": self.model,
            "status": "error" if self.last_error else "ok",
            "note": self.last_error,
        }
        try:
            response = self.http.post("/api/agent/heartbeat", json=payload)
            if response.status_code >= 400:
                LOG.warning("心跳失败 HTTP %s：%s", response.status_code, _detail(response))
        except httpx.HTTPError as exc:
            LOG.warning("心跳发送失败：%s", exc)

    # ------------------------------------------------------------------
    def _step(self) -> bool:
        try:
            response = self.http.post("/api/agent/next", json={"name": self.name, "model": self.model})
        except httpx.HTTPError as exc:
            LOG.warning("领取任务失败：%s；%.0fs 后重试", exc, self.poll_s)
            self.stop.wait(self.poll_s)
            return True

        if response.status_code == 204:
            if not self.paused_seen:
                LOG.info("暂无任务（暂停中或队列已空），每 %.0fs 轮询一次", self.poll_s)
                self.paused_seen = True
            self.stop.wait(self.poll_s)
            return True

        if response.status_code >= 400:
            detail = _detail(response)
            if response.status_code == 409 and "尚未注册" in detail:
                # 主机重置了数据库 / 换了库：重新注册一次再继续
                LOG.warning("主机不认识该端点（%s），重新注册后继续", detail)
                self._register()
                return True
            if 400 <= response.status_code < 500:
                raise FatalError(f"领取任务被拒绝（HTTP {response.status_code}）：{detail}")
            LOG.warning("领取任务返回 HTTP %s：%s", response.status_code, detail)
            self.stop.wait(self.poll_s)
            return True

        self.paused_seen = False
        task = response.json()
        self._run_task(task)
        return True

    def _run_task(self, task: dict[str, Any]) -> None:
        task_id = str(task.get("task_id") or "")
        item_count = task.get("item_count")
        LOG.info("领取 %s（%s，%s 小题，第 %s 次尝试）", task_id, task.get("type"), item_count, task.get("attempts", "?"))
        started = time.perf_counter()
        # 主机按 claimed_at + run.timeout_s 判超时；Agent 提前 RESULT_GRACE_S 收手，
        # 留出中止流、POST 部分结果的时间。任务下发的 timeout_s 优先于 CLI 参数。
        budget = float(self.timeout_s)
        try:
            if task.get("timeout_s") is not None:
                budget = min(budget, float(task["timeout_s"]))
        except (TypeError, ValueError):
            pass
        budget = max(5.0, budget - RESULT_GRACE_S)
        try:
            result = self.ollama.chat(
                model=self.model,
                system=str(task.get("system") or ""),
                prompt=str(task.get("prompt") or ""),
                params=task.get("params") or {},
                timeout_s=budget,
            )
            latency_ms = int((time.perf_counter() - started) * 1000)
        except httpx.HTTPError as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            message = f"Ollama 请求失败：{type(exc).__name__}: {exc}"[:500]
            LOG.error("模型调用失败：%s", message)
            self.last_error = message
            self._submit({"task_id": task_id, "name": self.name, "latency_ms": latency_ms, "error": message})
            self.failed += 1
            self.completed += 1
            return

        if result.timed_out or result.error:
            latency_ms = int((time.perf_counter() - started) * 1000)
            body: dict[str, Any] = {
                "task_id": task_id,
                "name": self.name,
                "latency_ms": latency_ms,
            }
            if result.timed_out:
                message = (
                    f"生成超时：{budget:.0f}s 内未结束（模型可能陷入重复输出），已中止并保留部分输出"
                    f"（输出 {result.content_chars} 字符 / 思维链 {result.thinking_chars} 字符）"
                )[:500]
                body["timed_out"] = True
                body["done_reason"] = "timeout"
                LOG.warning(
                    "超时 %s（%.1f s）：输出 %s 字符，思维链 %s 字符；末尾输出 %r",
                    task_id,
                    latency_ms / 1000,
                    result.content_chars,
                    result.thinking_chars,
                    (result.content or result.thinking)[-200:],
                )
            else:
                message = f"Ollama 流式请求失败：{result.error}"[:500]
                if result.done_reason:
                    body["done_reason"] = result.done_reason
                LOG.error(
                    "模型调用失败（已保留 %s 字符输出 / %s 字符思维链）：%s",
                    result.content_chars,
                    result.thinking_chars,
                    message,
                )
            body["error"] = message
            # 部分输出是排查重复输出/断连的关键证据，务必随错误一起回传；
            # 压成头+尾，避免服务端 raw_limit 只保留头部而丢掉重复的结尾。
            if result.content:
                body["raw"] = _compact_text(result.content)
            if result.thinking:
                body["thinking"] = _compact_text(result.thinking)
            self.last_error = message
            self._submit(body)
            self.failed += 1
            self.completed += 1
            return

        LOG.info(
            "完成 %s（%.1f s，输出 %s 字符，思维链 %s 字符，done_reason=%s）",
            task_id,
            latency_ms / 1000,
            result.content_chars or len(result.content),
            result.thinking_chars or len(result.thinking),
            result.done_reason or "?",
        )
        if result.done_reason == "length":
            LOG.warning(
                "生成被截断（done_reason=length）：%s；思维链 %s 字符、输出 %s 字符。"
                "如果输出为空/不完整，请放大 num_ctx（num_predict=-1 时没有独立 token 上限）",
                task_id,
                result.thinking_chars or len(result.thinking),
                result.content_chars or len(result.content),
            )

        body = {
            "task_id": task_id,
            "name": self.name,
            "latency_ms": latency_ms,
            "raw": result.content,
        }
        # 思维链只是调试/分析数据，单独字段回传；老服务端会忽略未知字段
        if result.thinking:
            body["thinking"] = result.thinking
        if result.done_reason:
            body["done_reason"] = result.done_reason
        self._submit(body)
        self.completed += 1
        self.last_error = ""

    def _submit(self, body: dict[str, Any]) -> None:
        delays = list(RESULT_RETRY_DELAYS)
        attempt = 0
        while not self.stop.is_set():
            attempt += 1
            try:
                response = self.http.post("/api/agent/result", json=body)
            except httpx.HTTPError as exc:
                LOG.warning("结果提交失败（第 %s 次）：%s", attempt, exc)
            else:
                if response.status_code < 400:
                    if attempt > 1:
                        LOG.info("结果提交成功（第 %s 次重试）", attempt)
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = {}
                    status = payload.get("status")
                    if status in ("quarantined", "problem_rejected"):
                        LOG.warning(
                            "服务器判定题目异常：%s %s",
                            status,
                            payload.get("reason") or payload.get("error") or "",
                        )
                    return
                detail = _detail(response)
                if response.status_code in (409, 413):
                    LOG.error("结果被拒绝（HTTP %s）：%s；丢弃该任务", response.status_code, detail)
                    return
                LOG.warning("结果提交返回 HTTP %s：%s", response.status_code, detail)

            if not delays:
                LOG.error(
                    "结果提交重试耗尽，丢弃 %s（主机会在超时后标记执行失败，可用「重试失败」补跑）",
                    body.get("task_id"),
                )
                return
            self.stop.wait(delays.pop(0))


def _detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(payload, dict):
        return str(payload.get("detail") or payload.get("error") or payload)[:300]
    return str(payload)[:300]


def default_name() -> str:
    """默认端点 id：主机名（同一台机器重启用同一个 id）。"""
    try:
        hostname = socket.gethostname().strip()
    except OSError:  # pragma: no cover - 极少数环境取不到主机名
        hostname = ""
    return hostname or "agent"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="K12 英语基准评测台 · 模型机 Agent")
    parser.add_argument("--server", required=True, help="主机地址，如 http://192.168.137.1:8000")
    parser.add_argument(
        "--name",
        default=None,
        help="端点 id，由本机上报给服务器；默认取主机名（重复注册会更新登记）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ollama 模型 tag，由本机上报给服务器；默认自动探测（本机只有一个模型时直接用它）",
    )
    parser.add_argument("--ollama", default="http://127.0.0.1:11434", help="本机 Ollama 地址")
    parser.add_argument("--limit", type=int, default=0, help="只跑 N 条（0 = 不限，用于烟测）")
    parser.add_argument("--poll", type=float, default=2.0, help="空轮询间隔秒（服务端可覆盖）")
    parser.add_argument("--heartbeat", type=float, default=10.0, help="心跳间隔秒（设计 10s）")
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="单任务墙钟预算秒（会与主机下发的 timeout_s 取较小值，并预留 20s 回传部分输出）",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover
        pass
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    agent = Agent(args)
    try:
        return agent.run()
    except FatalError as exc:
        LOG.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
