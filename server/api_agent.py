"""Agent 接口（docs/DESIGN.md §5.2）：register / heartbeat / next / result。

注册是唯一的"端点 + 模型"入口：Agent 自己上报 name（端点 id）与 model
（自由字符串，闭源/联网模型也可以），服务端据此建模型任务，不再需要 config.yaml
预先登记；可用性只由心跳与真实请求结果判断，不校验 ollama 模型清单。
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel

from .service import Service

router = APIRouter(prefix="/api/agent", tags=["agent"])


def get_service(request: Request) -> Service:
    return request.app.state.service


class RegisterIn(BaseModel):
    name: str
    model: str
    status: str | None = None
    note: str | None = None


class HeartbeatIn(BaseModel):
    name: str
    model: str | None = None
    status: str | None = None
    note: str | None = None


class NextIn(BaseModel):
    name: str
    model: str


class ResultIn(BaseModel):
    task_id: str
    # name 不在设计 §5.2 的必填字段里；带上它是为了让服务端能校验模型归属、记录失败原因
    name: str | None = None
    raw: str | None = None
    # 思维链（Ollama `message.thinking`）：只用于调试/分析，不参与判分，超长会被截断保存
    thinking: str | None = None
    # Ollama 的 done_reason（stop / length / timeout）；length 表示生成被上下文或 token 上限截断
    done_reason: str | None = None
    # 生成超时：Agent 已主动中止流式请求；raw/thinking 是超时前收到的部分输出。
    # 服务端据此标记执行失败，不再把任务回队重排。
    timed_out: bool | None = None
    latency_ms: int | None = None
    error: str | None = None


@router.post("/register")
def register(payload: RegisterIn, request: Request) -> dict:
    return get_service(request).register_agent(
        name=payload.name,
        model=payload.model,
        status=payload.status,
        note=payload.note,
    )


@router.post("/heartbeat")
def heartbeat(payload: HeartbeatIn, request: Request) -> dict:
    return get_service(request).heartbeat(
        name=payload.name,
        model=payload.model,
        status=payload.status,
        note=payload.note,
    )


@router.post("/next")
def next_task(payload: NextIn, request: Request) -> Response:
    task = get_service(request).next_task(name=payload.name, model=payload.model)
    if task is None:
        # 暂停中或队列已空：204，Agent 退避后再来
        return Response(status_code=204)
    return response_json(task)


@router.post("/result")
def submit_result(payload: ResultIn, request: Request) -> Response:
    status_code, body = get_service(request).submit_result(
        name=payload.name or "",
        task_id=payload.task_id,
        raw=payload.raw,
        latency_ms=payload.latency_ms,
        error=payload.error,
        thinking=payload.thinking,
        done_reason=payload.done_reason,
        timed_out=bool(payload.timed_out),
    )
    return response_json(body, status_code)


def response_json(payload: dict, status_code: int = 200) -> Response:
    return Response(
        content=json.dumps(payload, ensure_ascii=False),
        status_code=status_code,
        media_type="application/json; charset=utf-8",
    )
