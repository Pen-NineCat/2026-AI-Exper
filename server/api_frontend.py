"""前端接口（docs/DESIGN.md §5.1）：stats / tasks / control / export。"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel

from .service import Service

router = APIRouter(prefix="/api", tags=["frontend"])


def get_service(request: Request) -> Service:
    return request.app.state.service


@router.get("/stats")
def stats(request: Request) -> dict:
    return get_service(request).stats()


@router.get("/tasks")
def list_tasks(
    request: Request,
    model: str = Query("", description="精确模型 tag，空表示全部"),
    status: str = Query("", description="pending/running/done/failed/reported/unfinished，空表示全部"),
    page: int = Query(1, ge=1),
    page_size: int | None = Query(None, ge=1),
) -> dict:
    return get_service(request).list_tasks(
        model=model or None,
        status=status or None,
        page=page,
        page_size=page_size,
    )


@router.get("/tasks/{task_id:path}")
def task_detail(task_id: str, request: Request) -> dict:
    detail = get_service(request).task_detail(task_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"task not found: {task_id}")
    return detail


@router.get("/export.csv")
def export_csv(request: Request) -> Response:
    body = get_service(request).export_csv()
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="k12_bench_export.csv"'},
    )


@router.get("/export-thinking.csv")
def export_thinking_csv(request: Request) -> Response:
    """思维链导出（调试/分析）：只含有 thinking 的任务，一条任务一行。"""
    body = get_service(request).export_thinking_csv()
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="k12_bench_thinking.csv"'},
    )


@router.get("/issues")
def list_issues(
    request: Request,
    status: str = Query("", description="confirmed/unconfirmed（rejected 兼容为 unconfirmed），空表示全部"),
    page: int = Query(1, ge=1),
    page_size: int | None = Query(None, ge=1),
) -> dict:
    return get_service(request).list_issues(
        status=status or None,
        page=page,
        page_size=page_size,
    )


@router.get("/issues.csv")
def issues_csv(request: Request) -> Response:
    body = get_service(request).issues_csv()
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="k12_bench_issues.csv"'},
    )


class ControlIn(BaseModel):
    action: str


@router.post("/control")
def control(payload: ControlIn, request: Request) -> dict:
    return get_service(request).control(payload.action)
