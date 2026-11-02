"""FastAPI 应用装配：API 路由 + `web/` 静态托管 + 生命周期。"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .api_agent import router as agent_router
from .api_frontend import router as frontend_router
from .config import Config, load_config
from .service import Service, ServiceError


def create_app(config: Config | None = None, *, service: Service | None = None) -> FastAPI:
    cfg = config or load_config()
    svc = service or Service(cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        svc.start()
        try:
            yield
        finally:
            svc.close()

    app = FastAPI(
        title="K12 英语基准评测台",
        description="主机端服务：数据集导入、任务派发、判分、统计与前端静态托管。",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.service = svc

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.message, "detail": exc.message},
        )

    # API 必须先于根路径 StaticFiles 注册，否则 /api/* 会被静态目录截走
    app.include_router(frontend_router)
    app.include_router(agent_router)

    if cfg.web_dir.exists():
        app.mount("/", StaticFiles(directory=str(cfg.web_dir), html=True), name="web")
    else:  # pragma: no cover - 部署路径写错时给出明确提示
        print(f"[warn] 静态目录不存在：{cfg.web_dir}（API 仍可用）")

    return app
