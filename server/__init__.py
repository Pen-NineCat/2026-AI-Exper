"""K12 英语基准评测台 · 主机端服务包。

`uvicorn server:app` 会触发下面的惰性 `app` 属性。惰性是因为测试/CLI 经常
`from server.app import create_app`，不应该在 import 包时就按默认 config.yaml
建库；第一次取到后会缓存成真正的模块属性，避免重复创建应用
（也避免 `server.app` 子模块把属性覆盖成 module）。
"""

from __future__ import annotations

from typing import Any

__all__ = ["app", "create_app", "load_config"]

_app: Any = None


def create_app(config: Any = None) -> Any:
    from .app import create_app as _create_app

    return _create_app(config)


def load_config(path: Any = None) -> Any:
    from .config import load_config as _load_config

    return _load_config(path)


def __getattr__(name: str) -> Any:
    if name == "app":
        global _app
        if _app is None:
            from .app import create_app as _create_app

            _app = _create_app()
            globals()["app"] = _app
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
