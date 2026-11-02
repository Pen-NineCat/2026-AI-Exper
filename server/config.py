"""配置装载：config.yaml → Config 数据类。

设计见 docs/DESIGN.md §10.3。所有相对路径都相对 config.yaml 所在目录解析；
部署时可用环境变量做一次性覆盖（便于 demo / 测试使用独立数据库）：

    K12_CONFIG / K12_DB / K12_DATASET / K12_EXCLUDE / K12_WEB / K12_HOST / K12_PORT

端点与模型清单不在配置里：由 Agent 启动时自行注册（`POST /api/agent/register`
上报 name + model，服务端据此生成任务）。旧配置里的 `models` 段会被忽略并告警。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class RunConfig:
    id: str = "k12-en-2026-11"
    label: str = "K12 英语基线 · 2026-11"
    prompt_version: str = "1"
    # 上下文窗口：思维链和最终答案共用 num_ctx。16384 对带思考的模型太紧，
    # 思考还没写完就可能把上下文占满；默认放大到 32768（27B 若 OOM 再单独降）。
    num_ctx: int = 32768
    # -1 = 不限制生成 token（生成到 EOS 或 num_ctx 用尽为止），
    # 避免思维链把 256 的预算吃完、答案还没输出就被截断。
    num_predict: int = -1
    # 思考开关：None = 不发送（交给模型默认），True/False = 强制开/关，
    # "low"/"medium"/"high" = 模型自带的思考档位（如 gpt-oss）。
    think: bool | str | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 42
    keep_alive: str = "30m"
    # 单任务墙钟上限：超时一次即判 failed、不回队。Agent 会提前 20s 中止流式
    # 请求并把已生成的部分输出回传，避免重复输出时白等一个完整窗口。
    timeout_s: int = 900
    max_attempts: int = 3
    backoff_s: int = 30
    heartbeat_timeout_s: int = 60
    degraded_after_s: int = 30
    maintenance_interval_s: int = 5
    poll_interval_s: int = 2

    def generation_params(self) -> dict[str, Any]:
        """下发给 Agent 的 Ollama 生成参数（见设计 §6）。

        `think` 不是 `options` 里的参数，Agent 会把它放到 `/api/chat` 请求的
        顶层；为 None 时不下发，保留 Ollama 的模型默认行为。
        """
        params: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "keep_alive": self.keep_alive,
        }
        if self.think is not None:
            params["think"] = self.think
        return params


@dataclass(frozen=True)
class Config:
    root: Path
    config_path: Path
    host: str = "0.0.0.0"
    port: int = 8000
    db_path: Path = PROJECT_ROOT / "data" / "k12_bench.sqlite3"
    web_dir: Path = PROJECT_ROOT / "web"
    dataset_path: Path = PROJECT_ROOT / "final_dataset" / "dataset.json"
    dataset_name: str = "final_dataset"
    exclude_file: Path = PROJECT_ROOT / "docs" / "exclusions.json"
    seed: str = "k12-2026-11-baseline"
    run: RunConfig = field(default_factory=RunConfig)
    page_size: int = 50
    page_size_max: int = 200
    # tasks.raw 落库上限（默认 256 KB；判分用完整 raw，这里只限制保存长度）。
    raw_limit: int = 256 * 1024
    # 超过 hard limit 直接 413：防止异常响应（例如模型失控输出）撑爆数据库。
    raw_hard_limit: int = 2 * 1024 * 1024
    # tasks.thinking 落库上限（默认 256 KB）。思维链只用于调试/分析，
    # 超限时截断保存（记录 thinking_chars），不拒收结果。
    thinking_limit: int = 256 * 1024

    # ------------------------------------------------------------------
    def with_db(self, path: Path) -> "Config":
        return replace(self, db_path=Path(path))


def _as_path(root: Path, value: Any) -> Path:
    candidate = Path(str(value))
    return candidate if candidate.is_absolute() else (root / candidate).resolve()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _as_think(value: Any) -> bool | str | None:
    """`run.think`：None/auto = 不发送；bool；或 "low"/"medium"/"high" 档位。"""
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip()
    if not text or text.lower() in ("none", "null", "auto", "default"):
        return None
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    return text


def build_config(data: dict[str, Any], *, config_path: Path | None = None, root: Path | None = None) -> Config:
    """由 YAML 映射构建 Config（测试可直接传字典）。"""
    base_root = Path(root) if root is not None else PROJECT_ROOT
    path = Path(config_path) if config_path is not None else base_root / "config.yaml"

    server = data.get("server") or {}
    dataset = data.get("dataset") or {}
    scope = data.get("scope") or {}
    run_data = data.get("run") or {}

    if data.get("models"):
        # 兼容旧配置：端点与模型清单现在由 Agent 在注册时上报，配置里的 models 不再生效
        print("  警告：config.yaml 的 models 段已废弃（Agent 会自动注册 name/model），已忽略")

    run_default = RunConfig()
    run = RunConfig(
        id=str(run_data.get("id", run_default.id)),
        label=str(run_data.get("label", run_default.label)),
        prompt_version=str(run_data.get("prompt_version", run_default.prompt_version)),
        num_ctx=int(run_data.get("num_ctx", run_default.num_ctx)),
        num_predict=int(run_data.get("num_predict", run_default.num_predict)),
        think=_as_think(run_data.get("think", run_default.think)),
        temperature=float(run_data.get("temperature", run_default.temperature)),
        top_p=float(run_data.get("top_p", run_default.top_p)),
        seed=int(run_data.get("seed", run_default.seed)),
        keep_alive=str(run_data.get("keep_alive", run_default.keep_alive)),
        timeout_s=int(run_data.get("timeout_s", run_default.timeout_s)),
        max_attempts=int(run_data.get("max_attempts", run_default.max_attempts)),
        backoff_s=int(run_data.get("backoff_s", run_default.backoff_s)),
        heartbeat_timeout_s=int(run_data.get("heartbeat_timeout_s", run_default.heartbeat_timeout_s)),
        degraded_after_s=int(run_data.get("degraded_after_s", run_default.degraded_after_s)),
        maintenance_interval_s=int(run_data.get("maintenance_interval_s", run_default.maintenance_interval_s)),
        poll_interval_s=int(run_data.get("poll_interval_s", run_default.poll_interval_s)),
    )

    exclude_value = scope.get("exclude_file", dataset.get("exclude_file", "docs/exclusions.json"))

    config = Config(
        root=base_root,
        config_path=path,
        host=str(server.get("host", os.environ.get("K12_HOST", "0.0.0.0"))),
        port=int(server.get("port", _env_int("K12_PORT", 8000))),
        db_path=_as_path(base_root, server.get("db", "data/k12_bench.sqlite3")),
        web_dir=_as_path(base_root, server.get("web_dir", "web")),
        dataset_path=_as_path(base_root, dataset.get("path", "final_dataset/dataset.json")),
        dataset_name=str(dataset.get("name", "final_dataset")),
        exclude_file=_as_path(base_root, exclude_value),
        seed=str(dataset.get("seed", "k12-2026-11-baseline")),
        run=run,
        page_size=int(server.get("page_size", 50)),
        page_size_max=int(server.get("page_size_max", 200)),
        raw_limit=int(server.get("raw_limit", 256 * 1024)),
        raw_hard_limit=int(server.get("raw_hard_limit", 2 * 1024 * 1024)),
        thinking_limit=int(server.get("thinking_limit", 256 * 1024)),
    )

    # 环境变量覆盖（demo / 测试常用）
    overrides: dict[str, Any] = {}
    if os.environ.get("K12_HOST"):
        overrides["host"] = os.environ["K12_HOST"]
    if os.environ.get("K12_PORT"):
        overrides["port"] = _env_int("K12_PORT", config.port)
    for env_name, field_name in (
        ("K12_DB", "db_path"),
        ("K12_DATASET", "dataset_path"),
        ("K12_EXCLUDE", "exclude_file"),
        ("K12_WEB", "web_dir"),
    ):
        if os.environ.get(env_name):
            overrides[field_name] = Path(os.environ[env_name]).resolve()
    if overrides:
        config = replace(config, **overrides)
    return config


def load_config(path: str | Path | None = None) -> Config:
    """读取 config.yaml（默认项目根目录），不存在时使用内置默认值。"""
    raw = path or os.environ.get("K12_CONFIG") or (PROJECT_ROOT / "config.yaml")
    config_path = Path(raw).resolve()
    data: dict[str, Any] = {}
    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{config_path} 不是合法的 YAML 映射")
        data = loaded
    return build_config(data, config_path=config_path, root=config_path.parent)
