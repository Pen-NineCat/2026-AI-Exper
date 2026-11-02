"""命令行入口：`python -m server serve|import|reset`。"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .config import load_config
from .dataset import import_dataset
from .db import Database


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="config.yaml 路径（默认项目根目录）")


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .app import create_app

    config = load_config(args.config)
    if args.host:
        config = replace(config, host=args.host)
    if args.port:
        config = replace(config, port=args.port)
    if args.reload:
        # reload 需要 import 字符串，走 server:app 惰性属性
        import os

        os.environ["K12_CONFIG"] = str(config.config_path)
        uvicorn.run("server:app", host=config.host, port=config.port, reload=True)
        return 0
    uvicorn.run(create_app(config), host=config.host, port=config.port)
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db = Database(config.db_path)
    try:
        info = import_dataset(db, config, force=args.force)
    finally:
        db.close()
    if info.get("imported"):
        print(
            f"导入完成：{info['kept_passages']} 篇 / {info['kept_items']} 小题 → {config.db_path}"
            "（模型任务在 Agent 注册时自动生成）"
        )
    else:
        print(
            f"数据库已有 {info.get('db_items')} 个题目 / {info.get('db_tasks')} 条任务，跳过导入"
            f"（dataset sha256={info.get('sha256', '')[:12]}…；要重导请加 --force）"
        )
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    targets = [config.db_path, Path(str(config.db_path) + "-wal"), Path(str(config.db_path) + "-shm")]
    existing = [path for path in targets if path.exists()]
    if not existing:
        print(f"没有可删除的数据库：{config.db_path}")
        return 0
    if not args.yes:
        print("将删除：")
        for path in existing:
            print(f"  {path}")
        answer = input("确认删除？输入 yes 继续：").strip().lower()
        if answer != "yes":
            print("已取消。")
            return 1
    for path in existing:
        path.unlink()
        print(f"已删除 {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m server", description="K12 英语基准评测台 · 主机端")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="启动 FastAPI 服务（默认命令）")
    _add_config(serve)
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true", help="开发模式热重载")
    serve.set_defaults(func=cmd_serve)

    imp = sub.add_parser("import", help="导入数据集、生成任务")
    _add_config(imp)
    imp.add_argument("--force", action="store_true", help="清空已有任务并重导")
    imp.set_defaults(func=cmd_import)

    reset = sub.add_parser("reset", help="删除数据库文件（重新开始评测）")
    _add_config(reset)
    reset.add_argument("--yes", action="store_true", help="跳过确认")
    reset.set_defaults(func=cmd_reset)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover
        pass

    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        args = parser.parse_args(["serve", *(argv or [])])
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
