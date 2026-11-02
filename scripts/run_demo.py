#!/usr/bin/env python3
"""一键本地跑通：服务端 + 3 个 mock Ollama 模型设备 + 3 个 Agent。

本机没有三台模型笔记本时用它做端到端验收：服务端、Agent、判分、断点续跑全部
跑真实代码，只有"模型推理"由 mock/mock_ollama.py 代替（读真实数据集、按画像
正确率合成答案并缩放耗时）。

    .venv\\Scripts\\python scripts\\run_demo.py --limit 5 --speed 0.02   # 烟测
    .venv\\Scripts\\python scripts\\run_demo.py --speed 0.02            # 全量
    .venv\\Scripts\\python scripts\\run_demo.py --fresh --speed 0.02    # 清库重跑

默认把子进程日志写到 data/logs/，结束后校验不变量并导出 data/export.csv
与 data/export-thinking.csv（思维链，调试/分析用）。
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server.config import load_config  # noqa: E402

LOG_DIR = ROOT / "data" / "logs"
EXPORT_PATH = ROOT / "data" / "export.csv"
THINKING_EXPORT_PATH = ROOT / "data" / "export-thinking.csv"

#: 绕过系统/环境代理：主机与 mock 设备都在本机/热点局域网
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

#: demo 用三台 mock 模型设备。端点 id / 模型 tag 由 Agent 自己注册给服务器，
#: 这里只是 mock 进程的启动参数，与主机 config.yaml 无关。
DEMO_DEVICES = (
    {"name": "laptop-1", "model": "llama3.1:8b", "seed": 42},
    {"name": "laptop-2", "model": "deepseek-r1:14b", "seed": 43},
    {"name": "laptop-3", "model": "qwen3.8:27b", "seed": 44},
)


# ---------------------------------------------------------------------------
# HTTP 小工具（只用标准库，避免 demo 自己再依赖一套客户端）
# ---------------------------------------------------------------------------
def get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with OPENER.open(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for(url: str, *, timeout_s: float = 120.0, label: str = "") -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_error = ""
    while time.time() < deadline:
        try:
            return get_json(url, timeout=5.0)
        except (urllib.error.URLError, ConnectionError, TimeoutError, ValueError) as exc:
            last_error = str(exc)
            time.sleep(0.5)
    raise SystemExit(f"等待 {label or url} 超时：{last_error}")


# ---------------------------------------------------------------------------
# 进程管理
# ---------------------------------------------------------------------------
class Demo:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.config = load_config(args.config)
        self.port = args.port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.processes: list[tuple[str, subprocess.Popen]] = []
        self.log_files: list[Any] = []
        self.finished_cleanly = False

    # ------------------------------------------------------------------
    def log_path(self, name: str) -> Path:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        return LOG_DIR / f"{name}.log"

    def spawn(self, name: str, argv: list[str]) -> subprocess.Popen:
        handle = self.log_path(name).open("w", encoding="utf-8", buffering=1)
        self.log_files.append(handle)
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        process = subprocess.Popen(
            argv,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )
        self.processes.append((name, process))
        print(f"[demo] 启动 {name}（pid {process.pid}，日志 data/logs/{name}.log）")
        return process

    def cleanup(self) -> None:
        for name, process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            print(f"[demo] 已停止 {name}（exit={process.returncode}）")
        for handle in self.log_files:
            handle.close()

    # ------------------------------------------------------------------
    def assert_port_free(self, port: int, label: str) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"[demo] {label} 端口 {port} 已被占用；先停掉旧进程，或用 --port/--mock-port-base 换端口")

    def fresh_db(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(self.config.db_path) + suffix)
            if path.exists():
                path.unlink()
                print(f"[demo] 删除旧库 {path}")

    def start_server(self) -> None:
        self.assert_port_free(self.port, "服务端")
        self.spawn(
            "server",
            [
                sys.executable, "-m", "server", "serve",
                "--config", str(self.args.config),
                "--host", "127.0.0.1",
                "--port", str(self.port),
            ],
        )
        stats = wait_for(f"{self.base_url}/api/stats", timeout_s=self.args.startup_timeout, label="服务端")
        print(
            f"[demo] 服务端就绪：{stats['scope']['passages']} 篇 / {stats['scope']['items']} 小题"
            "（模型任务随 Agent 注册自动生成）"
        )

    def start_devices(self) -> list[tuple[Any, int]]:
        devices = []
        for index, spec in enumerate(DEMO_DEVICES):
            port = self.args.mock_port_base + index
            self.assert_port_free(port, f"mock {spec['model']}")
            self.spawn(
                f"mock-{spec['name']}",
                [
                    sys.executable, str(ROOT / "mock" / "mock_ollama.py"),
                    "--port", str(port),
                    "--model", spec["model"],
                    "--speed", str(self.args.speed),
                    "--seed", str(spec["seed"]),
                ],
            )
            wait_for(f"http://127.0.0.1:{port}/api/tags", timeout_s=60, label=f"mock {spec['model']}")
            devices.append((spec, port))
            print(f"[demo] mock 设备就绪：{spec['model']} → :{port}")
        return devices

    def start_agents(self, devices: list[tuple[Any, int]]) -> None:
        for spec, port in devices:
            argv = [
                sys.executable, str(ROOT / "agent.py"),
                "--server", self.base_url,
                "--name", spec["name"],
                "--ollama", f"http://127.0.0.1:{port}",
            ]
            if self.args.limit:
                argv.extend(["--limit", str(self.args.limit)])
            self.spawn(f"agent-{spec['name']}", argv)

    # ------------------------------------------------------------------
    def monitor(self) -> dict[str, Any]:
        deadline = None if self.args.timeout <= 0 else time.time() + self.args.timeout
        last_line = ""
        while True:
            stats = get_json(f"{self.base_url}/api/stats")
            totals = stats["totals"]
            done = totals["done"]
            item_runs = totals["item_runs"]
            accuracy = totals["accuracy"]
            exec_failed = totals.get("failed_items", 0)
            reported = totals.get("reported_items", 0)
            processed = totals.get("processed_items", done + exec_failed + reported)
            per_model = " ".join(
                f"{entry['model'].split(':')[0]} {entry['done']}/{entry['items']}"
                for entry in stats["models"]
            )
            agents = " ".join(f"{entry['name']}:{entry['status'][:4]}" for entry in stats["agents"])
            progress = totals.get("progress")
            completion = totals.get("completion")
            progress_text = "—" if progress is None else f"{progress * 100:.1f}%"
            completion_text = "—" if completion is None else f"{completion * 100:.1f}%"
            line = (
                f"[进度] 已处理 {processed}/{item_runs}（进度 {progress_text}，完成率 {completion_text}，"
                f"执行失败 {exec_failed}，报告失败 {reported}）"
                f" 正确率 {'—' if accuracy is None else f'{accuracy * 100:.1f}%'}"
                f" | {per_model or '等待模型注册'} | {agents or '等待端点注册'}"
            )
            if line != last_line:
                print(line)
                last_line = line

            alive = [(name, proc) for name, proc in self.processes if name.startswith(("agent-", "server")) and proc.poll() is None]
            agents_alive = [item for item in alive if item[0].startswith("agent-")]
            server_alive = any(name == "server" for name, _ in alive)

            if not server_alive:
                self.dump_log_tail("server")
                raise SystemExit("[demo] 服务端意外退出，demo 失败")
            if not agents_alive:
                failed = [(name, proc) for name, proc in self.processes if name.startswith("agent-") and proc.poll() not in (0, None)]
                if failed:
                    for name, proc in failed:
                        self.dump_log_tail(name)
                    raise SystemExit(f"[demo] Agent 异常退出：{', '.join(f'{name}(exit={proc.returncode})' for name, proc in failed)}")
                return stats
            if processed >= item_runs and item_runs > 0 and len(stats["models"]) >= len(DEMO_DEVICES):
                return stats
            if deadline is not None and time.time() > deadline:
                print(f"[demo] 达到 --timeout {self.args.timeout}s，提前结束（任务未跑完）")
                return stats
            time.sleep(self.args.report)

    # ------------------------------------------------------------------
    def dump_log_tail(self, name: str, lines: int = 40) -> None:
        path = self.log_path(name)
        if not path.exists():
            return
        print(f"\n----- data/logs/{name}.log（最后 {lines} 行）-----")
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in content[-lines:]:
            print(line)
        print("------------------------------------------\n")

    # ------------------------------------------------------------------
    def verify(self, stats: dict[str, Any]) -> bool:
        totals = stats["totals"]
        ok = True
        done = totals["done"]
        exec_failed = totals.get("failed_items", 0)
        reported = totals.get("reported_items", 0)
        timeouts = totals.get("timeout_items", 0)
        processed = totals.get("processed_items", done + exec_failed + reported)
        checks = [
            ("正确 + 错误 = 已完成", totals["correct"] + totals["wrong"] == done),
            ("已完成 + 执行失败 + 报告失败 = 已处理", done + exec_failed + reported == processed),
            ("已处理 + 未完成 = 总条目", processed + totals["unfinished"] == totals["item_runs"]),
            ("超时 ≤ 执行失败", 0 <= timeouts <= exec_failed),
            ("模型全部由 Agent 自动注册", len(stats["models"]) == len(DEMO_DEVICES)),
            (
                "总条目 = 小题 × 已注册模型",
                totals["item_runs"] == stats["scope"]["items"] * stats["scope"]["models"],
            ),
        ]
        print("\n[demo] 不变量校验")
        for label, passed in checks:
            print(f"  {'PASS' if passed else 'FAIL'}  {label}")
            ok = ok and passed
        accuracy_text = "—" if totals["accuracy"] is None else f"{totals['accuracy'] * 100:.2f}%"
        progress = totals.get("progress")
        completion = totals.get("completion")
        progress_text = "—" if progress is None else f"{progress * 100:.2f}%"
        completion_text = "—" if completion is None else f"{completion * 100:.2f}%"
        print(
            f"\n[demo] 最终统计：已处理 {processed} / {totals['item_runs']}"
            f"（进度 {progress_text}，完成率 {completion_text}），"
            f"已完成 {done}，执行失败 {exec_failed}（其中超时 {timeouts}），报告失败 {reported}，"
            f"正确 {totals['correct']}，错误 {totals['wrong']}，正确率 {accuracy_text}"
        )
        if self.args.limit:
            print(f"[demo] 本次为烟测（每台 --limit {self.args.limit}），未要求跑满全量")
        for entry in stats["models"]:
            model_accuracy = "—" if entry["accuracy"] is None else f"{entry['accuracy'] * 100:.2f}%"
            print(
                f"  {entry['model']:<20} done={entry['done']:>5} correct={entry['correct']:>5} "
                f"wrong={entry['wrong']:>5} failed={entry.get('failed', 0):>4} "
                f"reported={entry.get('reported', 0):>4} acc={model_accuracy} p50={entry['p50_ms']}ms"
            )
        grammar = stats.get("scoring", {}).get("grammar_fill", {})
        if grammar:
            print(
                "  语法填空 S0/S1/S2："
                + " / ".join("—" if value is None else f"{value * 100:.2f}%" for value in grammar.values())
            )
        thinking = stats.get("thinking") or {}
        print(
            f"  思维链：{thinking.get('tasks', 0)} 条任务 / {thinking.get('chars', 0)} 字符"
            f"（生成被截断 {thinking.get('generation_truncated', 0)} 条）"
        )
        return ok

    def save_export(self) -> None:
        EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with OPENER.open(f"{self.base_url}/api/export.csv", timeout=60) as response:
            body = response.read()
        EXPORT_PATH.write_bytes(body)
        rows = body.decode("utf-8-sig").splitlines()
        print(f"[demo] 导出 CSV：{EXPORT_PATH}（{len(rows) - 1} 行，含 BOM）")

        with OPENER.open(f"{self.base_url}/api/export-thinking.csv", timeout=60) as response:
            thinking_body = response.read()
        THINKING_EXPORT_PATH.write_bytes(thinking_body)
        thinking_rows = thinking_body.decode("utf-8-sig").splitlines()
        print(f"[demo] 导出思维链：{THINKING_EXPORT_PATH}（{len(thinking_rows) - 1} 条任务，含 BOM）")

    # ------------------------------------------------------------------
    def run(self) -> int:
        print("[demo] K12 英语基准评测台 · 本地端到端 demo")
        print(f"[demo] 项目：{ROOT}")
        if self.args.fresh:
            self.fresh_db()
        try:
            self.start_server()
            devices = self.start_devices()
            self.start_agents(devices)
            stats = self.monitor()
            ok = self.verify(stats)
            self.save_export()
            self.finished_cleanly = ok
            return 0 if ok else 1
        except KeyboardInterrupt:
            print("\n[demo] 收到 Ctrl+C，停止所有子进程")
            return 130
        finally:
            self.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地端到端 demo（服务端 + mock 模型设备 + Agent）")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mock-port-base", type=int, default=11434)
    parser.add_argument("--speed", type=float, default=0.02, help="mock 模型耗时缩放（0.02 ≈ 50 倍速）")
    parser.add_argument("--limit", type=int, default=0, help="每个 Agent 只跑 N 条（0 = 全部）")
    parser.add_argument("--fresh", action="store_true", help="启动前删除旧数据库，从零开跑")
    parser.add_argument("--report", type=float, default=2.0, help="进度打印间隔秒")
    parser.add_argument("--timeout", type=float, default=0, help="总时长上限秒（0 = 不限）")
    parser.add_argument("--startup-timeout", type=float, default=180, help="等待服务端就绪的秒数")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover
        pass
    args = parse_args(argv)
    try:
        import fastapi  # noqa: F401
        import httpx  # noqa: F401
    except ImportError:
        print("当前 Python 缺少 fastapi/httpx，请先按 README 建 .venv 并安装 requirements.txt")
        return 2
    return Demo(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
