#!/usr/bin/env python3
"""前端接口契约自检：按 docs/FRONTEND.md §3 校验真实服务端。

只读（唯一的写请求是一个故意非法的 action，期望 400，不改变状态），
可以对正在跑的评测随时执行：

    .venv\\Scripts\\python scripts\\verify_contract.py --server http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys
from urllib.parse import quote

import httpx

STATUSES = {"online", "degraded", "offline", "unknown"}
STATES = {"pending", "running", "done", "failed", "reported"}


class Checker:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(base_url=self.base_url, timeout=30.0, trust_env=False)
        self.failures = 0
        self.passes = 0

    def check(self, label: str, condition: bool, detail: str = "") -> None:
        if condition:
            self.passes += 1
            print(f"  PASS  {label}")
        else:
            self.failures += 1
            print(f"  FAIL  {label}{(' — ' + detail) if detail else ''}")

    def get(self, path: str, **kwargs) -> httpx.Response:
        return self.client.get(path, **kwargs)

    def run(self) -> int:
        print(f"契约自检：{self.base_url}")
        print("\n[1] 静态前端")
        index = self.get("/")
        self.check("GET / → 200 HTML", index.status_code == 200 and "text/html" in index.headers.get("content-type", ""))
        self.check("index.html 引用 app.js", "./app.js" in index.text)
        self.check("GET /app.js → 200", self.get("/app.js").status_code == 200)
        self.check("GET /styles.css → 200", self.get("/styles.css").status_code == 200)

        print("\n[2] GET /api/stats")
        stats = self.get("/api/stats").json()
        self.check("必填字段齐全", all(key in stats for key in ("paused", "scope", "totals", "models", "agents")))
        scope = stats.get("scope") or {}
        totals = stats.get("totals") or {}
        self.check("scope 三个计数", all(isinstance(scope.get(key), int) for key in ("passages", "items", "models")))
        self.check(
            "totals 必填字段",
            all(
                key in totals
                for key in (
                    "item_runs", "done", "correct", "wrong", "unfinished", "accuracy",
                    "coverage", "failed_items", "timeout_items", "reported_items",
                    "processed_items", "progress", "completion", "latency_ms",
                )
            ),
        )
        self.check("恒等式：正确+错误=已完成", totals["correct"] + totals["wrong"] == totals["done"])
        self.check("恒等式：超时 ≤ 执行失败", 0 <= totals["timeout_items"] <= totals["failed_items"])
        self.check(
            "恒等式：已完成+执行失败+报告失败=已处理",
            totals["done"] + totals["failed_items"] + totals["reported_items"] == totals["processed_items"],
        )
        self.check(
            "恒等式：已处理+未完成=总条目",
            totals["processed_items"] + totals["unfinished"] == totals["item_runs"],
        )
        if totals["item_runs"]:
            self.check(
                "进度 = 已处理 ÷ 总条目",
                abs(totals["progress"] - totals["processed_items"] / totals["item_runs"]) < 1e-9,
            )
            self.check(
                "完成率 = 已完成 ÷ 总条目",
                abs(totals["completion"] - totals["done"] / totals["item_runs"]) < 1e-9,
            )
        if scope.get("items") and scope.get("models"):
            self.check("总条目 = 小题 × 模型", totals["item_runs"] == scope["items"] * scope["models"])
        if totals["done"]:
            accuracy = totals["accuracy"]
            self.check(
                "总正确率 = 正确 ÷ 已完成",
                accuracy is not None and abs(accuracy - totals["correct"] / totals["done"]) < 1e-9,
            )
            self.check("延迟 p50/p95 有值", totals["latency_ms"].get("p50") is not None)
        else:
            self.check("done=0 时 accuracy=null（页面显示 —）", totals["accuracy"] is None)

        models = stats.get("models") or []
        self.check("models 非空", bool(models))
        for entry in models:
            required = (
                "model", "agent", "items", "done", "correct", "wrong",
                "failed", "reported", "timeouts", "processed", "progress", "completion",
                "accuracy", "p50_ms", "p95_ms",
            )
            self.check(f"模型 {entry.get('model')} 字段", all(key in entry for key in required))
            self.check(f"模型 {entry.get('model')} 状态合法", entry.get("status", "online") in STATUSES)
            self.check(
                f"模型 {entry.get('model')} 逐模型恒等式",
                entry["correct"] + entry["wrong"] == entry["done"],
            )
            self.check(
                f"模型 {entry.get('model')} 已处理恒等式",
                entry["done"] + entry["failed"] + entry["reported"] == entry["processed"],
            )
            self.check(
                f"模型 {entry.get('model')} 超时 ≤ 执行失败",
                0 <= entry["timeouts"] <= entry["failed"],
            )

        agents = stats.get("agents") or []
        self.check("agents 非空（三台端点）", len(agents) >= 1)
        for agent in agents:
            self.check(f"端点 {agent.get('name')} 字段", all(key in agent for key in ("name", "model", "status", "online")))
            self.check(f"端点 {agent.get('name')} 状态合法", agent.get("status") in STATUSES)
        self.check("types（分题型）存在", isinstance(stats.get("types"), list) and len(stats["types"]) > 0)
        self.check(
            "scoring.grammar_fill 三档存在",
            isinstance(stats.get("scoring", {}).get("grammar_fill"), dict)
            and all(key in stats["scoring"]["grammar_fill"] for key in ("s0", "s1", "s2")),
        )
        self.check("events 是数组", isinstance(stats.get("events"), list))
        self.check("run/dataset 存在", isinstance(stats.get("run"), dict) and isinstance(stats.get("dataset"), dict))

        print("\n[3] GET /api/tasks")
        listing = self.get("/api/tasks", params={"page": 1, "page_size": 5}).json()
        self.check("分页字段", all(key in listing for key in ("page", "page_size", "pages", "total", "items")))
        self.check("page_size 生效", len(listing["items"]) <= 5)
        if listing["items"]:
            item = listing["items"][0]
            self.check(
                "列表字段",
                all(
                    key in item
                    for key in ("task_id", "model", "item_id", "type", "ord", "state", "item_count",
                                "correct", "wrong", "latency_ms", "finished_at", "error", "stem",
                                "thinking_chars", "done_reason")
                ),
            )
            self.check("state 合法", item["state"] in STATES)
        model = models[0]["model"] if models else ""
        filtered = self.get("/api/tasks", params={"model": model, "status": "done", "page": 1}).json()
        self.check("过滤 model+done 生效", all(row["model"] == model and row["state"] == "done" for row in filtered["items"]))

        print("\n[4] GET /api/tasks/{id}")
        if listing["items"]:
            task_id = listing["items"][0]["task_id"]
            detail = self.get("/api/tasks/" + quote(task_id, safe=""))
            self.check("详情 200", detail.status_code == 200)
            body = detail.json()
            self.check(
                "详情字段",
                all(
                    key in body
                    for key in ("task_id", "model", "item_id", "type", "state", "item_count", "gold",
                                "raw", "parsed", "correct", "wrong", "thinking", "thinking_chars",
                                "thinking_truncated", "done_reason")
                ),
            )
            self.check("gold 是数组", isinstance(body["gold"], list))
            if body["state"] == "done":
                parsed = body.get("parsed") or {}
                self.check("已完成详情含逐题判分", isinstance(parsed.get("results"), list) and len(parsed["results"]) > 0)
                self.check("逐题结果带 status", all("status" in row for row in parsed.get("results") or []))
        self.check("不存在的任务 → 404", self.get("/api/tasks/not-a-task").status_code == 404)

        print("\n[5] GET /api/export.csv")
        export = self.get("/api/export.csv")
        self.check("200 + text/csv", export.status_code == 200 and "text/csv" in export.headers.get("content-type", ""))
        self.check("attachment 头", "attachment" in export.headers.get("content-disposition", ""))
        self.check("UTF-8 BOM", export.content.startswith(b"\xef\xbb\xbf"))
        lines = export.content.decode("utf-8-sig").splitlines()
        self.check(
            "表头",
            lines[0].startswith("task_id,model,item_id,type,ord,state,q_no,pred,gold,result"),
        )
        self.check("有数据行", len(lines) > 1)

        print("\n[6] GET /api/export-thinking.csv")
        thinking_export = self.get("/api/export-thinking.csv")
        self.check(
            "200 + text/csv",
            thinking_export.status_code == 200
            and "text/csv" in thinking_export.headers.get("content-type", ""),
        )
        self.check("UTF-8 BOM", thinking_export.content.startswith(b"\xef\xbb\xbf"))
        thinking_lines = thinking_export.content.decode("utf-8-sig").splitlines()
        self.check(
            "表头",
            thinking_lines
            and thinking_lines[0].startswith("task_id,model,item_id,type,state,thinking_chars"),
        )

        print("\n[7] POST /api/control（非法 action，预期 400，不改状态）")
        response = self.client.post("/api/control", json={"action": "__contract_check__"})
        self.check("未知 action → 400", response.status_code == 400)

        print(f"\n结果：{self.passes} PASS / {self.failures} FAIL")
        self.client.close()
        return 0 if self.failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="前端接口契约自检（只读）")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    args = parser.parse_args(argv)
    try:
        return Checker(args.server).run()
    except httpx.HTTPError as exc:
        print(f"无法连接 {args.server}：{type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
