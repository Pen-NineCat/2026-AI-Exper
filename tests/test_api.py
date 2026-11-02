"""服务端接口 / 状态机集成测试（TestClient，临时小数据集）。"""

from __future__ import annotations

import json
import sqlite3
from urllib.parse import quote

from server.db import Database
from server.util import iso_before

LLAMA = "llama3.1:8b"
DEEPSEEK = "deepseek-r1:14b"
QWEN = "qwen3.8:27b"

AGENTS = (("laptop-1", LLAMA), ("laptop-2", DEEPSEEK), ("laptop-3", QWEN))


def register(client, name="laptop-1", model=LLAMA, status="ok", note=""):
    return client.post(
        "/api/agent/register",
        json={"name": name, "model": model, "status": status, "note": note},
    )


def register_all(client):
    """三台端点各自注册自己的模型：任务在注册时才生成。"""
    for name, model in AGENTS:
        assert register(client, name=name, model=model).status_code == 200


def claim(client, name="laptop-1", model=LLAMA):
    response = client.post("/api/agent/next", json={"name": name, "model": model})
    assert response.status_code in (200, 204)
    return None if response.status_code == 204 else response.json()


def submit(client, task_id, raw=None, latency_ms=1000, error=None, name="laptop-1",
           thinking=None, done_reason=None, timed_out=None):
    body = {"task_id": task_id, "name": name, "latency_ms": latency_ms}
    if raw is not None:
        body["raw"] = raw
    if error is not None:
        body["error"] = error
    if thinking is not None:
        body["thinking"] = thinking
    if done_reason is not None:
        body["done_reason"] = done_reason
    if timed_out is not None:
        body["timed_out"] = timed_out
    return client.post("/api/agent/result", json=body)


def test_initial_stats(client):
    # 还没有 Agent 注册：模型清单为空，也没有任何任务（不再按 config.yaml 预生成）
    empty = client.get("/api/stats").json()
    assert empty["scope"] == {"passages": 4, "items": 12, "models": 0}
    assert empty["totals"]["item_runs"] == 0
    assert empty["models"] == [] and empty["agents"] == []

    register_all(client)
    stats = client.get("/api/stats").json()
    assert stats["paused"] is False
    assert stats["scope"] == {"passages": 4, "items": 12, "models": 3}
    totals = stats["totals"]
    assert totals["item_runs"] == 36
    assert totals["done"] == 0
    assert totals["unfinished"] == 36
    assert totals["accuracy"] is None
    assert totals["coverage"] == 0
    assert totals["latency_ms"] == {"p50": None, "p95": None, "mean": None}
    assert len(stats["models"]) == 3
    assert all(entry["items"] == 12 and entry["done"] == 0 for entry in stats["models"])
    # 刚注册、心跳新鲜且没有失败原因 → 在线（不再等 ollama 模型清单）
    assert all(entry["status"] == "online" for entry in stats["agents"])
    assert sum(entry["items"] for entry in stats["types"]) == 36
    assert stats["scoring"]["grammar_fill"] == {"s0": None, "s1": None, "s2": None}
    assert stats["dataset"]["name"] == "tiny"
    assert stats["run"]["label"] == "测试 run"
    # 恒等式
    assert totals["correct"] + totals["wrong"] == totals["done"]
    assert totals["done"] + totals["unfinished"] == totals["item_runs"]  # 初始全 pending
    assert totals["processed_items"] + totals["unfinished"] == totals["item_runs"]


def test_agent_self_registration_creates_tasks(client):
    """端点 id 与模型完全由 Agent 上报：注册即建该模型的任务，无需配置预置。"""
    response = register(client, name="edge-9", model="mistral:7b")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "edge-9" and body["model"] == "mistral:7b"
    assert body["tasks_created"] == 4  # 4 篇 × 每篇一条任务

    stats = client.get("/api/stats").json()
    assert stats["scope"]["models"] == 1
    assert [entry["model"] for entry in stats["models"]] == ["mistral:7b"]
    assert [entry["name"] for entry in stats["agents"]] == ["edge-9"]
    assert stats["totals"]["item_runs"] == 12  # 4 篇的 12 小题

    task = claim(client, "edge-9", "mistral:7b")
    assert task and task["task_id"].startswith("mistral:7b|")

    # 没有注册过的端点不能冒领（也不会凭空生成 LLAMA 的任务）
    ghost = client.post("/api/agent/next", json={"name": "laptop-1", "model": LLAMA})
    assert ghost.status_code == 409


def test_model_outside_ollama_is_supported(client):
    """闭源/联网模型不一定在 ollama list 里：照常注册、在线、派发与判分。"""
    model = "gpt-5.1-cloud"
    response = register(client, name="node-cloud", model=model)
    assert response.status_code == 200
    assert response.json()["model"] == model

    stats = client.get("/api/stats").json()
    assert [entry["model"] for entry in stats["models"]] == [model]
    assert stats["agents"][0]["status"] == "online"
    assert stats["agents"][0]["note"] == ""

    task = claim(client, "node-cloud", model)
    assert task and task["task_id"].startswith(model + "|")
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert submit(client, task["task_id"], json.dumps(detail["gold"]), name="node-cloud").status_code == 200
    assert client.get("/api/stats").json()["totals"]["done"] == detail["item_count"]


def test_old_agent_payload_with_tags_is_ignored(client):
    """旧 Agent 仍带 tags 字段也不影响：可用性不再看模型清单。"""
    response = client.post(
        "/api/agent/register",
        json={"name": "legacy", "model": "ghost:1b", "tags": ["other:1b"], "status": "ok", "note": ""},
    )
    assert response.status_code == 200
    stats = client.get("/api/stats").json()
    assert stats["agents"][0]["status"] == "online"
    assert stats["agents"][0]["note"] == ""

    heartbeat = client.post(
        "/api/agent/heartbeat",
        json={"name": "legacy", "model": "ghost:1b", "status": "ok", "tags": ["other:1b"], "note": ""},
    )
    assert heartbeat.status_code == 200
    assert client.get("/api/stats").json()["agents"][0]["status"] == "online"


def test_heartbeat_autoregisters_unknown_agent(client):
    heartbeat = client.post(
        "/api/agent/heartbeat",
        json={"name": "node-h", "model": LLAMA, "status": "ok", "note": ""},
    )
    assert heartbeat.status_code == 200
    stats = client.get("/api/stats").json()
    assert [entry["name"] for entry in stats["agents"]] == ["node-h"]
    assert stats["agents"][0]["status"] == "online"
    assert [entry["model"] for entry in stats["models"]] == [LLAMA]
    assert stats["totals"]["item_runs"] == 12

    # 没注册过的端点不带 model 心跳：409，让它先注册
    bad = client.post("/api/agent/heartbeat", json={"name": "node-x"})
    assert bad.status_code == 409
    assert "尚未注册" in bad.json()["detail"]


def test_next_requires_registration(client):
    response = client.post("/api/agent/next", json={"name": "ghost", "model": LLAMA})
    assert response.status_code == 409
    assert "尚未注册" in response.json()["detail"]


def test_reregister_with_new_model_takes_over(client):
    assert register(client).status_code == 200
    task = claim(client)
    assert task and task["task_id"].startswith(LLAMA + "|")

    # 同一端点换了模型：允许重新注册，旧模型下 running 的任务立刻收回
    changed = register(client, name="laptop-1", model=QWEN)
    assert changed.status_code == 200
    assert changed.json()["tasks_created"] == 4
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "pending" and detail["agent"] is None

    stats = client.get("/api/stats").json()
    agent = next(entry for entry in stats["agents"] if entry["name"] == "laptop-1")
    assert agent["model"] == QWEN
    assert stats["scope"]["models"] == 2  # 旧的 LLAMA 任务仍保留给别的端点

    # 旧模型的任务不能用新模型的身份提交
    late = submit(client, task["task_id"], "[]")
    assert late.status_code == 409
    assert "模型不匹配" in late.json()["error"]

    # 心跳仍然校验模型归属
    mismatch = client.post(
        "/api/agent/heartbeat", json={"name": "laptop-1", "model": LLAMA, "status": "ok"}
    )
    assert mismatch.status_code == 409


def test_two_agents_share_same_model(client):
    assert register(client, name="node-a", model=LLAMA).status_code == 200
    second = register(client, name="node-b", model=LLAMA)
    assert second.status_code == 200
    assert second.json()["tasks_created"] == 0  # 任务只建一次

    stats = client.get("/api/stats").json()
    assert [entry["model"] for entry in stats["models"]] == [LLAMA]
    assert stats["models"][0]["items"] == 12
    assert len(stats["agents"]) == 2
    assert set(stats["models"][0]["agents"]) == {"node-a", "node-b"}

    first = claim(client, "node-a", LLAMA)
    second_task = claim(client, "node-b", LLAMA)
    assert first and second_task
    assert first["task_id"] != second_task["task_id"]


def test_full_task_flow(client):
    assert register(client).status_code == 200
    stats = client.get("/api/stats").json()
    assert stats["agents"][0]["status"] == "online"
    assert stats["models"][0]["status"] == "online"

    task = claim(client)
    assert task and task["task_id"].startswith(LLAMA + "|")
    assert "Passage" in task["prompt"]
    assert task["params"]["num_ctx"] == 32768
    assert task["params"]["num_predict"] == -1  # 不设独立 token 上限，避免思维链吃满预算
    assert "think" not in task["params"]  # 默认交给模型，不强制下发
    assert task["params"]["temperature"] == 0

    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "running"
    assert detail["gold"]
    gold = detail["gold"]
    assert len(gold) == task["item_count"]

    response = submit(client, task["task_id"], json.dumps(gold))
    body = response.json()
    assert response.status_code == 200 and body["status"] == "ok"
    assert body["correct"] == len(gold) and body["wrong"] == 0

    stats = client.get("/api/stats").json()
    assert stats["totals"]["done"] == len(gold)
    assert stats["totals"]["correct"] == len(gold)
    assert stats["totals"]["accuracy"] == 1.0
    assert stats["totals"]["correct"] + stats["totals"]["wrong"] == stats["totals"]["done"]

    # 幂等：重复提交不再计分
    duplicate = submit(client, task["task_id"], json.dumps(gold))
    assert duplicate.status_code == 200
    assert duplicate.json()["status"] == "duplicate"
    assert client.get("/api/stats").json()["totals"]["done"] == len(gold)

    # 列表 / 详情 / 导出
    listing = client.get("/api/tasks", params={"model": LLAMA, "status": "done", "page": 1}).json()
    assert listing["total"] == 1
    assert listing["items"][0]["task_id"] == task["task_id"]
    assert listing["items"][0]["type_label"]
    assert listing["items"][0]["stem"]

    finished = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert finished["state"] == "done"
    assert finished["parsed"]["parse_status"] == "ok"
    assert finished["item"]["item_count"] == len(gold)
    assert finished["raw"] == json.dumps(gold)
    assert len(finished["parsed"]["results"]) == len(gold)

    csv_response = client.get("/api/export.csv")
    assert csv_response.status_code == 200
    assert csv_response.headers["content-type"].startswith("text/csv")
    assert "attachment" in csv_response.headers["content-disposition"]
    body = csv_response.content
    assert body.startswith(b"\xef\xbb\xbf")
    lines = body.decode("utf-8-sig").splitlines()
    assert lines[0].startswith("task_id,model,item_id,type,ord,state")
    # 只注册了 laptop-1：4 篇 / 4 条任务。已完成那条逐题一行，其余 3 条各一行
    total_tasks = client.get("/api/tasks", params={"page": 1}).json()["total"]
    assert total_tasks == 4
    assert len(lines) == 1 + (total_tasks - 1) + len(gold)


def test_v1_db_gets_quarantine_and_thinking_columns(tmp_path):
    """v1 老库（items 无隔离列、tasks 无思维链列）打开时先补列再建索引。"""
    path = tmp_path / "v1.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE items(item_id TEXT PRIMARY KEY, type TEXT, confidence TEXT, ord INTEGER,
                           item_count INTEGER, payload TEXT);
        CREATE TABLE tasks(id TEXT PRIMARY KEY, model TEXT, item_id TEXT, ord INTEGER, state TEXT,
                           attempts INTEGER DEFAULT 0, agent TEXT, claimed_at TEXT,
                           not_before TEXT, finished_at TEXT, correct INTEGER DEFAULT 0,
                           wrong INTEGER DEFAULT 0, latency_ms INTEGER, raw TEXT, parsed TEXT,
                           error TEXT);
        INSERT INTO items(item_id, type, ord, item_count, payload) VALUES('i1','reading',1,1,'{}');
        INSERT INTO tasks(id, model, item_id, ord, state)
        VALUES('llama3.1:8b|i1','llama3.1:8b','i1',1,'done');
        """
    )
    connection.commit()
    connection.close()

    db = Database(path)
    try:
        item_columns = {row["name"] for row in db.query("PRAGMA table_info(items)")}
        task_columns = {row["name"] for row in db.query("PRAGMA table_info(tasks)")}
        assert {"quarantined", "quarantine_reason", "quarantined_at"} <= item_columns
        assert {"thinking", "thinking_chars", "done_reason"} <= task_columns
        row = db.query_one("SELECT thinking, thinking_chars, done_reason FROM tasks")
        assert row["thinking"] is None and row["thinking_chars"] is None
        assert row["done_reason"] is None
        assert db.scalar("SELECT COUNT(*) FROM tasks") == 1
    finally:
        db.close()


def test_legacy_db_gets_model_registry(tmp_path):
    """老库（按旧 config 预生成 tasks、没有 models 表）升级时自动补登记模型。"""
    path = tmp_path / "legacy.sqlite3"
    db = Database(path)
    db.execute(
        "INSERT INTO items(item_id, type, ord, item_count, payload) VALUES('i1','reading',1,1,'{}')"
    )
    for model in (LLAMA, QWEN):
        db.execute(
            "INSERT INTO tasks(id, model, item_id, ord, state, attempts) VALUES(?,?,?,?,?,?)",
            (f"{model}|i1", model, "i1", 1, "pending", 0),
        )
    db.close()

    reopened = Database(path)
    try:
        models = [
            row["name"]
            for row in reopened.query("SELECT name FROM models ORDER BY registered_at, name")
        ]
    finally:
        reopened.close()
    assert models == [LLAMA, QWEN]


def test_pause_and_resume(client):
    register(client)
    assert client.post("/api/control", json={"action": "pause"}).json()["paused"] is True
    assert claim(client) is None
    assert client.get("/api/stats").json()["paused"] is True

    assert client.post("/api/control", json={"action": "start"}).json()["paused"] is False
    assert claim(client) is not None


def test_unknown_control_action(client):
    response = client.post("/api/control", json={"action": "explode"})
    assert response.status_code == 400
    assert "explode" in response.json()["detail"]


def test_unknown_task(client):
    assert client.get("/api/tasks/does-not-exist").status_code == 404
    response = submit(client, "does-not-exist", "[]")
    assert response.status_code == 409


def test_model_mismatch(client):
    # 端点名与模型现在都由 Agent 自报：同名不同模型允许（换模型），
    # 但结果提交仍校验"任务模型 == 该端点注册的模型"。
    assert register(client, name="laptop-1", model=LLAMA).status_code == 200
    assert register(client, name="laptop-2", model=DEEPSEEK).status_code == 200

    task = claim(client, "laptop-1", LLAMA)
    response = submit(client, task["task_id"], "[]", name="laptop-2")
    assert response.status_code == 409
    assert "模型不匹配" in response.json()["error"]


def test_raw_limits(client):
    register(client)
    task = claim(client)
    too_large = "[" + "A" * 3000 + "]"
    response = submit(client, task["task_id"], too_large)
    assert response.status_code == 413
    assert response.json()["status"] == "error"

    padded = json.dumps(["A"]) + " " * 1500
    response = submit(client, task["task_id"], padded)
    assert response.status_code == 200
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["raw_truncated"] is True
    assert len(detail["raw"]) == 1024


def test_raw_truncation_counts_utf8_bytes(client):
    register(client)
    task = claim(client)
    # 中文 1 字 3 字节：按字符数截断会保留 ~1800 字节，按字节截断必须 ≤ 1024
    raw = json.dumps(["A"]) + "中" * 600
    response = submit(client, task["task_id"], raw)
    assert response.status_code == 200
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["raw_truncated"] is True
    assert len(detail["raw"].encode("utf-8")) <= 1024
    assert "中" in detail["raw"]


def test_thinking_persisted_with_result(client):
    """思维链随结果回传：落库、详情/列表/统计可见、可导出，且不影响判分。"""
    register(client)
    task = claim(client)
    task_path = "/api/tasks/" + quote(task["task_id"], safe="")
    gold = client.get(task_path).json()["gold"]
    raw = json.dumps({str(index): answer for index, answer in enumerate(gold, start=1)}, ensure_ascii=False)
    reasoning = "先读题干，再逐个排除选项；最终按题号输出答案，不解释。"

    response = submit(
        client, task["task_id"], raw=raw, thinking=reasoning, done_reason="stop"
    )
    assert response.status_code == 200 and response.json()["status"] == "ok"
    assert response.json()["correct"] == len(gold)

    detail = client.get(task_path).json()
    assert detail["thinking"] == reasoning
    assert detail["thinking_chars"] == len(reasoning)
    assert detail["thinking_truncated"] is False
    assert detail["done_reason"] == "stop"
    assert detail["parsed"]["parse_status"] == "ok"

    listing = client.get("/api/tasks", params={"model": LLAMA, "status": "done"}).json()
    assert listing["items"][0]["thinking_chars"] == len(reasoning)
    assert listing["items"][0]["done_reason"] == "stop"

    stats = client.get("/api/stats").json()
    assert stats["thinking"] == {"tasks": 1, "chars": len(reasoning), "generation_truncated": 0}

    export = client.get("/api/export-thinking.csv")
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("text/csv")
    body = export.content.decode("utf-8-sig")
    assert body.startswith("task_id,model,item_id,type,state,thinking_chars")
    assert reasoning in body


def test_thinking_extracted_from_inline_think_block(client):
    """旧版/未标注思考能力的模型把思考混在正文里：服务端从 <think> 块兜底提取。"""
    register(client)
    task = claim(client)
    task_path = "/api/tasks/" + quote(task["task_id"], safe="")
    gold = client.get(task_path).json()["gold"]
    raw_body = json.dumps({str(index): answer for index, answer in enumerate(gold, start=1)}, ensure_ascii=False)
    reasoning = "第 1 题定位到第二段，其他题用排除法。"
    raw = f"<think>\n{reasoning}\n</think>\n\n{raw_body}"

    response = submit(client, task["task_id"], raw=raw, done_reason="stop")
    assert response.status_code == 200
    detail = client.get(task_path).json()
    assert detail["thinking"] == reasoning
    assert detail["thinking_chars"] == len(reasoning)
    assert detail["parsed"]["parse_status"] == "ok"  # 判分仍按剥离思考块后的正文


def test_thinking_truncated_without_rejecting_result(client):
    """思维链超长只截断落库，不 413、不影响任务完成；done_reason 留给分析。"""
    register(client)
    task = claim(client)
    reasoning = "想" * 600  # 1800 bytes > thinking_limit=1024
    response = submit(
        client,
        task["task_id"],
        raw=json.dumps(["A", "B"]),
        thinking=reasoning,
        done_reason="length",
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["thinking_chars"] == len(reasoning)
    assert detail["thinking_truncated"] is True
    assert len(detail["thinking"].encode("utf-8")) <= 1024
    assert "想" in detail["thinking"]
    assert detail["done_reason"] == "length"
    assert client.get("/api/stats").json()["thinking"]["generation_truncated"] == 1


def test_thinking_saved_for_problem_report(client):
    register(client)
    task = claim(client)
    reasoning = "检查后发现第 3 题只有 A/B 两个选项，无法作答。"
    response = submit(
        client,
        task["task_id"],
        raw=json.dumps({"error": "选项缺失"}, ensure_ascii=False),
        thinking=reasoning,
    )
    assert response.status_code == 200
    assert response.json()["status"] == "quarantined"
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["thinking"] == reasoning
    assert detail["thinking_chars"] == len(reasoning)


def _requeue_front(service, task_id):
    """把任务放回 pending 并排到最前，模拟退避结束后的再次领取。"""
    service.db.execute(
        "UPDATE tasks SET state = 'pending', agent = NULL, claimed_at = NULL, not_before = NULL, ord = -1 WHERE id = ?",
        (task_id,),
    )


def test_error_retry_then_failed_and_retry_failed(client, service):
    register(client)
    task = claim(client)
    task_id = task["task_id"]

    first = submit(client, task_id, error="Ollama 连接失败：connection refused").json()
    assert first["state"] == "pending" and first["attempts"] == 1
    assert client.get("/api/stats").json()["agents"][0]["note"].startswith("Ollama 连接失败")

    _requeue_front(service, task_id)
    again = claim(client)
    assert again["task_id"] == task_id
    second = submit(client, task_id, error="boom").json()
    assert second["state"] == "pending" and second["attempts"] == 2

    _requeue_front(service, task_id)
    again = claim(client)
    assert again["task_id"] == task_id
    third = submit(client, task_id, error="boom").json()
    assert third["state"] == "failed" and third["attempts"] == 3

    stats = client.get("/api/stats").json()
    totals = stats["totals"]
    assert totals["failed_items"] == task["item_count"]
    assert totals["reported_items"] == 0
    assert totals["processed_items"] == totals["failed_items"]
    assert totals["unfinished"] == totals["item_runs"] - totals["processed_items"]
    assert totals["completion"] == 0
    assert abs(totals["progress"] - totals["processed_items"] / totals["item_runs"]) < 1e-9
    # 执行失败不隔离题目、不产生题目异常记录
    assert stats["quarantine"]["items"] == 0
    assert client.get("/api/issues").json()["total"] == 0

    response = client.post("/api/control", json={"action": "retry_failed"}).json()
    assert response["affected"] == 1
    detail = client.get("/api/tasks/" + quote(task_id, safe="")).json()
    assert detail["state"] == "pending" and detail["attempts"] == 0


def test_timeout_marks_failed_without_requeue(client, service):
    register(client)
    task = claim(client)
    service.db.execute(
        "UPDATE tasks SET claimed_at = ? WHERE id = ?", (iso_before(10_000), task["task_id"])
    )
    result = service.maintenance_once()
    assert result["timeout"] == 1
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "failed"
    assert detail["done_reason"] == "timeout"
    assert detail["attempts"] == 1  # 不回队，所以没有第二次领取
    assert "不自动重排" in detail["error"]

    stats = client.get("/api/stats").json()
    assert stats["totals"]["failed_items"] == task["item_count"]
    assert stats["totals"]["timeout_items"] == task["item_count"]
    # 没有回到 pending，Agent 不能再领到同一条
    assert service.db.scalar("SELECT state FROM tasks WHERE id = ?", (task["task_id"],)) == "failed"


def test_timeout_result_saves_partial_output(client, service):
    """Agent 超时回传：一次就判 failed，并把部分正文/思维链留存。"""
    register(client)
    task = claim(client)
    response = submit(
        client,
        task["task_id"],
        raw="重复答案" * 80,
        thinking="先读第二段，然后开始重复…" * 20,
        error="生成超时：880s 内未结束（模型可能陷入重复输出），已中止并保留部分输出",
        done_reason="timeout",
        timed_out=True,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["state"] == "failed"

    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "failed"
    assert detail["attempts"] == 1  # 不因超时重排
    assert detail["done_reason"] == "timeout"
    assert detail["parse_status"] == "timeout"
    assert detail["raw"].startswith("重复答案")
    assert detail["thinking"].startswith("先读第二段")
    assert detail["thinking_chars"] == len(detail["thinking"])

    stats = client.get("/api/stats").json()
    assert stats["totals"]["failed_items"] == task["item_count"]
    assert stats["totals"]["timeout_items"] == task["item_count"]
    assert stats["totals"]["unfinished"] == stats["totals"]["item_runs"] - task["item_count"]
    assert service.db.scalar("SELECT state FROM tasks WHERE id = ?", (task["task_id"],)) == "failed"


def test_timeout_without_error_is_not_graded(client):
    """只传 done_reason=timeout 且漏传 error 时，也不能拿部分输出去判分。"""
    register(client)
    task = claim(client)
    response = submit(
        client,
        task["task_id"],
        raw='{"1":"A"}',
        done_reason="timeout",
    )
    assert response.status_code == 200
    assert response.json()["state"] == "failed"
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "failed"
    assert detail["correct"] == 0 and detail["wrong"] == 0
    assert "timed_out" in detail["error"]


def test_legacy_read_timeout_is_not_requeued(client):
    """旧版 Agent（stream=False）只发 ReadTimeout，也应按超时判 failed。"""
    register(client)
    task = claim(client)
    response = submit(
        client,
        task["task_id"],
        error="Ollama 请求失败：ReadTimeout: The read operation timed out",
        latency_ms=850_000,
    )
    assert response.status_code == 200
    assert response.json()["state"] == "failed"
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "failed"
    assert detail["done_reason"] == "timeout"
    assert detail["attempts"] == 1


def test_late_timeout_result_attaches_partial_output_after_host_expiry(client, service):
    """主机先判超时 failed，Agent 迟到的部分输出仍然补收，不重复计时/不重排。"""
    register(client)
    task = claim(client)
    service.db.execute(
        "UPDATE tasks SET claimed_at = ? WHERE id = ?", (iso_before(10_000), task["task_id"])
    )
    assert service.maintenance_once()["timeout"] == 1

    response = submit(
        client,
        task["task_id"],
        raw="超时前已经生成的内容",
        thinking="超时前的思维链",
        error="生成超时：880s 内未结束",
        done_reason="timeout",
        timed_out=True,
    )
    assert response.status_code == 200
    assert response.json()["late"] is True
    assert response.json()["state"] == "failed"

    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "failed"
    assert detail["attempts"] == 1
    assert detail["raw"] == "超时前已经生成的内容"
    assert detail["thinking"] == "超时前的思维链"
    assert "不自动重排" in detail["error"]  # 保留主机侧错误说明


def test_offline_agent_requeue(client, service):
    register(client)
    task = claim(client)
    service.db.execute("UPDATE agents SET last_seen = ? WHERE name = 'laptop-1'", (iso_before(120),))
    result = service.maintenance_once()
    assert result["offline"] == 1

    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "pending"
    stats = client.get("/api/stats").json()
    assert stats["agents"][0]["status"] == "offline"
    assert stats["models"][0]["status"] == "offline"


def test_degraded_on_failure_note_and_recovery(client):
    """降级只看真实请求失败（note），不看模型是否在 ollama 清单里。"""
    register(client)
    heartbeat = client.post(
        "/api/agent/heartbeat",
        json={"name": "laptop-1", "status": "error", "note": "Ollama 请求失败：timeout"},
    )
    assert heartbeat.status_code == 200
    stats = client.get("/api/stats").json()
    assert stats["agents"][0]["status"] == "degraded"
    assert "timeout" in stats["agents"][0]["note"]
    assert stats["models"][0]["status"] == "degraded"

    recovered = client.post(
        "/api/agent/heartbeat",
        json={"name": "laptop-1", "status": "ok", "note": ""},
    )
    assert recovered.status_code == 200
    assert client.get("/api/stats").json()["agents"][0]["status"] == "online"


def test_rescore_control(client):
    register(client)
    task = claim(client)
    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    wrong = ["Z"] * len(detail["gold"])
    submit(client, task["task_id"], json.dumps(wrong))
    before = client.get("/api/stats").json()["totals"]
    assert before["correct"] == 0

    response = client.post("/api/control", json={"action": "rescore"}).json()
    assert response["affected"] == 1
    after = client.get("/api/stats").json()["totals"]
    assert after["correct"] == before["correct"] == 0
    assert after["done"] == before["done"]


def test_tasks_filters_and_pagination(client):
    register_all(client)
    listing = client.get("/api/tasks", params={"page": 1}).json()
    assert listing["total"] == 12 and listing["pages"] == 1 and listing["page_size"] == 50

    unfinished = client.get("/api/tasks", params={"status": "unfinished"}).json()
    assert unfinished["total"] == 12

    missing = client.get("/api/tasks", params={"model": "no-such-model"}).json()
    assert missing["total"] == 0 and missing["pages"] == 1


def test_static_frontend_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "K12" in response.text
    assert client.get("/app.js").status_code == 200


# ---------------------------------------------------------------------------
# 题目异常上报 + 隔离
# ---------------------------------------------------------------------------
READING_ITEM = "11111111-1111-1111-1111-111111111111"
GRAMMAR_ITEM = "44444444-4444-4444-4444-444444444444"


def _rewrite_item(service, item_id, record):
    # ord=-1 必须写在 items 上：任务是在注册时按 items 物化的
    service.db.execute(
        "UPDATE items SET payload = ?, ord = -1 WHERE item_id = ?",
        (json.dumps(record, ensure_ascii=False), item_id),
    )
    service.db.execute("UPDATE tasks SET ord = -1 WHERE item_id = ?", (item_id,))


def _record(service, item_id):
    row = service.db.query_one("SELECT payload FROM items WHERE item_id = ?", (item_id,))
    return json.loads(row["payload"])


def _submit_problem(client, task_id, reason="options are broken", name="laptop-1"):
    return client.post(
        "/api/agent/result",
        json={
            "task_id": task_id,
            "name": name,
            "latency_ms": 1200,
            "raw": json.dumps({"error": reason}, ensure_ascii=False),
        },
    )


def test_problem_report_quarantines_bad_item(client, service):
    record = _record(service, READING_ITEM)
    record["question"][0]["option_d"] = "x" * 1000  # 结构校验会判 option_too_long
    _rewrite_item(service, READING_ITEM, record)

    register_all(client)
    task = claim(client)
    assert task["item_id"] == READING_ITEM

    response = _submit_problem(client, task["task_id"], "option_d contains another passage")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "quarantined"
    assert body["confirmed"] is True
    assert body["validation"]

    assert service.db.scalar("SELECT quarantined FROM items WHERE item_id = ?", (READING_ITEM,)) == 1
    issue = service.db.query_one("SELECT * FROM item_issues ORDER BY id DESC LIMIT 1")
    assert issue["status"] == "confirmed"
    assert "option_d" in issue["reason"] or "option" in issue["reason"]

    states = [row["state"] for row in service.db.query("SELECT state FROM tasks WHERE item_id = ?", (READING_ITEM,))]
    assert len(states) == 3 and all(state == "reported" for state in states)

    # 其他模型不会再领到这条题
    other = claim(client, "laptop-2", DEEPSEEK)
    assert other is not None and other["item_id"] != READING_ITEM

    stats = client.get("/api/stats").json()
    assert stats["quarantine"]["items"] == 1
    assert stats["quarantine"]["reported_tasks"] == 3
    assert stats["quarantine"]["failed_tasks"] == 0
    assert len(stats["issues"]) == 1
    assert stats["dataset"]["quarantined_items"] == 1

    # retry_failed 不重排已隔离题目
    assert client.post("/api/control", json={"action": "retry_failed"}).json()["affected"] == 0

    issues = client.get("/api/issues").json()
    assert issues["total"] == 1
    assert issues["items"][0]["status"] == "confirmed"
    assert issues["items"][0]["validation"]
    csv_response = client.get("/api/issues.csv")
    assert csv_response.status_code == 200
    assert csv_response.content.startswith(b"\xef\xbb\xbf")

    # 数据修复后可解除隔离并回队
    cleared = client.post("/api/control", json={"action": "clear_quarantine"}).json()
    assert cleared["affected"] == 3
    assert service.db.scalar("SELECT quarantined FROM items WHERE item_id = ?", (READING_ITEM,)) == 0
    pending = [row["state"] for row in service.db.query("SELECT state FROM tasks WHERE item_id = ?", (READING_ITEM,))]
    assert pending == ["pending", "pending", "pending"]


def test_problem_report_unconfirmed_still_quarantines(client, service):
    """后端未确认结构问题也停派：报告可信度只影响 confirmed/unconfirmed，不影响隔离。"""
    service.db.execute("UPDATE items SET ord = -1 WHERE item_id = ?", (GRAMMAR_ITEM,))
    register_all(client)
    task = claim(client)
    assert task["item_id"] == GRAMMAR_ITEM
    # 另一个模型已经领走、还没提交的同题任务，隔离后提交的结果也不能记分
    in_flight = claim(client, "laptop-2", DEEPSEEK)
    assert in_flight["item_id"] == GRAMMAR_ITEM

    body = _submit_problem(client, task["task_id"], "the blank numbering seems wrong").json()
    assert body["status"] == "quarantined"
    assert body["confirmed"] is False
    assert body["validation"] == []
    assert body["stopped_tasks"] == 2  # 另外两个模型尚未完成的任务
    assert service.db.scalar("SELECT quarantined FROM items WHERE item_id = ?", (GRAMMAR_ITEM,)) == 1

    issue = service.db.query_one("SELECT * FROM item_issues ORDER BY id DESC LIMIT 1")
    assert issue["status"] == "unconfirmed"

    detail = client.get("/api/tasks/" + quote(task["task_id"], safe="")).json()
    assert detail["state"] == "reported"
    assert "未确认" in detail["error"]
    assert detail["quarantined"] is True

    # 同题其他模型的任务也被停派（reported），不会再领到
    states = [row["state"] for row in service.db.query("SELECT state FROM tasks WHERE item_id = ?", (GRAMMAR_ITEM,))]
    assert len(states) == 3 and all(state == "reported" for state in states)

    late = submit(client, in_flight["task_id"], raw=json.dumps(["A", "B", "C"]), name="laptop-2")
    assert late.status_code == 200
    assert late.json()["status"] == "quarantined"
    assert service.db.scalar("SELECT state FROM tasks WHERE id = ?", (in_flight["task_id"],)) == "reported"

    other = claim(client, "laptop-2", DEEPSEEK)
    assert other is not None and other["item_id"] != GRAMMAR_ITEM

    # 已隔离任务不参与 retry_failed
    assert client.post("/api/control", json={"action": "retry_failed"}).json()["affected"] == 0

    # 报告可查；旧状态名 rejected 兼容为 unconfirmed
    assert client.get("/api/issues", params={"status": "unconfirmed"}).json()["total"] == 1
    assert client.get("/api/issues", params={"status": "rejected"}).json()["total"] == 1

    # 人工复核/数据修复后解除隔离并回队
    cleared = client.post("/api/control", json={"action": "clear_quarantine"}).json()
    assert cleared["affected"] == 3
    assert service.db.scalar("SELECT quarantined FROM items WHERE item_id = ?", (GRAMMAR_ITEM,)) == 0
    pending = [row["state"] for row in service.db.query("SELECT state FROM tasks WHERE item_id = ?", (GRAMMAR_ITEM,))]
    assert pending == ["pending", "pending", "pending"]

    stats = client.get("/api/stats").json()
    assert stats["quarantine"]["items"] == 0


def test_report_wins_over_same_task_done_result(client, service):
    """同一任务被两个 Agent 先后领到：一个已提交答案，另一个随后报告题目问题 → 报告优先。"""
    assert register(client, name="node-a", model=LLAMA).status_code == 200
    assert register(client, name="node-b", model=LLAMA).status_code == 200
    task_a = claim(client, "node-a", LLAMA)
    assert task_a is not None
    task_id = task_a["task_id"]
    _requeue_front(service, task_id)
    task_b = claim(client, "node-b", LLAMA)
    assert task_b["task_id"] == task_id

    gold = client.get("/api/tasks/" + quote(task_id, safe="")).json()["gold"]
    raw = json.dumps({str(index): answer for index, answer in enumerate(gold, start=1)}, ensure_ascii=False)
    done = submit(client, task_id, raw=raw, name="node-b")
    assert done.status_code == 200 and done.json()["status"] == "ok"

    report = _submit_problem(client, task_id, "option 3D is incomplete", name="node-a")
    assert report.status_code == 200
    body = report.json()
    assert body["status"] == "quarantined"
    assert body["confirmed"] is False
    assert body["duplicate"] is False

    detail = client.get("/api/tasks/" + quote(task_id, safe="")).json()
    assert detail["state"] == "reported"
    assert detail["correct"] == 0 and detail["wrong"] == 0
    assert "题目已隔离" in detail["error"]
    assert service.db.scalar("SELECT quarantined FROM items WHERE item_id = ?", (task_a["item_id"],)) == 1
    issue = service.db.query_one("SELECT * FROM item_issues ORDER BY id DESC LIMIT 1")
    assert issue["status"] == "unconfirmed"

    totals = client.get("/api/stats").json()["totals"]
    assert totals["done"] == 0
    assert totals["reported_items"] == task_a["item_count"]
    assert totals["completion"] == 0
    assert abs(totals["progress"] - totals["processed_items"] / totals["item_runs"]) < 1e-9


def test_progress_and_completion_split_states(client, service):
    """进度 = 完成 + 执行失败 + 报告失败；完成率只算已完成。"""
    register(client)  # 4 篇 / 4 任务 / 12 小题

    done_task = claim(client)
    gold = client.get("/api/tasks/" + quote(done_task["task_id"], safe="")).json()["gold"]
    raw = json.dumps({str(index): answer for index, answer in enumerate(gold, start=1)}, ensure_ascii=False)
    assert submit(client, done_task["task_id"], raw=raw).json()["status"] == "ok"

    failed_task = claim(client)
    for attempt in range(3):
        submit(client, failed_task["task_id"], error="Ollama 连接失败")
        if attempt < 2:
            _requeue_front(service, failed_task["task_id"])
            assert claim(client)["task_id"] == failed_task["task_id"]

    reported_task = claim(client)
    assert _submit_problem(client, reported_task["task_id"], "passage has missing words").json()["status"] == "quarantined"

    totals = client.get("/api/stats").json()["totals"]
    done_items = done_task["item_count"]
    failed_items = failed_task["item_count"]
    reported_items = reported_task["item_count"]
    assert totals["done"] == done_items
    assert totals["failed_items"] == failed_items
    assert totals["reported_items"] == reported_items
    assert totals["processed_items"] == done_items + failed_items + reported_items
    assert totals["unfinished"] == totals["item_runs"] - totals["processed_items"]
    assert totals["correct"] + totals["wrong"] == totals["done"]
    assert abs(totals["completion"] - done_items / totals["item_runs"]) < 1e-9
    assert abs(totals["progress"] - totals["processed_items"] / totals["item_runs"]) < 1e-9

    model = client.get("/api/stats").json()["models"][0]
    assert model["failed"] == failed_items
    assert model["reported"] == reported_items
    assert model["processed"] == totals["processed_items"]
    assert abs(model["progress"] - totals["progress"]) < 1e-9
    assert abs(model["completion"] - totals["completion"]) < 1e-9


def test_register_skips_already_quarantined_items(client, service):
    """新模型注册时，已隔离题目不应生成永远领不到的 pending 任务。"""
    service.db.execute("UPDATE items SET quarantined = 1, quarantine_reason = 'test'")
    response = register(client, name="laptop-x", model=QWEN)
    assert response.status_code == 200

    rows = service.db.query("SELECT state FROM tasks WHERE model = ?", (QWEN,))
    assert rows and all(row["state"] == "reported" for row in rows)
    # 没有可领任务，/next 正常返回 204，而不是把 pending 任务反复塞给 Agent
    next_response = client.post("/api/agent/next", json={"name": "laptop-x", "model": QWEN})
    assert next_response.status_code == 204

    model = next(entry for entry in client.get("/api/stats").json()["models"] if entry["model"] == QWEN)
    assert model["pending"] == 0
    assert model["progress"] == 1
    assert model["completion"] == 0


def test_pending_tasks_on_quarantined_items_are_repaired(tmp_path):
    path = tmp_path / "quarantined_pending.sqlite3"
    db = Database(path)
    db.execute(
        "INSERT INTO items(item_id, type, ord, item_count, payload, quarantined) "
        "VALUES('i1','reading',1,1,'{}',1)"
    )
    db.execute(
        "INSERT INTO tasks(id, model, item_id, ord, state) VALUES('m1|i1','m1','i1',1,'pending')"
    )
    db.close()

    reopened = Database(path)
    try:
        assert reopened.scalar("SELECT state FROM tasks WHERE id = 'm1|i1'") == "reported"
        assert "历史遗留 pending" in reopened.scalar("SELECT error FROM tasks WHERE id = 'm1|i1'")
    finally:
        reopened.close()


def test_legacy_rejected_report_is_migrated_and_quarantined(tmp_path):
    """老库 rejected 报告一次性迁移为 unconfirmed 并停派；解除后不会再次被隔离。"""
    path = tmp_path / "legacy_issue.sqlite3"
    db = Database(path)
    db.execute("INSERT INTO items(item_id, type, ord, item_count, payload) VALUES('i1','reading',1,1,'{}')")
    db.execute("INSERT INTO items(item_id, type, ord, item_count, payload) VALUES('i2','reading',2,1,'{}')")
    db.execute("INSERT INTO items(item_id, type, ord, item_count, payload) VALUES('i3','reading',3,1,'{}')")
    for model in ("m1", "m2"):
        db.execute(
            "INSERT INTO tasks(id, model, item_id, ord, state) VALUES(?,?,?,?,?)",
            (f"{model}|i1", model, "i1", 1, "pending"),
        )
    # 同一个老库里还有一条纯执行失败，迁移后必须仍然是 failed
    db.execute(
        "INSERT INTO tasks(id, model, item_id, ord, state, error) VALUES('m1|i2','m1','i2',2,'failed','Ollama 请求失败：connection refused')"
    )
    # 旧版超时到 max_attempts 才写 failed，done_reason 为空：迁移时应补成 timeout
    db.execute(
        "INSERT INTO tasks(id, model, item_id, ord, state, attempts, error) "
        "VALUES('m1|i3','m1','i3',3,'failed',3,'超时 900s，已达最大尝试次数 3')"
    )
    db.execute(
        """
        INSERT INTO item_issues(item_id, model, reported_at, status, reason, validation, raw)
        VALUES('i1','m1','2026-11-18T00:00:00Z','rejected','missing words','[]','{}')
        """
    )
    db.close()

    reopened = Database(path)
    try:
        assert reopened.scalar("SELECT quarantined FROM items WHERE item_id = 'i1'") == 1
        assert reopened.scalar("SELECT status FROM item_issues") == "unconfirmed"
        states = {
            row["id"]: row["state"]
            for row in reopened.query("SELECT id, state FROM tasks WHERE item_id = 'i1'")
        }
        assert states == {"m1|i1": "reported", "m2|i1": "reported"}
        assert reopened.scalar("SELECT state FROM tasks WHERE id = 'm1|i2'") == "failed"
        assert reopened.scalar("SELECT done_reason FROM tasks WHERE id = 'm1|i2'") is None
        assert reopened.scalar("SELECT done_reason FROM tasks WHERE id = 'm1|i3'") == "timeout"
        # 模拟人工确认题目正常后解除隔离
        reopened.execute("UPDATE items SET quarantined = 0 WHERE item_id = 'i1'")
        reopened.execute("UPDATE tasks SET state = 'pending' WHERE item_id = 'i1'")
    finally:
        reopened.close()

    again = Database(path)
    try:
        assert again.scalar("SELECT quarantined FROM items WHERE item_id = 'i1'") == 0
        assert again.scalar("SELECT status FROM item_issues") == "unconfirmed"
        states = {
            row["id"]: row["state"]
            for row in again.query("SELECT id, state FROM tasks WHERE item_id = 'i1'")
        }
        assert states == {"m1|i1": "pending", "m2|i1": "pending"}
        assert again.scalar("SELECT state FROM tasks WHERE id = 'm1|i2'") == "failed"
    finally:
        again.close()
