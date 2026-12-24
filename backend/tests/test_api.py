import json
import os
import stat
import uuid

os.environ["RAG_DATA_DIR"] = f"/tmp/zhixu-rag-local-pytest-{uuid.uuid4().hex[:10]}"
os.environ["RAG_SYNC_JOBS"] = "true"
for _key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
    os.environ.pop(_key, None)

from fastapi.testclient import TestClient

from app import main
from app.main import app


def _sample_document(client):
    bootstrap = client.get("/api/v1/bootstrap").json()
    return next(doc for doc in bootstrap["documents"] if "RAG" in doc["title"]), bootstrap


def test_local_bootstrap_static_and_no_subscription():
    with TestClient(app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "text/html" in index.headers["content-type"]
        assert client.get("/styles.css").status_code == 200
        assert client.get("/app.js").status_code == 200

        bootstrap = client.get("/api/v1/bootstrap").json()  # 无需登录
        assert bootstrap["user"]["id"] == "local"
        assert bootstrap["kb"]["stats"]["documents"] == 3
        assert "plans" not in bootstrap
        assert "subscription" not in bootstrap
        assert bootstrap["platform"]["available"] is False
        assert bootstrap["modelConfig"] == {
            "baseUrl": "https://api.deepseek.com",
            "model": "deepseek-chat",
            "apiKeyConfigured": False,
            "apiKeyMasked": "",
            "source": "default",
        }
        # 注册/登录/订阅接口已移除
        assert client.post("/api/v1/auth/register", json={}).status_code == 404
        assert client.post("/api/v1/auth/login", json={}).status_code == 404
        assert client.get("/api/v1/plans").status_code == 404
        assert client.post("/api/v1/subscription/checkout", json={"planId": "pro"}).status_code == 404

        # 无 CSRF 头也能写（本地单用户）
        conversation = client.post("/api/v1/conversations", json={"title": "新的对话"}).json()["conversation"]
        retrieval = client.post(
            f"/api/v1/conversations/{conversation['id']}/messages",
            json={"query": "RAG 为什么需要混合检索？", "mode": "retrieval",
                  "documentIds": bootstrap["kb"]["selectedDocumentIds"]},
        )
        assert retrieval.status_code == 200
        assert retrieval.json()["message"]["sources"]
        assert retrieval.json()["message"]["suggestions"] == []

        # 未配置 Key 时问答明确提示去设置，仅检索不受影响
        agent = client.post(
            f"/api/v1/conversations/{conversation['id']}/messages",
            json={"query": "你好", "mode": "agent", "documentIds": []},
        )
        assert agent.status_code == 503
        assert "设置" in agent.json()["message"]


def test_model_config_file_env_and_test_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    with TestClient(app) as client:
        saved = client.put("/api/v1/model-config", json={
            "baseUrl": "https://api.deepseek.com", "model": "deepseek-chat", "apiKey": "sk-secret-1234",
        })
        assert saved.status_code == 200, saved.text
        body = saved.json()
        assert body["apiKeyConfigured"] is True
        assert body["apiKeyMasked"].endswith("1234")
        assert "sk-secret" not in saved.text
        assert body["source"] == "file"
        config_file = tmp_path / "model-config.json"
        assert stat.S_IMODE(config_file.stat().st_mode) == 0o600
        assert json.loads(config_file.read_text())["apiKey"] == "sk-secret-1234"

        # apiKey 为空表示保留
        kept = client.put("/api/v1/model-config", json={
            "baseUrl": "http://127.0.0.1:11434/v1", "model": "qwen2.5", "apiKey": "",
        })
        assert kept.status_code == 200, kept.text  # 本地模型地址允许
        assert kept.json()["apiKeyConfigured"] is True

        # 内网地址被拦截
        blocked = client.put("/api/v1/model-config", json={
            "baseUrl": "https://192.168.1.10/v1", "model": "x", "apiKey": "",
        })
        assert blocked.status_code == 422

        # 测试接口：未保存配置也可测，错误不泄露 Key
        async def fake_call(config, *, timeout_seconds=15):
            assert config["apiKey"] == "sk-unsaved-9999"
            return 401

        monkeypatch.setattr(main, "_call_chat_completion", fake_call)
        tested = client.post("/api/v1/model-config/test", json={
            "baseUrl": "https://api.deepseek.com", "model": "deepseek-chat", "apiKey": "sk-unsaved-9999",
        })
        assert tested.status_code == 200
        assert tested.json()["ok"] is False
        assert "API Key" in tested.json()["message"]
        assert "sk-unsaved" not in tested.text

        async def fake_ok(config, *, timeout_seconds=15):
            return 200

        monkeypatch.setattr(main, "_call_chat_completion", fake_ok)
        assert client.post("/api/v1/model-config/test", json={}).json()["ok"] is True

        # 清除 Key
        cleared = client.put("/api/v1/model-config", json={
            "baseUrl": "https://api.deepseek.com", "model": "deepseek-chat", "clearApiKey": True,
        })
        assert cleared.json()["apiKeyConfigured"] is False

        # 环境变量优先，PUT 返回 409
        monkeypatch.setenv("LLM_API_KEY", "sk-env-5678")
        monkeypatch.setenv("LLM_MODEL", "env-model")
        env_body = client.get("/api/v1/model-config").json()
        assert env_body["source"] == "env"
        assert env_body["model"] == "env-model"
        assert env_body["apiKeyMasked"].endswith("5678")
        conflict = client.put("/api/v1/model-config", json={
            "baseUrl": "https://api.deepseek.com", "model": "deepseek-chat", "apiKey": "sk-x",
        })
        assert conflict.status_code == 409
        assert "环境变量" in conflict.json()["message"]


def test_no_document_or_question_quota(monkeypatch):
    with TestClient(app) as client:
        bootstrap = client.get("/api/v1/bootstrap").json()
        kb_id = bootstrap["kb"]["id"]
        for index in range(9):  # 超过旧免费版 10 份上限也不拦截
            created = client.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents/text",
                json={"title": f"资料{index}.md", "content": f"# 资料{index}\n\n混合检索把向量检索和关键词检索结合起来。编号 {index}。"},
            )
            assert created.status_code == 200, created.text
        assert client.get("/api/v1/bootstrap").json()["kb"]["stats"]["documents"] >= 12


def _tree_nodes(tree):
    yield tree
    for child in tree.get("children", []):
        yield from _tree_nodes(child)


def test_mind_map_fallback_node_state_and_no_quota():
    with TestClient(app) as client:
        document, _ = _sample_document(client)
        created = client.post(f"/api/v1/documents/{document['id']}/mind-map", json={"force": False})
        assert created.status_code == 200, created.text
        mind_map = created.json()["mindMap"]
        assert mind_map["tree"]["type"] == "root"
        assert mind_map["tree"]["children"]
        nodes = list(_tree_nodes(mind_map["tree"]))
        assert len(nodes) <= 72
        assert all(node["sourceChunkIds"] for node in nodes[1:])
        assert all(node["sourceExcerpt"] for node in nodes[1:])

        again = client.post(f"/api/v1/documents/{document['id']}/mind-map", json={"force": False})
        assert again.json()["mindMap"]["id"] == mind_map["id"]

        node_id = mind_map["tree"]["children"][0]["id"]
        patched = client.patch(f"/api/v1/mind-maps/{mind_map['id']}/node-state",
                               json={"nodeId": node_id, "state": "unknown"})
        assert patched.json()["nodeStates"][node_id] == "unknown"
        cleared = client.patch(f"/api/v1/mind-maps/{mind_map['id']}/node-state",
                               json={"nodeId": node_id, "state": "none"})
        assert node_id not in cleared.json()["nodeStates"]

        # 重新生成不限次数
        for _ in range(4):
            forced = client.post(f"/api/v1/documents/{document['id']}/mind-map", json={"force": True})
            assert forced.status_code == 200

        with main.db_conn() as conn:
            conn.execute("UPDATE documents SET status='queued' WHERE id=?", (document["id"],))
        not_ready = client.post(f"/api/v1/documents/{document['id']}/mind-map", json={"force": True})
        assert not_ready.status_code == 409
        with main.db_conn() as conn:
            conn.execute("UPDATE documents SET status='ready' WHERE id=?", (document["id"],))

        assert client.delete(f"/api/v1/mind-maps/{mind_map['id']}").status_code == 200
        assert client.get(f"/api/v1/mind-maps/{mind_map['id']}").status_code == 404


def test_mind_map_model_json_sanitizes_sources(monkeypatch):
    with TestClient(app) as client:
        document, _ = _sample_document(client)
        with main.db_conn() as conn:
            chunk_id = conn.execute(
                "SELECT id FROM chunks WHERE document_id=? ORDER BY ordinal LIMIT 1", (document["id"],),
            ).fetchone()["id"]
        monkeypatch.setattr(
            main, "resolve_platform_model",
            lambda: {"baseUrl": "https://api.deepseek.com", "modelName": "deepseek-chat", "apiKey": "test-only"},
        )

        async def fake_chat_json(config, messages, *, max_tokens=300, timeout_seconds=8):
            assert chunk_id in messages[0]["content"]
            return {"tree": {
                "id": "root", "title": "模型标题", "type": "root", "summary": "总览",
                "sourceChunkIds": ["不存在的id"],
                "children": [{
                    "id": "c1", "title": "核心概念", "type": "concept", "summary": "一句话说明。",
                    "sourceChunkIds": [chunk_id, "伪造id"], "sourceExcerpt": "模型编造的摘录",
                    "children": [{"id": "c1-1", "title": "易错点", "type": "pitfall",
                                  "summary": "注意条件。", "sourceChunkIds": [], "children": []}],
                }],
            }}

        monkeypatch.setattr(main, "platform_chat_json", fake_chat_json)
        created = client.post(f"/api/v1/documents/{document['id']}/mind-map", json={"force": True})
        assert created.status_code == 200, created.text
        tree = created.json()["mindMap"]["tree"]
        child = tree["children"][0]
        assert child["sourceChunkIds"] == [chunk_id]
        assert "模型编造" not in child["sourceExcerpt"]
        assert child["sourceExcerpt"]


def _sse_events(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        event = next((line[7:] for line in lines if line.startswith("event: ")), "")
        data = next((line[6:] for line in lines if line.startswith("data: ")), "{}")
        if event:
            events.append((event, json.loads(data)))
    return events


def _mock_agent(monkeypatch, suggestions):
    monkeypatch.setattr(
        main, "resolve_platform_model",
        lambda: {"baseUrl": "https://api.deepseek.com", "modelName": "deepseek-chat", "apiKey": "test-only"},
    )

    async def fake_chat_json(config, messages, *, max_tokens=300, timeout_seconds=8):
        prompt = messages[0]["content"]
        if "整理成适合" in prompt:
            return {"standaloneQuery": "为什么需要混合检索", "subQueries": ["混合检索的作用"], "intent": "knowledge"}
        if "继续追问" in prompt:
            return {"questions": suggestions}
        return {"ids": []}

    async def fake_stream(config, messages):
        yield "混合检索结合语义与关键词，因此更稳定。[1]"

    monkeypatch.setattr(main, "platform_chat_json", fake_chat_json)
    monkeypatch.setattr(main, "platform_stream_answer", fake_stream)


def test_agent_suggestions_event_done_and_history(monkeypatch):
    expected = ["混合检索为什么能减少漏检？", "向量检索和关键词检索有何区别？", "能用资料中的例子说明混合检索吗？"]
    _mock_agent(monkeypatch, expected)
    with TestClient(app) as client:
        selected = client.get("/api/v1/bootstrap").json()["kb"]["selectedDocumentIds"]
        conversation = client.post("/api/v1/conversations", json={"title": "新的对话"}).json()["conversation"]
        response = client.post(
            f"/api/v1/conversations/{conversation['id']}/messages",
            json={"query": "为什么需要混合检索？", "mode": "agent", "documentIds": selected},
        )
        assert response.status_code == 200, response.text
        events = _sse_events(response.text)
        names = [name for name, _ in events]
        assert names.index("suggestions") == names.index("done") - 1
        assert dict(events)["suggestions"] == {"type": "suggestions", "questions": expected}
        assert dict(events)["done"]["suggestions"] == expected
        history = client.get(f"/api/v1/conversations/{conversation['id']}").json()["conversation"]["messages"]
        assistant = [item for item in history if item["role"] == "assistant"][-1]
        assert assistant["suggestions"] == expected


def test_agent_suggestions_fallback_when_model_json_invalid(monkeypatch):
    _mock_agent(monkeypatch, ["为什么需要混合检索？", "重复问题？", "重复问题？"])
    with TestClient(app) as client:
        selected = client.get("/api/v1/bootstrap").json()["kb"]["selectedDocumentIds"]
        conversation = client.post("/api/v1/conversations", json={"title": "新的对话"}).json()["conversation"]
        response = client.post(
            f"/api/v1/conversations/{conversation['id']}/messages",
            json={"query": "为什么需要混合检索？", "mode": "agent", "documentIds": selected},
        )
        assert response.status_code == 200, response.text
        questions = dict(_sse_events(response.text))["suggestions"]["questions"]
        assert len(questions) == 3
        assert len(set(questions)) == 3
        assert all(len(question) <= 42 for question in questions)
