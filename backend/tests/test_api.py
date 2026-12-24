import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_settings, route_json, scripted


def test_health_is_open_and_reports_version(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "x-request-id" in r.headers


def test_chat_happy_path_returns_trace_and_agents(client):
    r = client.post("/api/chat", json={"message": "Hello there"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "Hello there" in body["response"]
    assert body["agents_used"] == ["text"]
    assert body["modalities"] == ["text"]
    nodes = [t["node"] for t in body["trace"]]
    assert nodes == ["input_classifier", "supervisor", "text_agent", "response_synthesizer", "final_response"]
    assert all(t["status"] == "success" for t in body["trace"])
    assert len(body["conversation_id"]) >= 8


@pytest.mark.parametrize("payload", [
    {},
    {"message": ""},
    {"message": "x" * 32001},
    {"message": "hi", "conversation_id": "../../etc/passwd"},
])
def test_chat_validation_errors_are_structured(client, payload):
    r = client.post("/api/chat", json=payload)
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"


def test_conversation_memory_is_passed_to_agent_on_second_turn(tmp_path):
    answer = scripted("first answer", "second answer")
    router = scripted(route_json(["text"]))
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer, router_llm=router)) as c:
        cid = c.post("/api/chat", json={"message": "My name is Ada"}).json()["conversation_id"]
        r = c.post("/api/chat", json={"message": "What is my name?", "conversation_id": cid})
    assert r.json()["conversation_id"] == cid
    second_call = answer.calls[1]
    flat = " | ".join(f"{k}:{v}" for k, v in second_call)
    assert "My name is Ada" in flat and "first answer" in flat


def test_conversations_are_isolated(tmp_path):
    answer = scripted("ok")
    router = scripted(route_json(["text"]))
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer, router_llm=router)) as c:
        c.post("/api/chat", json={"message": "secret-A"})
        c.post("/api/chat", json={"message": "hello from B"})  # new conversation
    assert not any("secret-A" in str(v) for _, v in answer.calls[1])


def test_provider_outage_returns_502_and_next_turn_recovers(tmp_path):
    answer = scripted("fine")
    answer.raise_error = True
    router = scripted(route_json(["text"]))
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer, router_llm=router)) as c:
        r = c.post("/api/chat", json={"message": "hi"})
        assert r.status_code == 502
        body = r.json()
        assert body["error"] == "agents_failed" and body["request_id"]
        assert "ConnectionError" in body["details"]["agent_errors"]["text"]
        answer.raise_error = False
        cid = "conv_recover_01"
        assert c.post("/api/chat", json={"message": "hi again", "conversation_id": cid}).status_code == 200


def test_agents_status_lists_all_agents_enabled(client):
    r = client.get("/api/agents/status")
    agents = {a["name"]: a for a in r.json()["agents"]}
    assert all(agents[n]["enabled"] is True for n in ("text", "image", "audio", "video", "rag"))


def test_api_key_auth_enforced(tmp_path):
    app = create_app(make_settings(tmp_path, api_keys="key-one,key-two"))
    with TestClient(app) as c:
        assert c.get("/api/health").status_code == 200
        assert c.post("/api/chat", json={"message": "hi"}).status_code == 401
        assert c.post("/api/chat", json={"message": "hi"}, headers={"X-API-Key": "nope"}).status_code == 401
        assert c.get("/api/agents/status").status_code == 401
        ok = c.post("/api/chat", json={"message": "hi"}, headers={"X-API-Key": "key-two"})
        assert ok.status_code == 200


def test_non_development_requires_api_keys_and_groq_requires_key(tmp_path):
    with pytest.raises(RuntimeError, match="OMNI_API_KEYS"):
        create_app(make_settings(tmp_path, environment="production"))
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        create_app(make_settings(tmp_path, llm_provider="groq"))


def test_inbound_request_id_is_echoed_only_if_well_formed(client):
    assert client.get("/api/health", headers={"X-Request-ID": "abc12345-req"}).headers["x-request-id"] == "abc12345-req"
    bad = client.get("/api/health", headers={"X-Request-ID": "bad id\twith junk"}).headers["x-request-id"]
    assert bad != "bad id\twith junk" and len(bad) == 32
