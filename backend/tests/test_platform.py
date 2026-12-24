import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import Settings
from app.main import create_app
from app.middleware.rate_limit import SlidingWindow
from app.tools.builtin import safe_eval
from tests.conftest import flat_text, make_settings, route_json, scripted
from tests.test_rag import PDF


def tool_call(name, args, id="call_1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


# ---- calculator safety --------------------------------------------------------------------------
@pytest.mark.parametrize("expr,expected", [("2+3*4", 14), ("(12.5*3)/4", 9.375), ("-2**2", -4), ("7//2", 3)])
def test_safe_eval_arithmetic(expr, expected):
    assert safe_eval(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os').system('id')", "open('/etc/passwd')", "[1,2][0]", "9**9**9",
                                  "(lambda: 1)()", "'a'*10", "x+1", "1" * 300, "True+1"])
def test_safe_eval_rejects_everything_else(expr):
    with pytest.raises(Exception):
        safe_eval(expr)


# ---- tool calling ------------------------------------------------------------------------------------
def test_text_agent_runs_tool_then_answers(tmp_path):
    answer = scripted(tool_call("calculator", {"expression": "12*12"}), "The answer is 144.")
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer, router_llm=scripted(route_json(["text"])))) as c:
        r = c.post("/api/chat", json={"message": "what is 12*12?"}).json()
    assert r["response"] == "The answer is 144."
    assert "144" in flat_text(answer.calls[1])  # tool result was fed back to the model
    text_step = next(t for t in r["trace"] if t["node"] == "text_agent")
    assert text_step["metadata"]["tool_calls"] == [{"tool": "calculator", "args": {"expression": "12*12"}, "status": "ok"}]


def test_bad_tool_args_and_unknown_tools_are_reported_to_model_not_raised(tmp_path):
    answer = scripted(AIMessage(content="", tool_calls=[
        {"name": "calculator", "args": {"expression": "__import__('os')"}, "id": "c1"},
        {"name": "rm_rf", "args": {}, "id": "c2"}, {"name": "get_current_time", "args": {"timezone": "Mars/Base"}, "id": "c3"}]),
        "Sorry, those failed.")
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer, router_llm=scripted(route_json(["text"])))) as c:
        r = c.post("/api/chat", json={"message": "do things"})
    assert r.status_code == 200
    fed_back = flat_text(answer.calls[1])
    assert "Unknown tool 'rm_rf'" in fed_back and "Tool failed" in fed_back


def test_tool_loop_is_bounded(tmp_path):
    answer = scripted(tool_call("get_current_time", {"timezone": "UTC"}))  # model never stops calling tools
    with TestClient(create_app(make_settings(tmp_path, max_tool_rounds=2), answer_llm=answer,
                               router_llm=scripted(route_json(["text"])))) as c:
        r = c.post("/api/chat", json={"message": "loop"})
    assert r.status_code == 200 and len(answer.calls) == 3  # rounds 0..2 then stop
    assert "couldn't finish" in r.json()["response"]


# ---- human approval ----------------------------------------------------------------------------------
def test_sensitive_tool_requires_approval_and_executes_only_after_approve(tmp_path):
    answer = scripted("Refunds in 30 days.")
    app = create_app(make_settings(tmp_path), answer_llm=answer)
    with TestClient(app) as c:
        doc = c.post("/api/documents/upload", files={"file": ("p.pdf", PDF)}).json()
        answer.replies[:] = [tool_call("delete_document", {"document_id": doc["id"]}),
                             "I've asked for your approval to delete it."]
        r = c.post("/api/chat", json={"message": "delete my policy document"}).json()
        assert len(r["pending_approvals"]) == 1
        ap = r["pending_approvals"][0]
        assert len(c.get("/api/documents").json()) == 1, "tool must NOT run before approval"
        assert [a["id"] for a in c.get("/api/approvals").json()] == [ap["id"]]

        done = c.post(f"/api/approvals/{ap['id']}/decision", json={"approve": True})
        assert done.status_code == 200 and done.json()["status"] == "approved" and "deleted" in done.json()["result"].lower()
        assert c.get("/api/documents").json() == []
        # decision is single-use: replay can't re-execute
        again = c.post(f"/api/approvals/{ap['id']}/decision", json={"approve": True})
        assert again.status_code == 409
        conv = c.get(f"/api/conversations/{r['conversation_id']}").json()
        assert "Approved" in conv["messages"][-1]["content"]


def test_denied_approval_never_runs_tool(tmp_path):
    answer = scripted("x")
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer)) as c:
        doc = c.post("/api/documents/upload", files={"file": ("p.pdf", PDF)}).json()
        answer.replies[:] = [tool_call("delete_document", {"document_id": doc["id"]}), "pending"]
        ap = c.post("/api/chat", json={"message": "delete it"}).json()["pending_approvals"][0]
        r = c.post(f"/api/approvals/{ap['id']}/decision", json={"approve": False}).json()
        assert r["status"] == "denied" and len(c.get("/api/documents").json()) == 1


def test_approvals_belong_to_their_owner(tmp_path):
    answer = scripted("x")
    with TestClient(create_app(make_settings(tmp_path, api_keys="key-a,key-b"), answer_llm=answer)) as c:
        a, b = {"X-API-Key": "key-a"}, {"X-API-Key": "key-b"}
        answer.replies[:] = [tool_call("delete_document", {"document_id": "0123456789abcdef"}), "pending"]
        ap = c.post("/api/chat", json={"message": "delete"}, headers=a).json()["pending_approvals"][0]
        assert c.get("/api/approvals", headers=b).json() == []
        assert c.post(f"/api/approvals/{ap['id']}/decision", json={"approve": True}, headers=b).status_code == 404
        assert c.post(f"/api/approvals/{ap['id']}/decision", json={"approve": False}, headers=a).status_code == 200


# ---- MCP (real stdio server) ------------------------------------------------------------------------------
MCP_CFG = json.dumps({"demo": {"command": sys.executable, "args": [str(Path(__file__).parent / "fixtures" / "mcp_server.py")]}})


def test_mcp_tools_load_and_require_approval_by_default(tmp_path):
    answer = scripted(tool_call("shout", {"text": "hello"}), "pending approval")
    with TestClient(create_app(make_settings(tmp_path, mcp_servers=MCP_CFG), answer_llm=answer)) as c:
        assert "shout" in c.get("/api/settings").json()["tools"]
        r = c.post("/api/chat", json={"message": "shout hello"}).json()
        ap = r["pending_approvals"][0]
        assert ap["tool"] == "shout"
        done = c.post(f"/api/approvals/{ap['id']}/decision", json={"approve": True}).json()
        assert done["status"] == "approved" and "HELLO" in done["result"]


def test_mcp_auto_approved_tool_runs_directly(tmp_path):
    answer = scripted(tool_call("shout", {"text": "hey"}), "It says HEY.")
    with TestClient(create_app(make_settings(tmp_path, mcp_servers=MCP_CFG, mcp_auto_approve="shout"), answer_llm=answer)) as c:
        r = c.post("/api/chat", json={"message": "shout hey"}).json()
    assert r["pending_approvals"] == [] and "HEY" in flat_text(answer.calls[1])


def test_broken_mcp_server_does_not_prevent_startup(tmp_path):
    bad = json.dumps({"x": {"command": "/nonexistent/binary", "args": []}})
    with TestClient(create_app(make_settings(tmp_path, mcp_servers=bad))) as c:
        assert c.get("/api/health").status_code == 200 and "calculator" in c.get("/api/settings").json()["tools"]


# ---- streaming -------------------------------------------------------------------------------------------------
def sse(resp):
    return [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]


def test_stream_emits_ordered_steps_tokens_and_final(tmp_path):
    answer = scripted("streamed answer")
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer, router_llm=scripted(route_json(["text"])))) as c:
        r = c.post("/api/chat/stream", json={"message": "hello"})
    ev = sse(r)
    assert r.headers["content-type"].startswith("text/event-stream")
    types = [e["type"] for e in ev]
    assert types[0] == "start" and types[-1] == "final" and "token" in types
    steps = [e["step"]["node"] for e in ev if e["type"] == "step"]
    assert steps == ["input_classifier", "supervisor", "text_agent", "response_synthesizer", "final_response"]
    assert "".join(e["text"] for e in ev if e["type"] == "token") == "streamed answer"
    assert ev[-1]["response"]["response"] == "streamed answer"


def test_stream_errors_before_start_are_proper_http_errors(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        r = c.post("/api/chat/stream", json={"message": "hi", "attachment_ids": ["deadbeef"]})
    assert r.status_code == 404


def test_stream_reports_failure_as_error_event(tmp_path):
    answer = scripted("x", raise_error=True)
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer, router_llm=scripted(route_json(["text"])))) as c:
        ev = sse(c.post("/api/chat/stream", json={"message": "hi"}))
    assert ev[-1]["type"] == "error" and ev[-1]["error"] == "agents_failed"


# ---- persistence, isolation, metrics -------------------------------------------------------------------------------
def test_conversations_survive_restart_and_can_be_managed(tmp_path):
    s = make_settings(tmp_path)
    with TestClient(create_app(s)) as c:
        cid = c.post("/api/chat", json={"message": "Remember: my cat is Miso"}).json()["conversation_id"]
    answer = scripted("Your cat is Miso.")
    with TestClient(create_app(s, answer_llm=answer)) as c2:  # brand-new app instance, same DB
        convs = c2.get("/api/conversations").json()
        assert [x["id"] for x in convs] == [cid] and convs[0]["title"].startswith("Remember")
        c2.post("/api/chat", json={"message": "what is my cat's name?", "conversation_id": cid})
        assert "Miso" in flat_text(answer.calls[0])
        full = c2.get(f"/api/conversations/{cid}").json()
        assert [m["role"] for m in full["messages"]] == ["user", "assistant", "user", "assistant"]
        assert full["messages"][1]["trace"][0]["node"] == "input_classifier"      # execution trace persisted
        assert c2.patch(f"/api/conversations/{cid}", json={"title": "Cats"}).json()["title"] == "Cats"
        assert c2.delete(f"/api/conversations/{cid}").status_code == 204
        assert c2.get(f"/api/conversations/{cid}").status_code == 404 and c2.get("/api/conversations").json() == []


def test_conversations_isolated_between_api_keys(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, api_keys="key-a,key-b"))) as c:
        a, b = {"X-API-Key": "key-a"}, {"X-API-Key": "key-b"}
        cid = c.post("/api/chat", json={"message": "private thought"}, headers=a).json()["conversation_id"]
        assert c.get("/api/conversations", headers=b).json() == []
        assert c.get(f"/api/conversations/{cid}", headers=b).status_code == 404
        assert c.delete(f"/api/conversations/{cid}", headers=b).status_code == 404
        # B cannot hijack A's conversation id by posting into it
        assert c.post("/api/chat", json={"message": "hi", "conversation_id": cid}, headers=b).status_code == 404
        assert len(c.get(f"/api/conversations/{cid}", headers=a).json()["messages"]) == 2


def test_usage_and_agent_metrics_are_recorded(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        r = c.post("/api/chat", json={"message": "hi"}).json()
        assert r["usage"]["total_tokens"] == 30  # mock: supervisor 15 + text agent 15
        c.post("/api/chat", json={"message": "again"})
        assert c.get("/api/usage").json()["total_tokens"] == 60
        m = {x["agent"]: x for x in c.get("/api/metrics/agents").json()}
        assert m["text"]["runs"] == 2 and m["text"]["errors"] == 0 and m["text"]["tokens"] == 30


def test_runtime_model_switching_is_restricted_to_allow_list(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.put("/api/settings", json={"llm_model": "openai/gpt-oss-20b"}).json()["llm_model"] == "openai/gpt-oss-20b"
        bad = c.put("/api/settings", json={"llm_model": "some-expensive-model"})
        assert bad.status_code == 400 and "allowed" in bad.json()["details"]
        assert c.get("/api/settings").json()["llm_model"] == "openai/gpt-oss-20b"


# ---- rate limiting -----------------------------------------------------------------------------------------------------
def test_sliding_window_logic():
    t = [0.0]
    w = SlidingWindow(3, 60, clock=lambda: t[0])
    assert [w.check("k") for _ in range(3)] == [None, None, None]
    assert w.check("k") is not None and w.check("other") is None
    t[0] = 61
    assert w.check("k") is None


def test_rate_limit_returns_429_with_retry_after_and_exempts_health(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, rate_limit_per_minute=3))) as c:
        codes = [c.get("/api/settings").status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        r = c.get("/api/settings")
        assert r.headers["retry-after"].isdigit() and r.json()["error"] == "rate_limited" and r.json()["request_id"]
        assert c.get("/api/health").status_code == 200


def test_rewind_removes_last_turn_so_regenerate_does_not_duplicate_history(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, api_keys="key-a,key-b"))) as c:
        a, b = {"X-API-Key": "key-a"}, {"X-API-Key": "key-b"}
        cid = c.post("/api/chat", json={"message": "first"}, headers=a).json()["conversation_id"]
        c.post("/api/chat", json={"message": "second", "conversation_id": cid}, headers=a)
        assert c.post(f"/api/conversations/{cid}/rewind", headers=b).status_code == 404
        r = c.post(f"/api/conversations/{cid}/rewind", headers=a).json()
        assert r["message"] == "second"
        msgs = c.get(f"/api/conversations/{cid}", headers=a).json()["messages"]
        assert [m["content"] for m in msgs if m["role"] == "user"] == ["first"] and len(msgs) == 2
        c.post("/api/chat", json={"message": r["message"], "conversation_id": cid}, headers=a)
        assert len(c.get(f"/api/conversations/{cid}", headers=a).json()["messages"]) == 4
