from fastapi.testclient import TestClient

from app.main import create_app
from app.services.context_service import pack_conversation_history
from tests.conftest import make_settings


def test_context_packer_keeps_recent_and_compacts_older():
    msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Message number {i} " + ("detail " * 80)}
            for i in range(40)]
    packed = pack_conversation_history(msgs, "latest question", max_window=12, token_budget=6000)
    assert packed.window_messages <= 12
    assert packed.compacted_messages == 40 - packed.window_messages
    assert packed.digest and "Message number 0" in packed.digest
    stats = packed.stats(memory_hits=2, rag_hits=3)
    assert stats["memory_hits"] == 2 and stats["rag_hits"] == 3 and stats["token_budget"] == 6000


def test_chromadb_memory_indexes_searches_and_isolates_owners(tmp_path):
    app = create_app(make_settings(tmp_path, api_keys="key-a,key-b"))
    with TestClient(app) as c:
        a, b = {"X-API-Key": "key-a"}, {"X-API-Key": "key-b"}
        r = c.post("/api/chat", json={"message": "We are deploying ChromaDB vector search with Kubernetes", "topic": "RAG Infra"}, headers=a)
        assert r.status_code == 200
        body = r.json()
        assert body["context_stats"]["token_budget"] == 24000

        # Owner A finds the memory in ChromaDB
        s_a = c.get("/api/memory/search", params={"q": "ChromaDB Kubernetes"}, headers=a).json()
        assert len(s_a["memory_hits"]) >= 1
        assert s_a["memory_hits"][0]["topic"] == "RAG Infra"

        # Owner B cannot see Owner A's memory vectors or stats
        s_b = c.get("/api/memory/search", params={"q": "ChromaDB Kubernetes"}, headers=b).json()
        assert s_b["memory_hits"] == []

        stats_a = c.get("/api/chromadb/stats", headers=a).json()
        assert stats_a["engine"] == "ChromaDB" and stats_a["total_vectors"] >= 1

        # Deleting the conversation cleans up its ChromaDB vectors
        cid = body["conversation_id"]
        assert c.delete(f"/api/conversations/{cid}", headers=a).status_code == 204
        assert c.get("/api/chromadb/stats", headers=a).json()["total_vectors"] == 0


def test_topic_faq_bot_crud_generate_ask_and_isolation(tmp_path):
    app = create_app(make_settings(tmp_path, api_keys="key-a,key-b"))
    with TestClient(app) as c:
        a, b = {"X-API-Key": "key-a"}, {"X-API-Key": "key-b"}
        gen = c.post("/api/topic-bot/faqs/generate", json={"topic": "ChromaDB", "count": 3}, headers=a)
        assert gen.status_code == 200 and len(gen.json()["created"]) == 3

        created = c.post("/api/topic-bot/faqs", json={
            "topic": "ChromaDB",
            "question": "How does cosine distance work?",
            "answer": "Cosine similarity measures the angle between normalized vectors.",
        }, headers=a)
        assert created.status_code == 201
        faq_id = created.json()["id"]

        # Owner B cannot see or delete Owner A's FAQ
        assert c.get("/api/topic-bot/faqs", headers=b).json() == []
        assert c.delete(f"/api/topic-bot/faqs/{faq_id}", headers=b).status_code == 404

        ask = c.post("/api/topic-bot/ask", json={
            "topic": "ChromaDB", "question": "Explain cosine distance", "depth": "quick"
        }, headers=a)
        assert ask.status_code == 200
        ans = ask.json()
        assert ans["sources_used"]["faqs"] >= 1 and len(ans["follow_ups"]) >= 1

        assert c.delete(f"/api/topic-bot/faqs/{faq_id}", headers=a).status_code == 204


def test_conversation_search_pin_export_and_dashboard(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        c1 = c.post("/api/chat", json={"message": "Alpha quantum computing notes", "topic": "Physics"}).json()["conversation_id"]
        c2 = c.post("/api/chat", json={"message": "Beta pasta recipe ideas", "topic": "Cooking"}).json()["conversation_id"]

        # Pin c2 so it floats to top
        patched = c.patch(f"/api/conversations/{c2}", json={"pinned": True, "topic": "Italian Food"}).json()
        assert patched["pinned"] is True and patched["topic"] == "Italian Food"

        listed = c.get("/api/conversations").json()
        assert listed[0]["id"] == c2 and listed[0]["message_count"] == 2

        searched = c.get("/api/conversations", params={"q": "quantum"}).json()
        assert [x["id"] for x in searched] == [c1]

        md = c.get(f"/api/conversations/{c1}/export", params={"format": "markdown"})
        assert md.status_code == 200 and "quantum computing" in md.text

        dash = c.get("/api/dashboard").json()
        assert dash["counts"]["conversations"] == 2
        assert dash["counts"]["pinned_conversations"] == 1
        assert dash["chromadb"]["engine"] == "ChromaDB"
        assert dash["runtime"]["context_token_budget"] == 24000

        # Runtime context window update works
        upd = c.put("/api/settings", json={"context_token_budget": 64000, "history_window": 80, "rag_top_k": 12}).json()
        assert upd["context_token_budget"] == 64000 and upd["history_window"] == 80 and upd["rag_top_k"] == 12
