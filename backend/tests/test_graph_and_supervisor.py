import pytest

from app.agents.base import BaseAgent
from app.agents.registry import AgentRegistry
from app.agents.supervisor import SupervisorAgent
from app.schemas.agents import AgentInput, AgentOutput
from app.schemas.common import AgentName, Modality, StepStatus
from app.services.llm_service import LLMRuntime, extract_json
from tests.conftest import chat_service_with, make_settings, png_bytes, route_json, scripted


class StubAgent(BaseAgent):
    name = AgentName.AUDIO
    description = "stub"
    modalities = [Modality.AUDIO]
    phase = 4
    text = "stub says hi"

    async def _run(self, data: AgentInput) -> AgentOutput:
        return AgentOutput(agent=self.name, status=StepStatus.SUCCESS, content=self.text)


def supervisor_for(tmp_path, router_reply, *, router_raises=False, enabled=(AgentName.TEXT,)):
    class R:  # minimal registry exposing only the given agents
        def __init__(self): self.names = list(enabled)
        def enabled(self): return [type("A", (), {"name": n, "description": "d"})() for n in self.names]
        def enabled_names(self): return self.names
        def get(self, n): return object() if n in self.names else None
    rt = LLMRuntime(make_settings(tmp_path), router=scripted(router_reply, raise_error=router_raises))
    return SupervisorAgent(rt, R())


@pytest.mark.parametrize("reply", ["not json at all", '{"intent": "x"}', '{"intent":"x","agents":[]}',
                                   '{"intent":"x","agents":["image"]}', '{"intent":"x","agents":["telepathy"]}'])
async def test_supervisor_falls_back_to_text_on_bad_output(tmp_path, reply):
    plan = await supervisor_for(tmp_path, reply).plan("hello", [Modality.TEXT], [])
    assert plan.agents == [AgentName.TEXT] and "fallback" in plan.reasoning


async def test_supervisor_falls_back_when_router_llm_errors(tmp_path):
    plan = await supervisor_for(tmp_path, "x", router_raises=True).plan("hello", [Modality.TEXT], [])
    assert plan.agents == [AgentName.TEXT] and "fallback" in plan.reasoning


async def test_supervisor_parses_fenced_json_dedupes_and_drops_disabled(tmp_path):
    reply = "Sure!\n```json\n" + route_json(["text", "image", "text"]) + "\n```"
    plan = await supervisor_for(tmp_path, reply).plan("hi", [Modality.TEXT], [])
    assert plan.agents == [AgentName.TEXT] and "fallback" not in plan.reasoning
    assert plan.usage["total_tokens"] == 10


async def test_supervisor_guardrail_adds_agent_for_attached_modality_llm_forgot(tmp_path):
    sup = supervisor_for(tmp_path, route_json(["text"]), enabled=(AgentName.TEXT, AgentName.AUDIO))
    plan = await sup.plan("hi", [Modality.TEXT, Modality.AUDIO], [])
    assert plan.agents == [AgentName.TEXT, AgentName.AUDIO] and "guardrail" in plan.reasoning


def test_extract_json_tolerates_prose():
    assert extract_json('Here you go: {"a": 1} hope that helps') == {"a": 1}


async def test_multi_agent_fanout_fuses_outputs_with_llm(tmp_path):
    answer = scripted("text answer", "FUSED ANSWER")  # 1st call: text agent, 2nd: synthesizer fusion
    c = await chat_service_with(tmp_path, [StubAgent()], answer_llm=answer, router_llm=scripted(route_json(["text", "audio"])))
    r = await c.chat.chat("anon", "compare these", "conv_multi_001")
    assert set(r.agents_used) == {AgentName.TEXT, AgentName.AUDIO}
    assert r.response == "FUSED ANSWER"
    fusion_input = str(answer.calls[-1])
    assert "text answer" in fusion_input and "stub says hi" in fusion_input
    nodes = [t.node for t in r.trace]
    assert nodes.index("supervisor") < nodes.index("text_agent") < nodes.index("response_synthesizer")
    assert "audio_agent" in nodes
    assert r.usage["total_tokens"] > 0


async def test_fusion_failure_falls_back_to_sections(tmp_path):
    answer = scripted("text answer")
    c = await chat_service_with(tmp_path, [StubAgent()], answer_llm=answer, router_llm=scripted(route_json(["text", "audio"])))
    # make only the 2nd answer-LLM call (fusion) fail
    orig = answer._generate
    state = {"n": 0}
    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] >= 2:
            raise ConnectionError("down")
        return orig(*a, **k)
    object.__setattr__(answer, "_generate", flaky)
    r = await c.chat.chat("anon", "go", "conv_fuse_fail1")
    assert "### Text analysis" in r.response and "### Audio analysis" in r.response


async def test_per_turn_state_does_not_leak_across_turns(tmp_path):
    c = await chat_service_with(tmp_path, [StubAgent()], answer_llm=scripted("a", "fused"),
                                router_llm=scripted(route_json(["text", "audio"])))
    first = await c.chat.chat("anon", "one", "conv_leak_0001")
    second = await c.chat.chat("anon", "two", "conv_leak_0001")
    assert len(first.agents_used) == len(second.agents_used) == 2
    assert [t.node for t in second.trace].count("supervisor") == 1


async def test_one_failing_agent_degrades_gracefully(tmp_path):
    class Boom(StubAgent):
        async def _run(self, data):
            raise RuntimeError("kaboom")
    c = await chat_service_with(tmp_path, [Boom()], answer_llm=scripted("text answer"),
                                router_llm=scripted(route_json(["text", "audio"])))
    r = await c.chat.chat("anon", "go", "conv_boom_0001")
    assert r.agents_used == [AgentName.TEXT] and "audio agent failed" in r.response
    assert any(t.node == "audio_agent" and t.status == StepStatus.ERROR for t in r.trace)


async def test_unsupported_modality_note_when_no_agent_registered(tmp_path):
    c = await chat_service_with(tmp_path, answer_llm=scripted("ok"), router_llm=scripted(route_json(["text"])))
    del c.registry._agents[AgentName.VIDEO]  # simulate a deployment without the video agent
    from app.graph.workflow import build_workflow
    from app.services.chat_service import ChatService
    c.chat = ChatService(build_workflow(c.registry, SupervisorAgent(c.runtime, c.registry), c.runtime),
                         c.repo, c.uploads, c.documents)
    # a tiny mp4-looking file passes sniffing (ftyp box) so it can be attached
    meta = await c.uploads.save("anon", "clip.mp4", b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isom" + b"\x00" * 32)
    r = await c.chat.chat("anon", "what happens?", "conv_modal_001", [meta["id"]])
    assert "can't process **video**" in r.response
