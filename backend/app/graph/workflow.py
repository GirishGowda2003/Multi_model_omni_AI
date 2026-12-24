"""LangGraph StateGraph assembly.

    START -> input_classifier -> supervisor -(conditional fan-out)-> <agent nodes>
          -> response_synthesizer -> final_response_node -> END

Each enabled agent in the registry automatically gets a node. Tool execution is a service
(app.tools.ToolExecutor) invoked by agents inside their node, so tool calls appear in that agent's trace.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agents.registry import AgentRegistry
from app.agents.supervisor import SupervisorAgent
from app.graph.nodes import GraphNodes
from app.graph.state import OmniState
from app.services.llm_service import LLMRuntime


def build_workflow(registry: AgentRegistry, supervisor: SupervisorAgent, runtime: LLMRuntime):
    """Conversation memory lives in the database (ChatService loads history into `messages`),
    so the graph itself is stateless and needs no checkpointer."""

    nodes = GraphNodes(registry, supervisor, runtime)
    g = StateGraph(OmniState)

    g.add_node("input_classifier", nodes.input_classifier)
    g.add_node("supervisor", nodes.supervisor_node)
    g.add_node("response_synthesizer", nodes.response_synthesizer)

    # Avoid a naming conflict with the OmniState field "final_response".
    g.add_node("final_response_node", nodes.final_response)

    agent_nodes = []
    for agent in registry.enabled():
        name = f"{agent.name.value}_agent"
        g.add_node(name, nodes.make_agent_node(agent))
        g.add_edge(name, "response_synthesizer")
        agent_nodes.append(name)

    g.add_edge(START, "input_classifier")
    g.add_edge("input_classifier", "supervisor")
    g.add_conditional_edges("supervisor", nodes.route_after_supervisor, agent_nodes)
    g.add_edge("response_synthesizer", "final_response_node")
    g.add_edge("final_response_node", END)

    return g.compile()
