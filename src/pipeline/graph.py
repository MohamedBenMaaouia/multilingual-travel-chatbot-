"""The whole chatbot graph (docs/workflow_explained.md).

    START -> understanding (subgraph) -> supervisor --route--> clarifier         -> END
                                                           -> chat              -> END
                                                           -> refine            -> responder -> END
                                                           -> flights / hotels / destination / money /
                                                              local_transport (experts) -> responder -> END

The Supervisor starts the experts with `Send`: one Send per request, each carrying its own task. One request ->
one expert; two requests in one message ("a flight to Paris and a hotel there") -> two experts IN PARALLEL, and the
Responder runs once, after both (LangGraph waits for every node of the round before the next one).

Memory between messages: the checkpointer saves the state under a thread_id (one conversation).
"""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.labels import SUBCAT_TO_CAT
from src.pipeline.chat_agent import chat_agent_node
from src.pipeline.clarifier import clarifier_node
from src.pipeline.experts import EXPERTS
from src.pipeline.refiner import refine_node
from src.pipeline.responder import responder_node
from src.pipeline.state import ChatState, Context
from src.pipeline.supervisor import EXPERT, supervisor_node
from src.pipeline.understanding import build_understanding


def dispatch(state):
    """Follow the Supervisor's decision: one node, or one Send per task (the expert of the task's category)."""
    if state["route"] in ("clarifier", "chat", "refine"):
        return state["route"]
    return [Send(EXPERT[SUBCAT_TO_CAT[task["topic"]]], {"task": task}) for task in state["tasks"]]


def build_graph(checkpointer=None):
    g = StateGraph(ChatState, context_schema=Context)
    g.add_node("understanding", build_understanding())      # stage 1 (a subgraph used as one node)
    g.add_node("supervisor", supervisor_node)                # stage 2
    g.add_node("clarifier", clarifier_node)                  # stage 3
    g.add_node("chat", chat_agent_node)
    g.add_node("refine", refine_node)
    for name, expert in EXPERTS.items():
        g.add_node(name, expert)
    g.add_node("responder", responder_node)                  # stage 4

    g.add_edge(START, "understanding")
    g.add_edge("understanding", "supervisor")
    # the Supervisor wrote `route` (+ `tasks`); dispatch() just follows it (the decision itself is in supervisor.py)
    g.add_conditional_edges("supervisor", dispatch, ["clarifier", "chat", "refine", *EXPERTS])
    g.add_edge("clarifier", END)
    g.add_edge("chat", END)
    g.add_edge("refine", "responder")
    for name in EXPERTS:
        g.add_edge(name, "responder")
    g.add_edge("responder", END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


if __name__ == "__main__":
    print(build_graph().get_graph(xray=1).draw_mermaid())    # xray=1: also draw inside the subgraph
