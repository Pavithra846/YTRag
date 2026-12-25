from langgraph.graph import StateGraph, START, END
from graph import state
from graph.state import RAGState
from graph.nodes import nodes
from IPython.display import Image, display


def build_graph(self):
    node = nodes()
    graph = StateGraph(RAGState)

    graph.add_node("classify", lambda state: node.classify_question(state, self.rags))

    graph.add_node(
        "document_summary",
        lambda state: node.document_summary_node(state, self)
    )

    graph.add_node(
            "topic_summary",
            lambda state: node.topic_summary_node(state, self.rags)
        )
    graph.add_node(
            "normal_rag",
            lambda state: node.normal_rag_node(state, self.rags)
        )

    graph.add_node(
                "importance_list",
                lambda state: node.importance_list_node(state, self.rags)
            )

    graph.add_edge(START, "classify")

    graph.add_conditional_edges(
        "classify",
        node.route_question,
        {
            "normal_rag": "normal_rag",
            "topic_summary": "topic_summary",
            "document_summary": "document_summary",
            "importance_list": "importance_list"
        }
    )

    graph.add_edge("normal_rag", END)
    graph.add_edge("topic_summary", END)
    graph.add_edge("document_summary", END)
    graph.add_edge("importance_list", END)

    app = graph.compile()
    # print(app.get_graph().draw_mermaid())
    return app