from langgraph.graph import StateGraph, END
from state import AgentState
from nodes import scraper_node, indexer_node, rag_summarizer_node

def build_rag_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("scraper", scraper_node)
    workflow.add_node("indexer", indexer_node)
    workflow.add_node("rag_summarizer", rag_summarizer_node)

    workflow.set_entry_point("scraper")
    workflow.add_edge("scraper", "indexer")
    workflow.add_edge("indexer", "rag_summarizer")
    workflow.add_edge("rag_summarizer", END)

    return workflow.compile()