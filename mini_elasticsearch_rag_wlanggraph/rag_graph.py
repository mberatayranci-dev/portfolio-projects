
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

from rag_store import build_retriever
from web_search import web_search

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    api_key=os.getenv("OPENAI_API_KEY")  
)
retriever = build_retriever()

RAG_PROMPT = ChatPromptTemplate.from_template("""
You are an assistant. Use ONLY the provided context to answer.
Context:
{context}

Question: {question}
Answer in English, short and clear.
""")

WEB_PROMPT = ChatPromptTemplate.from_template("""
You are a web assistant. Use the web snippets below to answer.
Web info:
{web}

Question: {question}
Answer in English, short and clear.
""")

#STATE
class AgentState(TypedDict):
    question: str
    answer: str

#ROUTER 
def route(state: AgentState) -> Literal["rag_node", "web_node"]:
    q = state["question"].lower()
    keywords = ["elasticsearch", "index", "lucene", "mapping", "shard", "cluster"]
    return "rag_node" if any(k in q for k in keywords) else "web_node"

#RAG NODE 
def rag_node(state: AgentState) -> AgentState:
    q = state["question"]
    docs = retriever.get_relevant_documents(q)
    context = "\n\n".join([d.page_content for d in docs])

    msg = RAG_PROMPT.format_messages(context=context, question=q)
    res = llm.invoke(msg)
    return {"question": q, "answer": res.content}

#WEB NODE 
def web_node(state: AgentState) -> AgentState:
    q = state["question"]
    web_info = web_search(q)

    msg = WEB_PROMPT.format_messages(web=web_info, question=q)
    res = llm.invoke(msg)
    return {"question": q, "answer": res.content}

#BUILD GRAPH
def build_app():
    graph = StateGraph(AgentState)
    graph.add_node("rag_node", rag_node)
    graph.add_node("web_node", web_node)

    graph.set_conditional_entry_point(route, {
        "rag_node": "rag_node",
        "web_node": "web_node"
    })
    graph.add_edge("rag_node", END)
    graph.add_edge("web_node", END)

    return graph.compile()
