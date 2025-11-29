from typing import TypedDict, List, Dict
from langchain_core.documents import Document

class AgentState(TypedDict):
    urls: List[str]
    scraped_docs: List[Document] 
    summaries: Dict[str, str]