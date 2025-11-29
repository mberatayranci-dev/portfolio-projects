from firecrawl import FirecrawlApp
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from config import Config
from state import AgentState

def scraper_node(state: AgentState):
    print(f"Web tarama işlemi başladı. Hedef: {len(state['urls'])} site.")
    
    urls = state['urls']
    app = FirecrawlApp(api_key=Config.FIRECRAWL_API_KEY)
    docs = []
    
    for url in urls:
        print(f"Taranıyor: {url}")
        try:
          
            try:
                response = app.scrape(url, params={'formats': ['markdown']})
            except TypeError:
                response = app.scrape(url)
            
            content = None
            if isinstance(response, dict):
                content = response.get('data', {}).get('markdown') or response.get('markdown')
            else:
                content = getattr(response, 'markdown', None)

            if content:
                docs.append(Document(page_content=content, metadata={"source": url}))
            else:
                print(f"İçerik boş döndü: {url}")

        except Exception as e:
            print(f"Hata oluştu ({url}): {e}")
            
    return {"scraped_docs": docs}

def indexer_node(state: AgentState):
    docs = state['scraped_docs']
    if not docs:
        return {}

    print(f"{len(docs)} doküman veritabanına işleniyor...")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    split_docs = splitter.split_documents(docs)
    
    if split_docs:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        Chroma.from_documents(
            documents=split_docs,
            embedding=embeddings,
            persist_directory=Config.CHROMA_DB_PATH,
            collection_name=Config.COLLECTION_NAME
        )
    
    return {}

def rag_summarizer_node(state: AgentState):
    print("Özetleme işlemi başlatılıyor...")
    
    urls = state['urls']
    summaries = {}
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = Chroma(
        persist_directory=Config.CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name=Config.COLLECTION_NAME
    )
    
    llm = ChatOpenAI(model=Config.MODEL_NAME, temperature=0)
    prompt = ChatPromptTemplate.from_template("{context}\n\nYukarıdaki içeriği yönetici olarak özetle. Teknolojinin veya projenin amacını açıkla. Gereksiz detaylara girme profesyonel bir dil kullan.")
    
    for url in urls:
        relevant_docs = db.similarity_search("Overview", k=Config.RETRIEVAL_K, filter={"source": url})
        
        if relevant_docs:
            context = "\n".join([d.page_content for d in relevant_docs])
            response = (prompt | llm).invoke({"context": context})
            summaries[url] = response.content
            print(f"Özetlendi: {url}")
        else:
            summaries[url] = "Veri bulunamadı."
            
    return {"summaries": summaries}