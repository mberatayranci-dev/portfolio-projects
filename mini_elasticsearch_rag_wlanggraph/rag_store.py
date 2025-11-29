import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_DIR = "./chroma_db"

def build_retriever():
    """
    Elasticsearch PDF dökümanını (veya text dosyasını) vektörleştirip
    Chroma veritabanına kaydeder ve retriever nesnesi döndürür.
    """
    # PDF dosyanın yolu
    pdf_path = "elasticsearch_tutorial.pdf"  # veya .txt kullanıyorsan değiştir
    
    # Dosya kontrolü
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"❌ Döküman bulunamadı: {pdf_path}")

    # Dökümanı yükle
    if pdf_path.endswith(".pdf"):
        loader = PyPDFLoader(pdf_path)
    elif pdf_path.endswith(".txt"):
        loader = TextLoader(pdf_path, encoding="utf-8")
    else:
        raise ValueError("Desteklenmeyen dosya formatı. Sadece .pdf veya .txt kullanılabilir.")

    docs = loader.load()
    print(f"📄 {len(docs)} döküman yüklendi: {pdf_path}")

    #Embedding modeli 
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    #Chroma oluştur veya yükle
    os.makedirs(CHROMA_DIR, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    print("✅ Chroma retriever hazır (./chroma_db).")

    return retriever
