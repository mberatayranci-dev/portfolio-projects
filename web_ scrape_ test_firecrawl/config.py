import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    CHROMA_DB_PATH = "./chroma_db"
    COLLECTION_NAME = "web_scrapes"
    MODEL_NAME = "gpt-4o"
    RETRIEVAL_K = 5