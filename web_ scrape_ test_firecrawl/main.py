from graph import build_rag_graph
from utils import clear_vector_db

def main():
    clear_vector_db()
    
    target_urls = [
        "https://openai.com/index/sora/",
        "https://python.langchain.com/docs/introduction/",
        "https://www.anthropic.com/news/claude-opus-4-5",
        "https://docs.pinecone.io/home",
        "https://mistral.ai/news/mixtral-of-experts/",
        "https://huggingface.co/blog/llama3",
        "https://stability.ai/news/stable-diffusion-3",
        "https://docs.llamaindex.ai/en/stable/",
        "https://midjourney.com/home",
        "https://nvidianews.nvidia.com/news/generative-ai-microservices"
    ]
    
    print("Agent Başlatılıyor...")
    
    app = build_rag_graph()
    result = app.invoke({"urls": target_urls})
    
    print("\n" + "="*50)
    print("SONUÇLAR")
    print("="*50)
    
    for url, summary in result['summaries'].items():
        print(f"\n🔗 {url}")
        print("-" * 50)
        print(summary)

if __name__ == "__main__":
    main()