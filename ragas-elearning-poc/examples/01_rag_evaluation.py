"""
RAG Sistemi Sadakat Değerlendirmesi

Bu modül, RAG sisteminin kaynak dokümanlara ne kadar sadık kaldığını
ve hallüsinasyon üretip üretmediğini değerlendirir.
"""

import asyncio
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ragas import SingleTurnSample
from ragas.metrics import Faithfulness
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper
from data.sample_outputs import TEST_SCENARIOS


async def evaluate_rag_system():
    """
    RAG sisteminin performansını değerlendir.
    
    Üç farklı senaryo test edilir:
    1. Mükemmel doküman uyumu
    2. Hallüsinasyon tespiti
    3. Zayıf retrieval durumu
    """
    
    print("=" * 70)
    print("RAG Sistemi Sadakat Değerlendirmesi")
    print("=" * 70)
    print()
    
    print("Değerlendirme sistemi başlatılıyor...")
    print()
    
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    faithfulness = Faithfulness(llm=evaluator_llm)
    
    print("Metrikler hazır:")
    print("- Faithfulness: Kaynak dokümanlara sadakat ölçümü")
    print()
    
    test_cases = [
        {
            "name": "Test 1: Mükemmel Doküman Uyumu",
            "scenario": TEST_SCENARIOS['perfect_rag_alignment']
        },
        {
            "name": "Test 2: Hallüsinasyon Tespiti",
            "scenario": TEST_SCENARIOS['hallucination_case']
        },
        {
            "name": "Test 3: Zayıf Retrieval",
            "scenario": TEST_SCENARIOS['poor_retrieval']
        }
    ]
    
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print("=" * 70)
        print(test_case['name'])
        print("=" * 70)
        print()
        print(f"Senaryo: {test_case['scenario']['description']}")
        print()
        print(f"İçerik örneği:")
        print(f"  {test_case['scenario']['narrationText'][:120]}...")
        print()
        print(f"Kaynak doküman sayısı: {len(test_case['scenario']['retrievedDocs'])}")
        print()
        
        sample = SingleTurnSample(
            user_input="Python programlama kavramları",
            response=test_case['scenario']['narrationText'],
            retrieved_contexts=[
                doc['pageContent'] for doc in test_case['scenario']['retrievedDocs']
            ]
        )
        
        try:
            print("Sadakat skoru hesaplanıyor...")
            faithfulness_score = await faithfulness.single_turn_ascore(sample)
            
            if faithfulness_score >= 0.8:
                assessment = "Mükemmel - İçerik tamamen kaynaklara dayanıyor"
            elif faithfulness_score >= 0.6:
                assessment = "İyi - Kabul edilebilir seviyede"
            else:
                assessment = "Uyarı - Hallüsinasyon riski tespit edildi"
            
            print(f"Sadakat Skoru: {faithfulness_score:.3f}")
            print(f"Değerlendirme: {assessment}")
            
            expected = test_case['scenario'].get('expected_faithfulness')
            if expected:
                print(f"Beklenen skor: {expected:.2f}")
                deviation = abs(faithfulness_score - expected)
                if deviation < 0.2:
                    print("Sonuç: Beklenen aralıkta")
                else:
                    print("Sonuç: Beklenenden sapma var")
            
            print()
            
            results.append({
                'test_name': test_case['name'],
                'faithfulness': faithfulness_score,
                'expected': expected,
                'assessment': assessment
            })
            
        except Exception as e:
            print(f"Hata: {str(e)}")
            import traceback
            traceback.print_exc()
        
        print()
    
    print("=" * 70)
    print("Özet Rapor")
    print("=" * 70)
    print()
    
    if results:
        avg_faithfulness = sum(r['faithfulness'] for r in results) / len(results)
        print(f"Ortalama Sadakat Skoru: {avg_faithfulness:.3f}")
        print()
        
        print("Test Sonuçları:")
        for result in results:
            print(f"  {result['test_name']}")
            print(f"    Skor: {result['faithfulness']:.3f}")
            if result['expected']:
                print(f"    Beklenen: {result['expected']:.2f}")
            print(f"    {result['assessment']}")
            print()
        
        print("Öneriler:")
        if avg_faithfulness < 0.6:
            print("  Kritik: Ortalama sadakat skoru düşük")
            print("  Yapılacaklar:")
            print("    - RAG retrieval parametrelerini gözden geçirin")
            print("    - Prompt'lara kaynak kullanımı vurgusu ekleyin")
            print("    - LLM temperature değerini düşürün")
            print("    - Kaynak doküman kalitesini artırın")
        elif avg_faithfulness < 0.8:
            print("  Uyarı: Sadakat skoru iyileştirilebilir")
            print("  Yapılacaklar:")
            print("    - Chunk overlap değerini artırın")
            print("    - Embedding modelini değerlendirin")
            print("    - Reranking mekanizması ekleyin")
        else:
            print("  Durum: RAG sistemi iyi performans gösteriyor")
            print("  Mevcut yapılandırma uygun görünüyor")
    
    print()
    print("=" * 70)
    print("Değerlendirme tamamlandı")
    print()
    print("Sonraki adımlar:")
    print("  python examples/02_outline_evaluation.py - Kurs planı değerlendirmesi")
    print("  python examples/03_narration_evaluation.py - Narration kalite testi")
    print()


def main():
    """Ana fonksiyon"""
    try:
        asyncio.run(evaluate_rag_system())
    except KeyboardInterrupt:
        print("\nDeğerlendirme kullanıcı tarafından durduruldu")
    except Exception as e:
        print(f"\nBeklenmeyen hata: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
