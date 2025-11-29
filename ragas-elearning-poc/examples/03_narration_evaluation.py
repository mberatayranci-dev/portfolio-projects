"""
Narration Metni Kalite Değerlendirmesi

Bu modül, üretilen eğitim metinlerinin (narration) kalitesini
eğitimsel netlik, ilgi çekicilik ve dil akıcılığı açısından değerlendirir.
"""

import asyncio
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ragas import SingleTurnSample
from ragas.metrics import Faithfulness, AspectCritic
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper
from data.sample_outputs import (
    SAMPLE_COURSE_OUTPUT,
    SAMPLE_RETRIEVED_DOCS
)


async def evaluate_narration_quality():
    """
    Narration metinlerinin eğitimsel kalitesini değerlendir.
    
    Değerlendirilen özellikler:
    - Eğitimsel netlik
    - İlgi çekicilik
    - Dil akıcılığı
    - Kaynak sadakati
    """
    
    print("=" * 70)
    print("Narration Kalite Değerlendirmesi")
    print("=" * 70)
    print()
    
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    
    metrics = {
        "educational_clarity": AspectCritic(
            name="educational_clarity",
            llm=evaluator_llm,
            definition="""
            Eğitim metninin ne kadar net ve anlaşılır olduğunu değerlendir.
            Jargon kullanımı uygun mu?
            Örnekler yeterli ve açıklayıcı mı?
            Adım adım açıklama yapılmış mı?
            """
        ),
        "engagement": AspectCritic(
            name="engagement",
            llm=evaluator_llm,
            definition="""
            Metnin öğrenciyi ne kadar ilgilendirdiğini değerlendir.
            Öğrenci ile direkt iletişim var mı?
            Motivasyon unsurları mevcut mu?
            Etkileşimli unsurlar kullanılmış mı?
            """
        ),
        "language_fluency": AspectCritic(
            name="language_fluency",
            llm=evaluator_llm,
            definition="""
            Dil akıcılığını değerlendir.
            Gramer doğru mu?
            Cümleler akıcı mı?
            Geçişler doğal mı?
            """
        ),
        "faithfulness": Faithfulness(llm=evaluator_llm)
    }
    
    print("Değerlendirme metrikleri:")
    print("  - Educational Clarity: Eğitimsel netlik")
    print("  - Engagement: İlgi çekicilik")
    print("  - Language Fluency: Dil akıcılığı")
    print("  - Faithfulness: Kaynak sadakati")
    print()
    
    scenes = SAMPLE_COURSE_OUTPUT['courseScenes'][:3]
    
    for i, scene in enumerate(scenes, 1):
        print("=" * 70)
        print(f"Sahne {i}: {scene['title']}")
        print("=" * 70)
        print()
        print("Narration Metni:")
        print(f"  {scene['narrationText']}")
        print()
        
        retrieved_context = []
        if i <= len(SAMPLE_RETRIEVED_DOCS):
            retrieved_context = [SAMPLE_RETRIEVED_DOCS[i-1]['pageContent']]
        
        sample = SingleTurnSample(
            user_input=f"Sahne {scene['index']}: {scene['title']}",
            response=scene['narrationText'],
            retrieved_contexts=retrieved_context
        )
        
        scores = {}
        for metric_name, metric in metrics.items():
            try:
                display_name = metric_name.replace('_', ' ').title()
                print(f"{display_name} değerlendiriliyor...")
                score = await metric.single_turn_ascore(sample)
                scores[metric_name] = score
                
                if score >= 0.7:
                    indicator = "İyi"
                elif score >= 0.5:
                    indicator = "Orta"
                else:
                    indicator = "Zayıf"
                
                print(f"{indicator}: {score:.3f}")
            except Exception as e:
                print(f"Hata: {str(e)}")
        
        avg = sum(scores.values()) / len(scores) if scores else 0
        print()
        print(f"Sahne Ortalama Skoru: {avg:.3f}")
        
        if avg >= 0.8:
            print("Değerlendirme: Mükemmel sahne metni")
        elif avg >= 0.6:
            print("Değerlendirme: İyi, küçük iyileştirmeler yapılabilir")
        else:
            print("Değerlendirme: Sahne revize edilmeli")
        print()
    
    print("=" * 70)
    print("Değerlendirme tamamlandı")
    print()


def main():
    """Ana fonksiyon"""
    try:
        asyncio.run(evaluate_narration_quality())
    except KeyboardInterrupt:
        print("\nDeğerlendirme durduruldu")
    except Exception as e:
        print(f"\nHata: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
