"""
Kurs Planı Kalite Değerlendirmesi

Bu modül, oluşturulan kurs planının yapısal kalitesini,
öğrenme hedeflerine uyumunu ve genel tutarlılığını değerlendirir.
"""

import asyncio
import sys
import json
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ragas import SingleTurnSample
from ragas.metrics import AspectCritic
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper
from data.sample_outputs import (
    SAMPLE_COURSE_SECTIONS,
    SAMPLE_ENRICHED_PROMPT,
    SAMPLE_USER_REQUIREMENTS
)


async def evaluate_outline_quality():
    """
    Kurs planının kalitesini çok boyutlu değerlendir.
    
    Değerlendirilen özellikler:
    - Yapısal tutarlılık
    - Öğrenme hedeflerine uyum
    - Zaman yönetimi
    - Kapsam dengesi
    - Başlangıç seviyesine uygunluk
    """
    
    print("=" * 70)
    print("Kurs Planı Kalite Değerlendirmesi")
    print("=" * 70)
    print()
    
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    
    metrics = {
        "structural_coherence": AspectCritic(
            name="structural_coherence",
            llm=evaluator_llm,
            definition="""
            Kurs planının yapısal tutarlılığını değerlendir.
            Bölümler mantıklı bir sırada mı?
            Her bölüm bir öncekini destekliyor mu?
            Konular arası geçişler doğal mı?
            """
        ),
        
        "learning_objective_alignment": AspectCritic(
            name="learning_objective_alignment",
            llm=evaluator_llm,
            definition="""
            Öğrenme hedeflerine uyumu değerlendir.
            Her sahnenin net bir öğrenme hedefi var mı?
            Hedefler ölçülebilir mi?
            Hedefler gerçekçi ve ulaşılabilir mi?
            """
        ),
        
        "time_management": AspectCritic(
            name="time_management",
            llm=evaluator_llm,
            definition="""
            Zaman planlamasının gerçekçiliğini değerlendir.
            Toplam süre kullanıcı isteğine uygun mu?
            Her sahneye ayrılan süre mantıklı mı?
            Karmaşık konulara yeterli süre ayrılmış mı?
            """
        ),
        
        "coverage_balance": AspectCritic(
            name="coverage_balance",
            llm=evaluator_llm,
            definition="""
            Kapsam dengesini değerlendir.
            Konular dengeli şekilde işleniyor mu?
            Temel konulara öncelik verilmiş mi?
            Gereksiz detaylandırma var mı?
            """
        ),
        
        "beginner_friendliness": AspectCritic(
            name="beginner_friendliness",
            llm=evaluator_llm,
            definition="""
            Başlangıç seviyesi için uygunluğu değerlendir.
            İlerleme adım adım mı?
            Zorluk seviyesi uygun mu?
            Ön bilgi gereksinimleri açık mı?
            """
        )
    }
    
    print("Değerlendirme metrikleri:")
    for metric_name in metrics.keys():
        display_name = metric_name.replace('_', ' ').title()
        print(f"  - {display_name}")
    print()
    
    print("=" * 70)
    print("Test: Python Programlama Temelleri Kurs Planı")
    print("=" * 70)
    print()
    
    outline_json = json.dumps(SAMPLE_COURSE_SECTIONS, indent=2, ensure_ascii=False)
    
    print("Kurs Bilgileri:")
    print(f"  Başlık: {SAMPLE_COURSE_SECTIONS['courseInfo']['title']}")
    print(f"  Toplam Süre: {SAMPLE_COURSE_SECTIONS['courseInfo']['totalDuration']} dakika")
    print(f"  Sahne Sayısı: {SAMPLE_COURSE_SECTIONS['courseInfo']['sceneCount']}")
    print(f"  Bölüm Sayısı: {len(SAMPLE_COURSE_SECTIONS['sections'])}")
    print()
    
    print("Bölüm Yapısı:")
    for section in SAMPLE_COURSE_SECTIONS['sections']:
        print(f"  {section['sectionTitle']} ({section['duration']} dk)")
        for scene in section['scenes']:
            print(f"    - Sahne {scene['sceneIndex']}: {scene['title']}")
    print()
    
    user_req_text = f"""
    Kullanıcı Gereksinimleri:
    - Konu: {SAMPLE_USER_REQUIREMENTS['topic']}
    - Hedef Süre: {SAMPLE_USER_REQUIREMENTS['duration']} dakika
    - Seviye: Başlangıç
    - Dil: {SAMPLE_USER_REQUIREMENTS['language']}
    """
    
    sample = SingleTurnSample(
        user_input=user_req_text + "\n" + SAMPLE_ENRICHED_PROMPT,
        response=outline_json,
        reference=None
    )
    
    scores = {}
    
    for metric_name, metric in metrics.items():
        try:
            display_name = metric_name.replace('_', ' ').title()
            print(f"{display_name} değerlendiriliyor...")
            score = await metric.single_turn_ascore(sample)
            scores[metric_name] = score
            
            if score >= 0.8:
                indicator = "Mükemmel"
            elif score >= 0.6:
                indicator = "İyi"
            else:
                indicator = "Geliştirilmeli"
            
            print(f"{indicator}: {score:.3f}")
            print()
            
        except Exception as e:
            print(f"Hata: {str(e)}")
            scores[metric_name] = 0.0
    
    print("=" * 70)
    print("Özet Rapor")
    print("=" * 70)
    print()
    
    valid_scores = [s for s in scores.values() if s > 0]
    if valid_scores:
        avg_score = sum(valid_scores) / len(valid_scores)
        print(f"Genel Kalite Skoru: {avg_score:.3f}")
        print()
        
        print("Metrik Detayları:")
        for metric_name, score in scores.items():
            if score > 0:
                display_name = metric_name.replace('_', ' ').title()
                bar_length = int(score * 40)
                bar = "#" * bar_length + "-" * (40 - bar_length)
                print(f"  {display_name:30s} [{bar}] {score:.2f}")
        print()
        
        print("Güçlü Yönler:")
        strong_points = [k for k, v in scores.items() if v >= 0.8]
        if strong_points:
            for point in strong_points:
                display_name = point.replace('_', ' ').title()
                print(f"  + {display_name}")
        else:
            print("  Henüz mükemmel seviyede alan tespit edilmedi")
        print()
        
        print("İyileştirme Önerileri:")
        weak_points = [(k, v) for k, v in scores.items() if v < 0.7]
        if weak_points:
            for metric_name, score in weak_points:
                display_name = metric_name.replace('_', ' ').title()
                print(f"  * {display_name} (Skor: {score:.2f})")
                
                if metric_name == "structural_coherence":
                    print("      - Bölüm sıralamasını gözden geçirin")
                    print("      - Ön koşul zincirini kontrol edin")
                
                elif metric_name == "learning_objective_alignment":
                    print("      - Her sahne için SMART hedefler belirleyin")
                    print("      - Bloom taksonomisini kullanın")
                
                elif metric_name == "time_management":
                    print("      - Karmaşık konulara daha fazla süre ayırın")
                    print("      - Toplam süreyi kullanıcı isteği ile karşılaştırın")
                
                elif metric_name == "coverage_balance":
                    print("      - Temel konulara %80 odaklanın")
                    print("      - Detay seviyesini dengeleyin")
                
                elif metric_name == "beginner_friendliness":
                    print("      - Zorluk seviyesini kademeli artırın")
                    print("      - Her yeni kavramı öncekine bağlayın")
                
                print()
        else:
            print("  Tüm alanlar kabul edilebilir seviyede")
            print()
        
        print("Genel Değerlendirme:")
        if avg_score >= 0.8:
            print("  Mükemmel kurs planı. Kullanıma hazır.")
            print("  Checkpoint onaylanabilir.")
        elif avg_score >= 0.6:
            print("  İyi kurs planı, küçük iyileştirmeler yapılabilir.")
            print("  Küçük revizyonlar sonrası onaylanabilir.")
        else:
            print("  Kurs planı önemli iyileştirme gerektiriyor.")
            print("  Yukarıdaki önerileri uygulayın.")
    
    print()
    print("=" * 70)
    print("Değerlendirme tamamlandı")
    print()
    print("Sonraki adım:")
    print("  python examples/03_narration_evaluation.py")
    print()


def main():
    """Ana fonksiyon"""
    try:
        asyncio.run(evaluate_outline_quality())
    except KeyboardInterrupt:
        print("\nDeğerlendirme durduruldu")
    except Exception as e:
        print(f"\nHata: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
