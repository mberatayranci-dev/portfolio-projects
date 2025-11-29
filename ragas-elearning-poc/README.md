# E-Öğrenme İçerik Kalite Değerlendirme Sistemi

Bu proje, LangGraph tabanlı e-öğrenme içerik üretim sisteminin kalitesini objektif metriklerle değerlendiren bir Proof of Concept (PoC) çalışmasıdır.

## Genel Bakış

Yapay zeka ile üretilen eğitim içeriğinin kalitesini otomatik olarak ölçen bir sistem geliştirdik. Ragas framework'ü kullanarak RAG (Retrieval-Augmented Generation) sisteminin performansını ve üretilen içeriğin eğitimsel kalitesini değerlendiriyoruz.

### Temel Özellikler

- RAG sisteminin doğruluğunu ölçme
- Kaynak dokümanlara sadakat kontrolü
- Hallüsinasyon tespiti
- Kurs planı yapısal tutarlılık analizi
- Narration metinlerinin eğitimsel kalite değerlendirmesi

## Neden Bu Sistem Gerekli

Mevcut durumda e-öğrenme içeriği üretilirken kalite kontrolü manuel yapılmakta veya sistematik bir değerlendirme bulunmamaktadır. Bu durum şu sorunlara yol açmaktadır:

1. Manuel inceleme zaman alıcıdır ve tutarsız sonuçlar verebilir
2. Yapay zeka bazen kaynak dokümanlarda olmayan bilgiler üretebilir (hallüsinasyon)
3. Kalite standartları subjektiftir ve ölçülebilir metrikler yoktur
4. İçeriğin ne zaman "iyi" olduğuna objektif karar verilemez

Bu sistem, yukarıdaki sorunlara çözüm sunmak için geliştirilmiştir.

## Değerlendirme Metrikleri

### 1. Faithfulness 

Üretilen içeriğin kaynak dokümanlara ne kadar sadık olduğunu ölçer. Bu metrik hallüsinasyon tespiti için kritik öneme sahiptir.

**Değerlendirme:** 0.0 ile 1.0 arasında bir skor
- 0.85 ve üzeri: Mükemmel, içerik tamamen kaynaklara dayanıyor
- 0.70 - 0.84: İyi, kabul edilebilir seviyede
- 0.70 altı: Hallüsinasyon riski var, revizyon gerekli

### 2. Context Precision 

RAG sisteminin doğru dokümanları bulma yeteneğini ölçer. Retrieval sisteminin kalitesini gösterir.

**Değerlendirme:** İlgili dokümanların sistemin getirdiği dokümanlara oranı

### 3. Educational Clarity 

İçeriğin öğrenci için ne kadar net ve anlaşılır olduğunu değerlendirir.

**Kriterler:**
- Jargon kullanımının uygunluğu
- Örneklerin varlığı ve kalitesi
- Adım adım açıklama yapısı
- Kavramların basit dille anlatımı

### 4. Engagement 

İçeriğin öğrenciyi ne kadar ilgilendirdiğini ölçer.

**Kriterler:**
- Öğrenci ile direkt iletişim kurma
- Soru sorma ve etkileşim
- Motivasyonel unsurlar
- Hikaye anlatımı teknikleri

### 5. Structural Coherence 

Kurs planının mantıksal akışını ve tutarlılığını değerlendirir.

**Kriterler:**
- Konuların doğru sıralanması
- Ön koşul bilgilerin kontrolü
- Zorluk seviyesinin kademeli artışı
- Bölümler arası bağlantı

## Kurulum

### Gereksinimler

- Python 
- OpenAI API anahtarı


### Adımlar

1. Sanal ortam oluşturun:

```bash
python -m venv venv
```

2. Sanal ortamı aktif edin:

Windows:
```cmd
venv\Scripts\activate
```

3. Bağımlılıkları yükleyin:

```bash
pip install -r requirements.txt
```

4. Çevre değişkenlerini ayarlayın:

```bash
cp .env.example .env
```

.env dosyasını düzenleyerek OpenAI API anahtarınızı ekleyin:
```
OPENAI_API_KEY=your-api-key-here
```

## Kullanım

### RAG Sistemi Değerlendirmesi

RAG sisteminin kaynak dokümanlara sadakatini test etmek için:

```bash
python examples/01_rag_evaluation.py
```

Bu test üç senaryo içerir:
- Mükemmel doküman uyumu
- Hallüsinasyon tespiti
- Zayıf retrieval durumu

### Kurs Planı Kalite Kontrolü

Oluşturulan kurs planının yapısal kalitesini değerlendirmek için:

```bash
python examples/02_outline_evaluation.py
```

Değerlendirilen özellikler:
- Yapısal tutarlılık
- Öğrenme hedeflerine uyum
- Zaman planlaması
- Kapsam dengesi

### Narration Metni Değerlendirmesi

Eğitim metinlerinin kalitesini ölçmek için:

```bash
python examples/03_narration_evaluation.py
```

Ölçülen özellikler:
- Eğitimsel netlik
- İlgi çekicilik
- Dil akıcılığı
- Teknik doğruluk

## Kalite Eşik Değerleri

Ortama göre önerilen minimum kalite skorları:

### Production 

- Faithfulness: 0.85
- Relevancy: 0.80
- Coherence: 0.75
- Engagement: 0.70
- Technical Accuracy: 0.90

### Staging 

- Faithfulness: 0.70
- Relevancy: 0.65
- Coherence: 0.60
- Engagement: 0.60
- Technical Accuracy: 0.75

### Development 

- Faithfulness: 0.60
- Relevancy: 0.55
- Coherence: 0.50
- Engagement: 0.50
- Technical Accuracy: 0.60

## Maliyet Analizi

### API Kullanım Maliyetleri

GPT-4o-mini model fiyatlandırması:
- Input: $0.150 / 1M token
- Output: $0.600 / 1M token

Tek bir sahne değerlendirmesi:
- Ortalama maliyet: $0.003 (yaklaşık 0.10 TL)

Aylık tahmini maliyet (1000 sahne):
- Toplam: $3.30 (yaklaşık 100 TL)

Manuel incelemeye göre zaman ve maliyet tasarrufu:
- Manuel inceleme: 15 dakika/sahne
- Ragas ile: 30 saniye/sahne
- Tasarruf: %60 zaman, önemli maliyet avantajı

## Sorun Giderme

### Faithfulness Skoru Düşük

Sorun: İçerik kaynak dokümanlara yeterince sadık değil

Çözümler:
- RAG retrieval parametrelerini optimize edin (chunk size, top-k)
- Prompt'lara kaynak kullanımı vurgusunu artırın
- LLM temperature parametresini düşürün
- Kaynak doküman kalitesini iyileştirin

### Context Precision Düşük

Sorun: Retrieval sistemi alakasız dokümanlar getiriyor

Çözümler:
- Embedding modelini değerlendirin
- Similarity threshold'u ayarlayın
- Reranking mekanizması ekleyin
- Chunk stratejisini gözden geçirin

### Düşük Engagement Skoru

Sorun: İçerik öğrenci için yeterince ilgi çekici değil

Çözümler:
- Öğrenci ile direkt konuşma tarzı ekleyin
- Pratik örnekler artırın
- Soru-cevap formatı kullanın
- Motivasyonel unsurlar ekleyin


## Sonraki Adımlar

### Faz 1: Doğrulama 

Gerçek production içerikleriyle test yapılması ve eşik değerlerinin kalibre edilmesi.

### Faz 2: Entegrasyon

Checkpoint node'larına entegrasyon ve otomatik kalite kontrol mekanizmalarının eklenmesi.

### Faz 3: Production Deployment 

Staging ortamında test sonrası kademeli olarak production ortamına geçiş.

### Faz 4: Optimizasyon (Sürekli)

Kullanım verilerine göre metriklerin iyileştirilmesi ve yeni özelliklerin eklenmesi.

## Referanslar

- Ragas Framework: https://docs.ragas.io/
- LangChain Documentation: https://python.langchain.com/
- LangGraph: https://langchain-ai.github.io/langgraph/
