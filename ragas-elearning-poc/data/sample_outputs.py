"""
Örnek veri yapıları.
"""

SAMPLE_COURSE_OUTPUT = {
    "courseInfo": {"title": "Python Programlama Temelleri", "duration": 30, "sceneCount": 6},
    "courseScenes": [
        {
            "index": 0, "title": "Python'a Giriş",
            "narrationText": "Merhaba. Bu derste Python programlama dilini öğrenmeye başlayacağız.",
            "audioDuration": 15.5
        },
        {
            "index": 1, "title": "Değişkenler",
            "narrationText": "Değişkenler, programlarımızda bilgi saklamak için kullanılır.",
            "audioDuration": 18.2
        },
        {
            "index": 2, "title": "Kontrol Yapıları",
            "narrationText": "Python'da if ifadesi ile koşullu işlemler yapabiliriz.",
            "audioDuration": 20.8
        }
    ]
}

SAMPLE_RETRIEVED_DOCS = [
    {"pageContent": "Python'da değişkenler veri saklar. Tip bildirimi gerekmez.", "metadata": {"source": "python_basics.pdf"}},
    {"pageContent": "if, elif, else yapıları koşullu işlemler için kullanılır.", "metadata": {"source": "python_basics.pdf"}},
    {"pageContent": "Python veri tipleri: str, int, float, bool, list, dict", "metadata": {"source": "python_types.pdf"}}
]

SAMPLE_USER_REQUIREMENTS = {
    "topic": "Python Programlama",
    "duration": 30,
    "sceneCount": 6,
    "language": "tr-TR",           
    "hasDocument": True,            
    "visualStyle": "professional" }

SAMPLE_ENRICHED_PROMPT = "Konu: Python Temelleri\nHedef: Yeni başlayanlar\nSüre: 30 dakika"

SAMPLE_COURSE_SECTIONS = {
    "courseInfo": {"title": "Python Programlama Temelleri", "totalDuration": 30, "sceneCount": 6},
    "sections": [
        {"sectionTitle": "Giriş", "duration": 10, "scenes": [{"sceneIndex": 0, "title": "Python'a Giriş", "duration": 5}]},
        {"sectionTitle": "Değişkenler", "duration": 10, "scenes": [{"sceneIndex": 1, "title": "Değişkenler Nedir?", "duration": 5}]}
    ]
}

TEST_SCENARIOS = {
    "perfect_rag_alignment": {
        "description": "Mükemmel alignment",
        "narrationText": "Python'da değişkenler veri saklar ve tip bildirimi gerekmez.",
        "retrievedDocs": SAMPLE_RETRIEVED_DOCS[:1],
        "expected_faithfulness": 0.95
    },
    "hallucination_case": {
        "description": "Hallüsinasyon",
        "narrationText": "Python 1989'da C++ ile yazıldı.",
        "retrievedDocs": SAMPLE_RETRIEVED_DOCS[:1],
        "expected_faithfulness": 0.3
    },
    "poor_retrieval": {
        "description": "Zayıf retrieval",
        "narrationText": "Python değişkenler.",
        "retrievedDocs": [{"pageContent": "JavaScript değişkenler.", "metadata": {"source": "js.pdf"}}],
        "expected_context_precision": 0.2
    }
}
