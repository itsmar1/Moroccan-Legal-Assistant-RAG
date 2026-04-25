from src.retrieval.citation_extractor import Citation


def build_legal_qa_prompt(
    query: str,
    articles: list[dict],
    citations: list[Citation],
) -> str:
    """
    Build the RAG prompt for legal question answering.

    Design decisions:
    1. System role is explicit about being grounded in provided articles only
       — this is the primary hallucination guard
    2. Each article is clearly delimited with its ID so the model can cite precisely
    3. The model is instructed to say 'not found' rather than guess
       — critical for a legal system where wrong answers have real consequences
    4. Language instruction: respond in the same language as the question
       — supports Arabic, French, and English queries naturally
    """

    # Format retrieved articles as numbered context blocks
    context_blocks = []
    for i, article in enumerate(articles, start=1):
        block = f"""[مصدر {i}]
المعرّف: {article['article_id']}
المادة: {article.get('article_number', 'غير محدد')}
القانون: {article.get('code_name', 'غير محدد')}
النص:
{article.get('clean_text', '')}
"""
        context_blocks.append(block)

    context = "\n---\n".join(context_blocks)

    prompt = f"""أنت مساعد قانوني متخصص في القانون المغربي. مهمتك الإجابة على الأسئلة القانونية بدقة واحترافية، مستنداً حصراً إلى النصوص القانونية المقدمة أدناه.

قواعد صارمة يجب الالتزام بها:
1. استند فقط إلى المصادر المقدمة — لا تضف أي معلومات من خارجها
2. اذكر دائماً رقم المادة والقانون المصدر في إجابتك
3. إذا لم تجد إجابة في المصادر المقدمة، قل صراحةً: "لم أجد نصاً قانونياً محدداً يجيب على هذا السؤال في المصادر المتاحة"
4. أجب بنفس لغة السؤال (عربي، فرنسي، أو إنجليزي)
5. كن دقيقاً في نقل النصوص القانونية — لا تعدّل على المعنى

النصوص القانونية المرجعية:
{context}

السؤال: {query}

الإجابة:"""

    return prompt


def build_faithfulness_check_prompt(
    answer: str,
    articles: list[dict],
) -> str:
    """
    Secondary prompt to verify the generated answer doesn't contain
    claims not supported by the retrieved articles.
    Used in the evaluation pipeline — not called at query time.
    """
    context = "\n".join(a.get("clean_text", "") for a in articles)

    return f"""راجع الإجابة التالية وتحقق من أنها مستندة فقط إلى النصوص القانونية المقدمة.

النصوص القانونية:
{context}

الإجابة المراد مراجعتها:
{answer}

هل تحتوي الإجابة على ادعاءات غير مدعومة بالنصوص؟ أجب بـ:
- "موثوقة" إذا كانت كل المعلومات مدعومة
- "غير موثوقة: [اذكر الادعاء غير المدعوم]" إذا وجدت مشكلة"""