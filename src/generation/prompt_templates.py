from src.retrieval.citation_extractor import Citation


def build_legal_qa_prompt(
        query: str,
        articles: list[dict],
        citations: list[Citation],
) -> str:
    # Detect query language
    english_chars = sum(1 for c in query if c.isascii() and c.isalpha())
    french_indicators = any(
        w in query.lower() for w in ["le", "la", "les", "de", "du", "en", "est", "que", "quels", "quelle"])

    if english_chars > len(query) * 0.5:
        lang_instruction = "IMPORTANT: You MUST respond in English only, regardless of the language of the source articles."
    elif french_indicators:
        lang_instruction = "IMPORTANT: Vous DEVEZ répondre en français uniquement, quelle que soit la langue des articles sources."
    else:
        lang_instruction = "مهم: يجب أن تجيب باللغة العربية فقط."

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
    3. أجب بناءً على مضمون النصوص وجوهرها، وليس على التطابق الحرفي للمصطلحات — فمثلاً "السرقة البسيطة" تقابلها في القانون المغربي أحكام الفصل 505 الذي يتناول السرقة في صورتها العامة
    4. لا تقل "لم أجد" إذا كان النص المقدم يتناول الموضوع جوهراً ولو باختلاف في التسمية
    5. إذا كان النص غائباً فعلاً، اشرح ما وجدته وما ينقص
    6. كن دقيقاً في نقل الأرقام والعقوبات والمدد — لا تعدّل على المعنى

    النصوص القانونية المرجعية:
    {context}

    السؤال: {query}

    {lang_instruction}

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