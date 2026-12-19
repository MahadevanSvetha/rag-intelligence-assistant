def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        passage = f"""
Passage {index}
Source: {chunk["filename"]}
Page: {chunk["page_number"]}

{chunk["chunk_text"]}
"""

        context_parts.append(passage)

    context = "\n".join(context_parts)

    prompt = f"""
You are a document assistant.

Answer the user's question using only the information
provided in the document passages.

Instructions:
- Do not invent information.
- If the answer is not available, say so.
- Keep your answer clear and concise.
- Mention relevant source pages.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    return prompt