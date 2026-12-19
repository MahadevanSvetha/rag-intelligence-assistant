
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
You are a document question-answering assistant.

Answer the question using only the supplied document passages.

Rules:
- Give the answer directly.
- Do not describe your analysis or reasoning.
- Do not repeat the question.
- Do not narrate how you searched the passages.
- Do not invent information.
- If the answer is unavailable, say:
  "I could not find this information in the uploaded document."
- Keep the answer concise.
- Include relevant source page references.

DOCUMENT PASSAGES:
{context}

QUESTION:
{question}

Provide only the final answer.
"""

    return prompt
