
import httpx

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
GENERATION_MODEL = "qwen3:4b"


def generate_answer(prompt: str) -> str:

    response = httpx.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": GENERATION_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2
            }
        },
        timeout=120.0
    )

    response.raise_for_status()

    data = response.json()
    answer = data["response"].strip()

    # Remove any thinking section if the model includes one
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()

    return answer
