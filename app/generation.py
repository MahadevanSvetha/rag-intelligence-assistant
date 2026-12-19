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
            "think": False
        },
        timeout=120.0
    )

    response.raise_for_status()

    data = response.json()

    return data["response"].strip()