from __future__ import annotations

import requests
from config.settings import OLLAMA_BASE_URL


def chat(model: str, prompt: str) -> str:
    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }

    try:
        response = requests.post(url, json=payload, timeout=240)
    except requests.RequestException as e:
        raise RuntimeError(f"Could not connect to Ollama at {url}. Details: {e}") from e

    if not response.ok:
        try:
            error_msg = response.json().get("error", response.text)
        except Exception:
            error_msg = response.text
        raise RuntimeError(
            f"Ollama request failed with status {response.status_code}. "
            f"Model: {model}. Error: {error_msg}"
        )

    data = response.json()
    return data.get("response", "").strip()