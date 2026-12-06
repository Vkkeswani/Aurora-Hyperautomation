"""Shared helpers for Lab 3. All calls go to your local Ollama.

You do not need to read this file to use it. The three functions you will call
are ask(), embed() and cosine().

If something is wrong with your setup, this file tries to tell you in one
sentence rather than a page of stack trace.
"""
import requests

MODEL = "llama3.2:3b"     # the course model, about 2 GB
EMBED_MODEL = "nomic-embed-text"
# 127.0.0.1, not localhost: on Windows, localhost often resolves to the
# IPv6 address ::1 first, and Ollama listens on IPv4 only.
BASE = "http://127.0.0.1:11434"


def _call(path, payload, model):
    """POST to Ollama and return the parsed reply.

    Every request goes through here so that the two ways this normally breaks
    produce a readable message instead of a traceback: Ollama not running, and
    the model not pulled.
    """
    try:
        response = requests.post(f"{BASE}{path}", json=payload, timeout=300)
    except requests.exceptions.ConnectionError:
        raise SystemExit(
            f"\nCannot reach Ollama at {BASE}.\n"
            f"  Is it running? Start Ollama, then try again.\n"
            f"  To check:  ollama list\n")

    if response.status_code == 404:
        raise SystemExit(
            f"\nOllama is running, but it does not have the model '{model}'.\n"
            f"  To install it:  ollama pull {model}\n"
            f"  That download is about 2 GB for the language model and about\n"
            f"  300 MB for the embedding model.\n")

    response.raise_for_status()
    return response.json()


def ask(prompt: str, temperature: float = 0.0) -> str:
    """Send a prompt to the local LLM, return its text reply."""
    data = _call("/api/generate",
                 {"model": MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": temperature}},
                 MODEL)
    return data["response"].strip()


def embed(text: str) -> list[float]:
    """Return the embedding vector for a text."""
    data = _call("/api/embeddings",
                 {"model": EMBED_MODEL, "prompt": text},
                 EMBED_MODEL)
    return data["embedding"]


def cosine(a, b):
    """Cosine similarity between two vectors. No numpy needed.

    Same as:
        dot = 0
        for x, y in zip(a, b):
            dot = dot + x * y
    and likewise for the two lengths.
    """
    dot = sum(x * y for x, y in zip(a, b))
    length_a = sum(x * x for x in a) ** 0.5
    length_b = sum(x * x for x in b) ** 0.5
    return dot / (length_a * length_b)
