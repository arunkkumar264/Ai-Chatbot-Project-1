"""All settings in one place. Change them in the .env file, not in the code."""

import os

from dotenv import load_dotenv

load_dotenv()


def _number(name, default, cast=int):
    """Read a number from the environment, falling back to the default."""
    try:
        return cast(os.environ.get(name, default))
    except ValueError:
        return default


# --- Ollama (local, no API key) ---
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.environ.get("MODEL_NAME", "llama3.2:3b")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_TIMEOUT = _number("OLLAMA_TIMEOUT", 300)      # seconds
KEEP_ALIVE = os.environ.get("KEEP_ALIVE", "30m")     # keep models in memory

# --- Model limits ---
NUM_CTX = _number("NUM_CTX", 8192)                   # context window (tokens)
MAX_OUTPUT_TOKENS = _number("MAX_OUTPUT_TOKENS", 1500)  # ceiling for long answers
SHORT_OUTPUT_TOKENS = _number("SHORT_OUTPUT_TOKENS", 250)  # when user wants it short
TEMPERATURE = _number("TEMPERATURE", 0.1, float)    # low = sticks to the PDF

# --- PDF chunking and retrieval ---
CHUNK_WORDS = _number("CHUNK_WORDS", 200)            # words per chunk
CHUNK_OVERLAP = _number("CHUNK_OVERLAP", 40)         # words shared by neighbours
MAX_CHUNKS = _number("MAX_CHUNKS", 1500)             # protects against huge PDFs
TOP_K = _number("TOP_K", 5)                          # chunks for a specific question
BROAD_TOP_K = _number("BROAD_TOP_K", 10)             # chunks for overview questions
MIN_SIMILARITY = _number("MIN_SIMILARITY", 0.5, float)  # below = not in the PDF

# --- Conversation memory ---
HISTORY_MESSAGES = _number("HISTORY_MESSAGES", 8)    # recent messages kept
HISTORY_CHARS = _number("HISTORY_CHARS", 5000)       # total history size limit
HISTORY_MESSAGE_CHARS = _number("HISTORY_MESSAGE_CHARS", 1200)  # per message

# --- Web app ---
PORT = _number("PORT", 7860)
