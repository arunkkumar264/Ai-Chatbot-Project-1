"""Everything that talks to Ollama: chat, embeddings, health check, errors."""

import httpx
import numpy as np
import ollama

import config

client = ollama.Client(host=config.OLLAMA_HOST, timeout=config.OLLAMA_TIMEOUT)


def _full_name(name):
    """Ollama lists 'nomic-embed-text' as 'nomic-embed-text:latest'."""
    return name if ":" in name else f"{name}:latest"


def check_ollama():
    """Return None if Ollama and both models are ready, else a friendly message."""
    try:
        installed = {_full_name(model.model) for model in client.list().models}
    except Exception:
        return (
            "Ollama is not running. Please start the Ollama app "
            f"(expected at {config.OLLAMA_HOST}) and try again."
        )

    missing = [
        name for name in (config.MODEL_NAME, config.EMBEDDING_MODEL)
        if _full_name(name) not in installed
    ]

    if missing:
        commands = " and ".join(f"`ollama pull {name}`" for name in missing)
        return f"Missing model. Please run {commands} in a terminal."

    return None


def error_message(error):
    """Turn any exception into a friendly message (details go to the console)."""
    print("ERROR:", repr(error), flush=True)

    if isinstance(error, ollama.ResponseError) and error.status_code == 404:
        return f"The model was not found. Run `ollama pull {config.MODEL_NAME}`."

    if isinstance(error, (ConnectionError, httpx.ConnectError)):
        return "I can't reach Ollama. Please start the Ollama app and try again."

    if isinstance(error, httpx.TimeoutException):
        return "The model took too long to respond. Please try a shorter question."

    return "Something went wrong. Please try again."


def embed(texts, is_query=False):
    """Turn texts into unit-length vectors, so a dot product is cosine similarity."""
    # nomic-embed-text works best when told whether text is a query or a document
    prefix = "search_query: " if is_query else "search_document: "
    vectors = []

    for start in range(0, len(texts), 16):
        batch = [prefix + text for text in texts[start:start + 16]]
        result = client.embed(
            model=config.EMBEDDING_MODEL, input=batch, keep_alive=config.KEEP_ALIVE
        )
        vectors.extend(result.embeddings)

    matrix = np.array(vectors, dtype=np.float32)
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)

    return matrix / np.where(lengths == 0, 1, lengths)


def chat(messages, max_tokens, tools=None):
    """One complete (non-streaming) model call."""
    return client.chat(
        model=config.MODEL_NAME,
        messages=messages,
        tools=tools,
        options={
            "num_ctx": config.NUM_CTX,
            "num_predict": max_tokens,
            "temperature": config.TEMPERATURE,
        },
        keep_alive=config.KEEP_ALIVE,
    ).message


def stream_chat(messages, max_tokens):
    """Yield the growing answer so the interface can show it word by word."""
    answer = ""

    stream = client.chat(
        model=config.MODEL_NAME,
        messages=messages,
        stream=True,
        options={
            "num_ctx": config.NUM_CTX,
            "num_predict": max_tokens,
            "temperature": config.TEMPERATURE,
        },
        keep_alive=config.KEEP_ALIVE,
    )

    try:
        for part in stream:
            answer += part.message.content or ""
            yield answer
    finally:
        # When the user presses Stop this runs, closing the connection so
        # Ollama stops generating instead of wasting CPU on an unwanted answer.
        stream.close()


def warm_up():
    """Load both models into memory so the first question is not slow."""
    try:
        chat([{"role": "user", "content": "hi"}], max_tokens=1)
        embed(["warm up"])
        print("Models are ready.", flush=True)
    except Exception as error:
        print("Warm-up skipped:", repr(error), flush=True)
