"""PDF pipeline: read -> clean -> chunk -> embed -> retrieve."""

import os
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pymupdf

import config
import llm


@dataclass
class Document:
    """An uploaded PDF set, ready for questions (the in-memory vector index)."""

    names: list      # PDF file names
    chunks: list     # [{"source", "page", "text"}, ...] in reading order
    vectors: object  # numpy matrix, one unit-length row per chunk
    pages: int


# ------------------------------------------
# 1. Reading and cleaning
# ------------------------------------------

def _shape(line):
    """Line with numbers masked, so 'Page 2' and 'Page 3' look the same."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _drop_repeated_lines(pages_lines):
    """Remove headers/footers: short lines that repeat on most pages."""
    total = len(pages_lines)

    if total < 3:
        return pages_lines

    counts = Counter()

    for lines in pages_lines:
        counts.update({_shape(line) for line in lines if line.strip()})

    repeated = {
        shape for shape, count in counts.items()
        if count >= max(3, 0.6 * total) and len(shape) < 100
    }

    return [
        [line for line in lines if _shape(line) not in repeated]
        for lines in pages_lines
    ]


def _join_lines(lines):
    """Join lines into flowing text and repair words split by a hyphen."""
    text = ""

    for line in (line.strip() for line in lines):
        if not line:
            continue

        if text.endswith("-") and line[0].islower():
            text = text[:-1] + line
        else:
            text += " " + line

    return re.sub(r"\s+", " ", text).strip()


def read_pdf(path):
    """Return [{"source", "page", "text"}] for every page that has text."""
    name = os.path.basename(path)

    with pymupdf.open(path) as pdf:
        pages_lines = [page.get_text("text").splitlines() for page in pdf]

    pages = []

    for number, lines in enumerate(_drop_repeated_lines(pages_lines), start=1):
        text = _join_lines(lines)

        if text:
            pages.append({"source": name, "page": number, "text": text})

    return pages


# ------------------------------------------
# 2. Chunking
# ------------------------------------------

def _sentences(text):
    """Split into sentences; break up any sentence longer than one chunk."""
    result = []

    for sentence in re.split(r"(?<=[.!?])\s+", text):
        words = sentence.split()

        for start in range(0, len(words), config.CHUNK_WORDS):
            result.append(" ".join(words[start:start + config.CHUNK_WORDS]))

    return result


def chunk_page(text):
    """Group whole sentences into chunks, repeating a few at each boundary."""
    chunks, current, count = [], [], 0

    for sentence in _sentences(text):
        size = len(sentence.split())

        if current and count + size > config.CHUNK_WORDS:
            chunks.append(" ".join(current))

            # carry the last few sentences over so ideas are not cut in half
            overlap, kept = [], 0

            for previous in reversed(current):
                kept += len(previous.split())

                if kept > config.CHUNK_OVERLAP:
                    break

                overlap.insert(0, previous)

            current, count = overlap, sum(len(s.split()) for s in overlap)

        current.append(sentence)
        count += size

    if current:
        chunks.append(" ".join(current))

    return chunks


# ------------------------------------------
# 3. Building the index (yields progress for the interface)
# ------------------------------------------

def build_index(paths):
    """Process PDFs step by step. Yields {"stage", "detail"} dicts.

    The last item is either stage "ready" (with "document") or "error".
    """
    yield {"stage": "reading", "detail": "Reading the text from your PDF..."}

    pages = []

    for path in paths:
        try:
            pages.extend(read_pdf(path))
        except Exception as error:
            print("PDF error:", repr(error), flush=True)
            yield {"stage": "error", "detail": (
                f"I couldn't open **{os.path.basename(path)}**. "
                "The file may be damaged or password protected."
            )}
            return

    if not pages:
        yield {"stage": "error", "detail": (
            "This PDF has no readable text. It may be a scanned PDF "
            "(images only), which needs OCR."
        )}
        return

    yield {"stage": "chunking", "detail": "Splitting the document into sections..."}

    chunks = [
        {"source": page["source"], "page": page["page"], "text": text}
        for page in pages
        for text in chunk_page(page["text"])
    ]

    if len(chunks) > config.MAX_CHUNKS:
        yield {"stage": "error", "detail": (
            f"This PDF is too large ({len(chunks)} sections). "
            "Please upload a smaller one."
        )}
        return

    parts = []

    for start in range(0, len(chunks), 16):
        done = min(start + 16, len(chunks))
        yield {"stage": "embedding", "detail": f"Creating embeddings ({done}/{len(chunks)})..."}

        try:
            parts.append(llm.embed([c["text"] for c in chunks[start:done]]))
        except Exception as error:
            yield {"stage": "error", "detail": llm.error_message(error)}
            return

    yield {"stage": "ready", "document": Document(
        names=list(dict.fromkeys(page["source"] for page in pages)),
        chunks=chunks,
        vectors=np.vstack(parts),
        pages=len(pages),
    )}


# ------------------------------------------
# 4. Retrieval
# ------------------------------------------

def select_context(document, query, broad=False):
    """Pick the chunks to send to the model. Returns (chunks, best_score).

    Specific questions get the TOP_K most similar chunks. Broad questions
    (overview, important questions...) get BROAD_TOP_K chunks: half the most
    similar ones plus chunks spread evenly through the whole document.
    """
    scores = document.vectors @ llm.embed([query], is_query=True)[0]
    ranked = [int(i) for i in np.argsort(-scores)]

    wanted = config.BROAD_TOP_K if broad else config.TOP_K
    wanted = min(wanted, len(ranked))

    chosen = set(ranked[: wanted // 2 if broad else wanted])

    if broad:
        spread = np.linspace(0, len(ranked) - 1, wanted - len(chosen)).astype(int)
        chosen.update(int(i) for i in spread)

        for index in ranked:  # top up if the spread overlapped
            if len(chosen) >= wanted:
                break
            chosen.add(index)

    selected = [
        {**document.chunks[i], "score": float(scores[i])} for i in sorted(chosen)
    ]

    return selected, float(scores.max())


def format_context(chunks):
    """Label every chunk with its source so the model can cite pages."""
    return "\n\n".join(
        f"[Source: {c['source']} | Page {c['page']}]\n{c['text']}" for c in chunks
    )
