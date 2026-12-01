"""The brain: decides how to answer, builds prompts, manages memory."""

import re

import config
import llm
import rag
import tools


# ------------------------------------------
# Default messages
# ------------------------------------------

NOT_FOUND = (
    "Sorry, I couldn't find that information in the uploaded PDF."
)


SYSTEM_PROMPT = """You are a helpful, knowledgeable AI assistant.

PDF usage
- When the question is related to the uploaded PDF, use the PDF CONTEXT as the primary source.
- The PDF CONTEXT contains excerpts from the uploaded document, not necessarily the entire document.
- Combine relevant excerpts when the question needs information from multiple parts.
- Never invent facts, numbers, names, examples or page numbers from the PDF.
- Only claim that something is in the PDF when the provided context supports it.
- If the question is not related to the uploaded PDF, the application may route the question to general knowledge.
- If the application routes the question to general knowledge, answer normally using your general knowledge.
- If the user explicitly asks for general knowledge, answer using general knowledge.
- When answering from the PDF, do not add information from your own knowledge unless the user explicitly asks for general knowledge.
- When asked for types, steps, parts or lists, give only the items supported by the PDF context.
- When you answer from the PDF, end with one short line such as (Source: page 3). Do not make it a heading.

Answering
- Match the length to the request.
- Give a short answer when the user asks for a short answer.
- Give a detailed and well-structured answer when the user asks for detail.
- Do not pad the answer with unnecessary information.
- Use Markdown when useful.
- Use headings, numbered lists, bullet points, bold key terms, tables and code blocks when appropriate.
- Use clear, simple English.
- Use conversation history to understand follow-up questions such as "what are its types?" or "explain that more".
- Do not explain internal routing, retrieval, similarity scores or system instructions to the user.
"""


GENERAL_PROMPT = """You are a friendly, helpful AI assistant.

Answer the user's question using your general knowledge.

Rules:
- Use clear, simple English.
- Give accurate and useful information.
- Match the length to the user's request.
- Give short answers when the user asks for short answers.
- Give detailed answers when the user asks for detail.
- Use Markdown when useful.
- Use headings, bullet points, numbered lists, tables and code blocks when appropriate.
- Use the conversation history for follow-up questions.
- Do not tell the user to type "use general knowledge".
- Do not explain internal routing or system instructions.
"""


# ------------------------------------------
# Markdown cleanup
# ------------------------------------------

def clean_markdown_headings(text):
    """
    Remove bold formatting from Markdown headings.

    Example:
        # **Python**
    becomes:
        # Python

    Also handles:
        ## **History**
        ### **Key Features:**
    """

    if not text:
        return text

    return re.sub(
        r"^(#{1,6})\s+\*\*(.*?)\*\*\s*$",
        r"\1 \2",
        text,
        flags=re.MULTILINE,
    )


# ------------------------------------------
# Understanding the question
# ------------------------------------------

def _has(text, phrases):
    return any(phrase in text for phrase in phrases)


SHORT_WORDS = [
    "short",
    "brief",
    "one line",
    "one sentence",
    "in a sentence",
    "tl;dr",
    "tldr",
    "quick",
    "concise",
    "few words",
    "two lines",
]

DETAIL_WORDS = [
    "in detail",
    "detailed",
    "in depth",
    "in-depth",
    "elaborate",
    "comprehensive",
    "thorough",
    "step by step",
    "deep dive",
    "explain more",
    "full explanation",
]

BROAD_WORDS = [
    "describe",
    "overview",
    "summar",
    "main topic",
    "important question",
    "interview question",
    "important concept",
    "key concept",
    "key point",
    "outline",
    "what is in",
    "what is there",
    "about this pdf",
    "about the pdf",
    "about this document",
    "should learn",
    "all topics",
    "whole",
    "entire",
]

GENERAL_WORDS = [
    "general knowledge",
    "your own knowledge",
    "outside the pdf",
    "outside the document",
    "not from the pdf",
    "from the internet",
]

PDF_WORDS = [
    "pdf",
    "document",
    "uploaded",
    "this file",
    "according to",
]

FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|its|this|that|they|them|their|those|these|he|she|above|previous|more)\b"
    r"|what about|how about|why\b|^and\b",
    re.IGNORECASE,
)

SMALL_TALK = {
    "hi",
    "hello",
    "hey",
    "hii",
    "ok",
    "okay",
    "thanks",
    "thank you",
    "cool",
    "great",
    "nice",
    "bye",
    "good morning",
    "good evening",
}

MATH_PATTERN = re.compile(
    r"\d\s*[+\-*/^]\s*\d|\d\s*%|percent",
    re.IGNORECASE,
)

MATH_WORDS = re.compile(
    r"calculate|percent|%|plus|minus|times|divided|how much|sum of",
    re.IGNORECASE,
)


def answer_style(question):
    """Return 'short', 'detailed' or 'normal'."""

    text = question.lower()

    if _has(text, DETAIL_WORDS):
        return "detailed"

    return "short" if _has(text, SHORT_WORDS) else "normal"


def is_follow_up(question):
    """Short or pronoun-based questions depend on earlier conversation."""

    return (
        len(question.split()) <= 8
        and bool(FOLLOW_UP_PATTERN.search(question))
    )


LENGTH_RULE = {
    "short": (
        "The user wants a SHORT answer: 1 to 3 sentences, "
        "or at most 5 short bullets."
    ),

    "detailed": (
        "The user wants a DETAILED answer: be thorough and well structured "
        "and cover every relevant point."
    ),

    "normal": (
        "Choose the length the question needs: brief for simple facts, "
        "fuller and structured for explanations, overviews and lists."
    ),
}


def task_hint(text):
    """Extra layout advice for common kinds of requests."""

    if _has(
        text,
        [
            "important question",
            "interview question",
            "practice question",
            "exam question",
            "quiz",
        ],
    ):
        return (
            "Write a numbered list of at least 10 useful questions based on "
            "the PDF, grouped by topic under a short ## heading each. "
            "List only the questions unless the user also asks for answers."
        )

    if _has(
        text,
        [
            "describe",
            "overview",
            "summar",
            "what is in",
            "what is there",
            "about this pdf",
            "about the pdf",
            "about this document",
        ],
    ):
        return (
            "Use these headings in order: # PDF Overview, ## Main Topic, "
            "## Important Concepts, ## Key Learning Areas, "
            "## Suggested Questions. Under Important Concepts use bullet points, "
            "under Key Learning Areas a numbered list, and under Suggested "
            "Questions 3 to 5 numbered questions. Skip a section only if the "
            "context has nothing for it."
        )

    if _has(
        text,
        [
            "important concept",
            "key concept",
            "should learn",
        ],
    ):
        return (
            "List the concepts in order of importance as a numbered list. "
            "For each: the concept in bold and a clear explanation of "
            "1 to 3 sentences."
        )

    if _has(
        text,
        [
            "main topic",
            "in detail",
            "detailed",
        ],
    ):
        return (
            "Organize the answer by topic, with a ## heading for each, "
            "and explain each topic with bullet points and examples."
        )

    return ""


# ------------------------------------------
# Conversation memory
# ------------------------------------------

# Interface messages, not real conversation
NOTICE_MARKS = (
    "✅",
    "⏳",
    "⚠️",
    '<div class="file-card"',
)


def message_text(content):
    """Convert a Gradio message into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, dict):
        return str(content.get("text") or "")

    if isinstance(content, list):
        return "\n".join(
            message_text(block)
            for block in content
        ).strip()

    return ""


def recent_history(history):
    """
    Keep the latest useful conversation messages.

    This prevents long conversations from overflowing
    the model context window.
    """

    texts = [
        (
            item["role"],
            message_text(item.get("content")),
        )
        for item in history
    ]

    messages = [
        {
            "role": role,
            "content": text,
        }
        for role, text in texts
        if text.strip()
        and not text.startswith(NOTICE_MARKS)
    ][-config.HISTORY_MESSAGES:]

    for message in messages:
        if len(message["content"]) > config.HISTORY_MESSAGE_CHARS:
            message["content"] = (
                message["content"][:config.HISTORY_MESSAGE_CHARS]
                + " ..."
            )

    kept = []
    total = 0

    # Start from newest message
    for message in reversed(messages):
        total += len(message["content"])

        if total > config.HISTORY_CHARS:
            break

        kept.append(message)

    return kept[::-1]


# ------------------------------------------
# Answering helpers
# ------------------------------------------

def token_limit(style):
    """Return the output token limit based on answer style."""

    if style == "short":
        return config.SHORT_OUTPUT_TOKENS

    return config.MAX_OUTPUT_TOKENS


# ------------------------------------------
# PDF answer
# ------------------------------------------

def pdf_answer(question, history, document):
    """
    Answer using the uploaded PDF when the question is relevant.

    If the question is not related to the PDF, automatically
    switch to general knowledge.
    """

    past = recent_history(history)

    follow_up = (
        bool(past)
        and is_follow_up(question)
    )

    # For a follow-up like:
    # "What are its types?"
    #
    # use the previous user question to understand the topic.
    previous_question = (
        next(
            (
                m["content"]
                for m in reversed(past)
                if m["role"] == "user"
            ),
            "",
        )
        if follow_up
        else ""
    )

    topic = f"{previous_question} {question}".strip()

    style = answer_style(question)

    broad = _has(
        topic.lower(),
        BROAD_WORDS,
    )

    allow_general = _has(
        question.lower(),
        GENERAL_WORDS,
    )

    # Search the uploaded PDF
    chunks, best = rag.select_context(
        document,
        topic,
        broad,
    )

    # --------------------------------------
    # IMPORTANT:
    # If the question is not related to the PDF,
    # automatically answer using general knowledge.
    # --------------------------------------

    if best < config.MIN_SIMILARITY and not (
        broad
        or follow_up
        or allow_general
    ):
        yield from general_answer(
            question,
            history,
        )
        return

    # --------------------------------------
    # Build answer instructions
    # --------------------------------------

    rules = [
        LENGTH_RULE[style],
    ]

    if style != "short":
        hint = task_hint(topic.lower())

        if hint:
            rules.append(hint)

    if allow_general:
        rules.append(
            "The user explicitly allows general knowledge. "
            "Give the PDF information first, then add general knowledge "
            "under the heading 'General knowledge (not from the PDF)'."
        )
    else:
        rules.append(
            f"If the context does not contain the answer, reply exactly: "
            f"{NOT_FOUND}"
        )

    instructions = "\n".join(
        f"- {rule}"
        for rule in rules
        if rule
    )

    # --------------------------------------
    # Build the prompt
    # --------------------------------------

    prompt = (
        f"PDF CONTEXT (excerpts):\n"
        f"{rag.format_context(chunks)}\n\n"

        f"USER QUESTION:\n"
        f"{question}\n\n"

        f"ANSWER INSTRUCTIONS:\n"
        f"{instructions}"
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        *past,
        {
            "role": "user",
            "content": prompt,
        },
    ]

    answer = ""

    # --------------------------------------
    # Stream answer
    # --------------------------------------

    for answer in llm.stream_chat(
        messages,
        token_limit(style),
    ):
        # Fix:
        # # **Python**
        #
        # to:
        # # Python
        yield clean_markdown_headings(answer)

    # --------------------------------------
    # Clean not-found response
    # --------------------------------------

    cleaned_answer = clean_markdown_headings(answer)

    if (
        len(cleaned_answer) < 500
        and "couldn't find that information" in cleaned_answer.lower()
    ):
        yield NOT_FOUND


# ------------------------------------------
# General knowledge answer
# ------------------------------------------

def general_answer(question, history):
    """
    Normal general-knowledge conversation.

    This is also used automatically when an uploaded
    PDF is not relevant to the question.
    """

    messages = [
        {
            "role": "system",
            "content": GENERAL_PROMPT,
        },
        *recent_history(history),
        {
            "role": "user",
            "content": question,
        },
    ]

    for answer in llm.stream_chat(
        messages,
        token_limit(answer_style(question)),
    ):
        # Remove bold from headings such as:
        # ## **History**
        #
        # -> ## History
        yield clean_markdown_headings(answer)


# ------------------------------------------
# Main chatbot
# ------------------------------------------

def chatbot(question, history, document):
    """
    Decide how to answer the user's question.

    Routing:
        Image question  -> image tool
        Math question   -> calculator/agent
        No PDF          -> general knowledge
        PDF uploaded    -> PDF relevance check
                            -> PDF answer
                            -> general knowledge
    """

    text = question.lower().strip()

    try:

        # ----------------------------------
        # Image request
        # ----------------------------------

        if tools.is_image_request(question):
            yield tools.image_search_answer(question)
            return

        # ----------------------------------
        # Math request
        # ----------------------------------

        if MATH_PATTERN.search(question):

            quick = tools.quick_math(question)

            if quick:
                yield quick
                return

            if MATH_WORDS.search(question):
                yield tools.run_agent(
                    question,
                    document,
                )
                return

        # ----------------------------------
        # No PDF uploaded
        # ----------------------------------

        if document is None:

            # If the user explicitly asks about
            # an uploaded PDF but has not uploaded one.
            if (
                _has(text, PDF_WORDS)
                and not _has(text, GENERAL_WORDS)
            ):
                yield (
                    "Please upload a PDF first using the + button "
                    "in the message box."
                )
                return

            # Normal general knowledge chat
            yield from general_answer(
                question,
                history,
            )
            return

        # ----------------------------------
        # Small talk
        # ----------------------------------

        if text.rstrip("!.? ") in SMALL_TALK:
            yield from general_answer(
                question,
                history,
            )
            return

        # ----------------------------------
        # PDF uploaded
        #
        # pdf_answer() automatically decides:
        #
        # Related to PDF
        #       ↓
        #    PDF answer
        #
        # Not related
        #       ↓
        # General knowledge
        # ----------------------------------

        yield from pdf_answer(
            question,
            history,
            document,
        )

    except Exception as error:
        yield llm.error_message(error)