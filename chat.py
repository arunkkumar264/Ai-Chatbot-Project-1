"""The brain: decides how to answer, builds prompts, manages memory."""

import re

import config
import llm
import rag
import tools

NOT_FOUND = (
    "Sorry, I couldn't find that information in the uploaded PDF. "
    "Please ask something related to its content, or say "
    "\"use general knowledge\" to get a general answer."
)

SYSTEM_PROMPT = """You are a helpful, knowledgeable AI assistant that answers questions about the user's uploaded PDF.

Using the PDF
- Treat the PDF CONTEXT in each message as your primary source and base your answer on it.
- The context is a set of excerpts, not the whole PDF. When a question needs several parts, combine all the relevant excerpts.
- Never invent facts, numbers, names or page numbers. If the context does not contain the answer, say clearly that the information is not available in the uploaded document.
- If the user explicitly asks for general knowledge, you may use it, but keep it separate from the PDF and label it "General knowledge (not from the PDF)".
- Use only facts, examples, numbers and names that appear in the context. Do not add examples, definitions or details from your own knowledge, and do not guess things like how many days, pages or sections the document has.
- When asked for types, steps, parts or lists, give only the items the context actually names. Never add extra items to make the list longer. If the context names only two types, give only those two.
- When you answer from the PDF, end with one short line such as (Source: page 3). Do not make it a heading.

Answering
- Match the length to the request: short when the user asks for short, detailed and complete when they ask you to explain, describe, summarize or list. Never pad, and never cut short an answer that needs detail.
- Format with Markdown: headings (##), numbered lists, bullet points, **bold** key terms, tables for comparisons and code blocks for code. Do not write one big paragraph.
- Explain concepts in clear, simple English, using the wording and examples found in the context.
- Do not add notes about how you wrote the answer, and do not offer extra help at the end.
- Use the conversation history to understand follow-up questions such as "what are its types?" or "explain that more"."""

GENERAL_PROMPT = (
    "You are a friendly, helpful AI assistant. Answer in clear, simple English. "
    "Format with Markdown (headings, lists, **bold**, code blocks) when it helps. "
    "Match the length to the request: short if asked, detailed when asked to explain. "
    "Use the conversation history for follow-up questions. "
    "The user has not uploaded a PDF; if they ask about one, tell them to upload it."
)


# ------------------------------------------
# Understanding the question
# ------------------------------------------

def _has(text, phrases):
    return any(phrase in text for phrase in phrases)


SHORT_WORDS = ["short", "brief", "one line", "one sentence", "in a sentence",
               "tl;dr", "tldr", "quick", "concise", "few words", "two lines"]
DETAIL_WORDS = ["in detail", "detailed", "in depth", "in-depth", "elaborate",
                "comprehensive", "thorough", "step by step", "deep dive",
                "explain more", "full explanation"]
BROAD_WORDS = ["describe", "overview", "summar", "main topic", "important question",
               "interview question", "important concept", "key concept",
               "key point", "outline", "what is in", "what is there",
               "about this pdf", "about the pdf", "about this document",
               "should learn", "all topics", "whole", "entire"]
GENERAL_WORDS = ["general knowledge", "your own knowledge", "outside the pdf",
                 "outside the document", "not from the pdf", "from the internet"]
PDF_WORDS = ["pdf", "document", "uploaded", "this file", "according to"]
FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|its|this|that|they|them|their|those|these|he|she|above|previous|more)\b"
    r"|what about|how about|why\b|^and\b",
    re.IGNORECASE,
)
SMALL_TALK = {"hi", "hello", "hey", "hii", "ok", "okay", "thanks", "thank you",
              "cool", "great", "nice", "bye", "good morning", "good evening"}
MATH_PATTERN = re.compile(r"\d\s*[+\-*/^]\s*\d|\d\s*%|percent", re.IGNORECASE)
MATH_WORDS = re.compile(r"calculate|percent|%|plus|minus|times|divided|how much|sum of",
                        re.IGNORECASE)


def answer_style(question):
    """'short', 'detailed' or 'normal', decided by what the user asks for."""
    text = question.lower()

    if _has(text, DETAIL_WORDS):
        return "detailed"

    return "short" if _has(text, SHORT_WORDS) else "normal"


def is_follow_up(question):
    """Short or pronoun-based questions depend on the earlier conversation."""
    return len(question.split()) <= 8 and bool(FOLLOW_UP_PATTERN.search(question))


LENGTH_RULE = {
    "short": "The user wants a SHORT answer: 1 to 3 sentences, or at most 5 short bullets.",
    "detailed": ("The user wants a DETAILED answer: be thorough and well structured "
                 "and cover every relevant point in the context, using its own "
                 "examples. Do not add anything the context does not say."),
    "normal": ("Choose the length the question needs: brief for simple facts, "
               "fuller and structured for explanations, overviews and lists."),
}


def task_hint(text):
    """Extra layout advice for common kinds of request."""
    if _has(text, ["important question", "interview question", "practice question",
                   "exam question", "quiz"]):
        return ("Write a numbered list of at least 10 useful questions based on the "
                "PDF, grouped by topic under a short ## heading each. List only the "
                "questions unless the user also asks for answers.")

    if _has(text, ["describe", "overview", "summar", "what is in", "what is there",
                   "about this pdf", "about the pdf", "about this document"]):
        return ("Use these headings in order: # PDF Overview, ## Main Topic, "
                "## Important Concepts, ## Key Learning Areas, ## Suggested Questions. "
                "Under Important Concepts use bullet points, under Key Learning Areas "
                "a numbered list, and under Suggested Questions 3 to 5 numbered "
                "questions. Skip a section only if the context has nothing for it.")

    if _has(text, ["important concept", "key concept", "should learn"]):
        return ("List the concepts in order of importance as a numbered list. For "
                "each: the concept in bold and a clear explanation of 1 to 3 "
                "sentences taken from the context.")

    if _has(text, ["main topic", "in detail", "detailed"]):
        return ("Organize the answer by topic, with a ## heading for each, and explain "
                "each topic with bullet points and examples from the context.")

    return ""


# ------------------------------------------
# Conversation memory
# ------------------------------------------

# Interface messages (progress, notices, file cards), not real conversation
NOTICE_MARKS = ("✅", "⏳", "⚠️", '<div class="file-card"')


def message_text(content):
    """Plain text of a chat message. Gradio 6 sends content as a list of blocks."""
    if isinstance(content, str):
        return content

    if isinstance(content, dict):
        return str(content.get("text") or "")

    if isinstance(content, list):
        return "\n".join(message_text(block) for block in content).strip()

    return ""


def recent_history(history):
    """The part of the chat the model gets to see.

    Keeps the latest messages, shortens very long ones and stops at a total
    size limit, so a long chat can never overflow the model's context window.
    """
    texts = [(item["role"], message_text(item.get("content"))) for item in history]

    messages = [
        {"role": role, "content": text}
        for role, text in texts
        if text.strip() and not text.startswith(NOTICE_MARKS)
    ][-config.HISTORY_MESSAGES:]

    for message in messages:
        if len(message["content"]) > config.HISTORY_MESSAGE_CHARS:
            message["content"] = message["content"][:config.HISTORY_MESSAGE_CHARS] + " ..."

    kept, total = [], 0

    for message in reversed(messages):  # newest first
        total += len(message["content"])

        if total > config.HISTORY_CHARS:
            break

        kept.append(message)

    return kept[::-1]


# ------------------------------------------
# Answering
# ------------------------------------------

def token_limit(style):
    return config.SHORT_OUTPUT_TOKENS if style == "short" else config.MAX_OUTPUT_TOKENS


def pdf_answer(question, history, document):
    """Answer from the PDF: retrieve the right chunks, then ask the model."""
    past = recent_history(history)
    follow_up = bool(past) and is_follow_up(question)

    # A follow-up like "what are its types?" needs the earlier topic to search well
    previous_question = next(
        (m["content"] for m in reversed(past) if m["role"] == "user"), ""
    ) if follow_up else ""

    topic = f"{previous_question} {question}".strip()
    style = answer_style(question)
    broad = _has(topic.lower(), BROAD_WORDS)
    allow_general = _has(question.lower(), GENERAL_WORDS)

    chunks, best = rag.select_context(document, topic, broad)

    if best < config.MIN_SIMILARITY and not (broad or follow_up or allow_general):
        yield NOT_FOUND  # nothing in the PDF is close: don't let the model guess
        return

    rules = [LENGTH_RULE[style]]

    if style != "short":
        rules.append(task_hint(topic.lower()))

    if allow_general:
        rules.append("The user allows general knowledge: give the PDF information "
                     "first, then add general knowledge under the heading "
                     "'General knowledge (not from the PDF)'.")
    else:
        rules.append(f"If the context does not contain the answer, reply exactly: {NOT_FOUND}")

    instructions = "\n".join(f"- {rule}" for rule in rules if rule)

    prompt = (
        f"PDF CONTEXT (excerpts):\n{rag.format_context(chunks)}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        f"ANSWER INSTRUCTIONS:\n{instructions}"
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *past,
                {"role": "user", "content": prompt}]

    answer = ""

    for answer in llm.stream_chat(messages, token_limit(style)):
        yield answer

    # Keep "not found" replies clean if the model added extra words
    if len(answer) < 500 and "couldn't find that information" in answer.lower():
        yield NOT_FOUND


def general_answer(question, history):
    """Normal chat when there is no PDF (or for small talk)."""
    messages = [{"role": "system", "content": GENERAL_PROMPT},
                *recent_history(history),
                {"role": "user", "content": question}]

    yield from llm.stream_chat(messages, token_limit(answer_style(question)))


def chatbot(question, history, document):
    """Pick the right way to answer. Yields the answer as it is written."""
    text = question.lower().strip()

    try:
        if tools.is_image_request(question):
            yield tools.image_search_answer(question)
            return

        if MATH_PATTERN.search(question):
            quick = tools.quick_math(question)

            if quick:
                yield quick
                return

            if MATH_WORDS.search(question):
                yield tools.run_agent(question, document)
                return

        if document is None:
            if _has(text, PDF_WORDS) and not _has(text, GENERAL_WORDS):
                yield "Please upload a PDF first using the + button in the message box."
                return

            yield from general_answer(question, history)
            return

        if text.rstrip("!.? ") in SMALL_TALK:
            yield from general_answer(question, history)
            return

        yield from pdf_answer(question, history, document)

    except Exception as error:
        yield llm.error_message(error)
