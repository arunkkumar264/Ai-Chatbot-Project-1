"""Extra abilities: image search, calculator, and the tool-calling agent."""

import ast
import json
import operator
import re
import urllib.parse
import urllib.request

import config
import llm
import rag

NOT_FOUND_IN_PDF = "Nothing relevant to this question was found in the uploaded PDF."


# ------------------------------------------
# Image search (Wikimedia Commons, no key needed)
# ------------------------------------------

IMAGE_WORDS = r"(?:images?|pictures?|photos?)"


def is_image_request(message):
    text = message.lower().strip()

    asks_to_show = re.search(
        rf"\b(show|find|search|display|get)\b.*\b{IMAGE_WORDS}\b", text
    )
    short_topic = re.search(rf"\b{IMAGE_WORDS}$", text) and len(text.split()) <= 4

    return bool(asks_to_show or short_topic)


def _image_topic(message):
    text = message.lower().strip().rstrip("?.! ")

    text = re.sub(
        rf"^(show|find|search|display|get)\s+(me\s+)?(some\s+)?"
        rf"({IMAGE_WORDS})?\s*(of|for)?\s*",
        "",
        text,
    )

    return re.sub(rf"\s*\b{IMAGE_WORDS}$", "", text).strip() or message


def _search_images(topic):
    params = urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": topic,
        "gsrnamespace": 6, "gsrlimit": 6, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 500, "format": "json",
    })

    request = urllib.request.Request(
        f"https://commons.wikimedia.org/w/api.php?{params}",
        headers={"User-Agent": "PDFChatbot/1.0"},
    )

    with urllib.request.urlopen(request, timeout=20) as response:
        data = json.loads(response.read().decode("utf-8"))

    results = []

    for page in data.get("query", {}).get("pages", {}).values():
        info = (page.get("imageinfo") or [None])[0]

        if not info:
            continue

        meta = info.get("extmetadata", {})
        results.append({
            "title": page.get("title", "Untitled"),
            "image_url": info.get("thumburl", info.get("url")),
            "source_url": info.get("descriptionurl", ""),
            "license": meta.get("LicenseShortName", {}).get("value", "Not specified"),
            "artist": meta.get("Artist", {}).get("value", "Unknown author"),
        })

    return results


def image_search_answer(message):
    """Return Markdown with pictures for 'show me images of ...'."""
    topic = _image_topic(message)

    try:
        results = _search_images(topic)
    except Exception as error:
        print("Image search error:", repr(error), flush=True)
        return "I couldn't reach the image search service. Please try again later."

    if not results:
        return f"Sorry, I couldn't find images for **{topic}**."

    answer = f"## Images of {topic.title()}\n\n"

    for item in results:
        answer += (
            f"![{item['title']}]({item['image_url']})\n\n"
            f"**{item['title']}**  \n"
            f"Artist: {item['artist']}  \n"
            f"License: {item['license']}  \n"
            f"[View original image]({item['source_url']})\n\n---\n\n"
        )

    return answer


# ------------------------------------------
# Calculator (safe: it never uses eval)
# ------------------------------------------

OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
}


def calculator(expression):
    """Evaluate a maths expression by walking its syntax tree."""

    def calculate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = calculate(node.left), calculate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")

            return OPERATORS[type(node.op)](left, right)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = calculate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value

        raise ValueError("Invalid mathematical expression")

    try:
        return str(calculate(ast.parse(expression, mode="eval").body))
    except Exception:
        return "Unable to calculate. Please provide a valid mathematical expression."


def quick_math(text):
    """Answer simple sums ('15% of 2480', '125 * 8 + 50') without the model.

    Returns None when the question needs the agent instead.
    """
    cleaned = text.lower().strip().rstrip("?.! ")

    for filler in ["what is", "what's", "calculate", "compute", "solve"]:
        cleaned = cleaned.replace(filler, "")

    cleaned = re.sub(
        r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)",
        r"(\1 / 100 * \2)",
        cleaned.replace(",", ""),
    ).strip()

    if not re.fullmatch(r"[\d\s+\-*/().%]+", cleaned):
        return None

    result = calculator(cleaned)

    if result.startswith("Unable"):
        return None

    number = float(result)
    result = str(int(number)) if number.is_integer() else f"{number:g}"

    return f"The answer is **{result}**."


# ------------------------------------------
# Agent: the model picks tools, we run them, it answers (max 5 steps)
# ------------------------------------------

AGENT_PROMPT = (
    "You are a reliable assistant with two tools. "
    "Use calculator for any maths. "
    "Use search_notes for questions about the uploaded PDF and answer only "
    "from what it returns. "
    "If search_notes finds nothing relevant, say the PDF does not contain it. "
    "Keep exact numbers and names. If no tool is needed, answer normally."
)

AGENT_TOOLS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Calculate maths expressions: add, subtract, multiply, divide, percentages.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {
                "type": "string", "description": "Expression such as 15 * 2480 / 100"}},
            "required": ["expression"],
        },
    }},
    {"type": "function", "function": {
        "name": "search_notes",
        "description": "Search the uploaded PDF and return the text relevant to a question.",
        "parameters": {
            "type": "object",
            "properties": {"query": {
                "type": "string", "description": "Question or topic to look up in the PDF"}},
            "required": ["query"],
        },
    }},
]


def search_notes(query, document):
    """Agent tool: the PDF text most relevant to the query."""
    if document is None:
        return "No PDF is uploaded. Ask the user to upload a PDF first."

    chunks, best = rag.select_context(document, query)

    if best < config.MIN_SIMILARITY:
        return NOT_FOUND_IN_PDF

    return rag.format_context(chunks)


def _run_tool(name, args, document):
    try:
        if name == "calculator":
            return calculator(args["expression"])

        if name == "search_notes":
            return search_notes(args["query"], document)

        return "Unknown tool."

    except Exception as error:
        return f"Tool error: {error}"


def _text_tool_call(text):
    """Small models sometimes print a tool call as text; recover it."""
    match = re.search(r'"name"\s*:\s*"(calculator|search_notes)"', text or "")

    if not match:
        return None

    name = match.group(1)
    key = "expression" if name == "calculator" else "query"
    value = re.search(rf'"{key}"\s*:\s*"([^"]+)"', text)

    return (name, {key: value.group(1)}) if value else None


def run_agent(question, document, max_steps=5):
    """Run the think -> act -> observe loop and return the final answer."""
    messages = [
        {"role": "system", "content": AGENT_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(max_steps):
        reply = llm.chat(messages, max_tokens=500, tools=AGENT_TOOLS)

        if reply.tool_calls:
            messages.append(reply)
            results = []

            for call in reply.tool_calls:
                result = str(_run_tool(
                    call.function.name, call.function.arguments, document
                ))
                results.append((call.function.name, result))
                messages.append({
                    "role": "tool",
                    "tool_name": call.function.name,
                    "content": result,
                })

            # The small model often garbles numbers when rephrasing, so a
            # calculator-only step is answered with the exact computed value.
            if all(name == "calculator" for name, _ in results):
                value = results[-1][1]

                if not value.startswith("Unable"):
                    try:
                        number = float(value)
                        value = str(int(number)) if number.is_integer() else f"{number:g}"
                    except ValueError:
                        pass

                    return f"The answer is **{value}**."
            continue

        printed = _text_tool_call(reply.content)

        if not printed:
            return reply.content or "I couldn't work out an answer."

        name, args = printed
        messages.append({"role": "assistant", "content": reply.content})
        messages.append({"role": "user", "content": (
            f"Tool result from {name}: {_run_tool(name, args, document)}\n"
            "Now answer my original question in plain English."
        )})

    return "I reached the maximum of 5 steps. Please try a simpler question."
