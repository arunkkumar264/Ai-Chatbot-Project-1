
"""PDF Chatbot: the web interface. Run with `python app.py`."""

import html
import os
import threading

import gradio as gr

import chat
import llm
import rag
import config

CSS = """
footer { display: none !important; }

body, .gradio-container {
    background: radial-gradient(1200px 600px at 60% -10%, #1b1436 0%, #0b0b14 55%) fixed !important;
}
.gradio-container { max-width: 100% !important; padding-right: 0 !important; }
.gradio-container .main.fillable { padding-right: 0 !important; }
/* content column: grows with the browser, never too wide to read */
#main { --col: clamp(560px, 62vw, 980px); width: 100%; padding: 1vh 0 0; }
#welcome, #main > .form, #chat-window .message-wrap {
    width: 100%; max-width: var(--col); margin-left: auto !important; margin-right: auto !important;
    padding-left: 10px; padding-right: 10px; box-sizing: border-box;
}
#main > .form { background: transparent !important; border: none !important; box-shadow: none !important; }
/* the conversation spans the whole area, so its slim scrollbar sits at the window's right edge */
#chat-window .bubble-wrap::-webkit-scrollbar { width: 8px; }
#chat-window .bubble-wrap::-webkit-scrollbar-track { background: transparent; }
#chat-window .bubble-wrap::-webkit-scrollbar-thumb { background: #4a5568; border-radius: 8px; }
#chat-window .bubble-wrap::-webkit-scrollbar-thumb:hover { background: #6b7280; }
@supports not selector(::-webkit-scrollbar) {
    #chat-window .bubble-wrap { scrollbar-width: thin; scrollbar-color: #4a5568 transparent; }
}
/* the conversation fills whatever height the browser has, so the message box sits at the bottom */
#chat-window { height: calc(100dvh - 135px) !important; min-height: 260px; }

/* ---------- Sidebar ---------- */
.sidebar { background: #0d0d17 !important; border-right: 1px solid rgba(255,255,255,.07) !important; }
#brand h2 { margin: 0 0 6px; font-size: 22px; font-weight: 700; color: #c4b5fd; }
#brand p { margin: 0; font-size: 13px; color: #8b8ba3; }
.side-title { margin: 14px 0 2px; font-size: 16px; font-weight: 600; color: #f1f1f7; }
#new-chat {
    background: linear-gradient(90deg, #7c3aed, #8b5cf6) !important; color: #fff !important;
    border: none !important; border-radius: 10px !important; font-weight: 600;
}
#new-chat:hover { filter: brightness(1.12); }
#status { margin: 0; font-size: 13px; line-height: 1.6; color: #8b8ba3; }
#status p { color: #8b8ba3; }
#remove-pdf { border-radius: 10px !important; }
.stats { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.stats span { display: block; font-size: 13px; color: #c9c9d6; }
.stats b { font-size: 26px; font-weight: 500; color: #fff; }
.model-info { font-size: 13px; color: #8b8ba3; line-height: 1.6; }
.model-info code { color: #c4b5fd; background: rgba(139,92,246,.14); padding: 2px 6px; border-radius: 6px; }

/* ---------- Welcome screen ---------- */
#hero { text-align: center; margin: clamp(8px, 4vh, 48px) 0 clamp(14px, 3vh, 28px); }
#hero h1 {
    margin: 0 0 8px; font-size: clamp(24px, 2.6vw, 38px); font-weight: 700;
    background: linear-gradient(90deg, #c4b5fd, #8b5cf6); -webkit-background-clip: text;
    background-clip: text; color: transparent;
}
#hero p { margin: 0; color: #9d9db5; font-size: 15px; }
.cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.card {
    padding: 16px; min-height: clamp(84px, 14vh, 128px); border-radius: 16px;
    background: rgba(255,255,255,.03); border: 1px solid rgba(255,255,255,.09);
    transition: border-color .2s, background .2s;
}
.card:hover { border-color: rgba(139,92,246,.55); background: rgba(139,92,246,.07); }
.card .emoji { font-size: 18px; }
.card h4 { margin: 10px 0 6px; font-size: 15px; font-weight: 600; color: #fff; }
.card p { margin: 0; font-size: 13px; line-height: 1.7; color: #8b8ba3; }

.chips { display: grid !important; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 14px 0 18px; }
#welcome .html-container { padding: 0 !important; }
.chip {
    justify-self: start; width: auto !important; min-width: 0 !important; max-width: 100%;
    padding: 10px 14px !important; border-radius: 12px !important; font-size: 14px !important;
    font-weight: 500 !important; color: #e7e7f0 !important;
    background: rgba(255,255,255,.03) !important; border: 1px solid rgba(255,255,255,.12) !important;
    display: block !important; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.chip:hover { border-color: #8b5cf6 !important; background: rgba(139,92,246,.12) !important; }

/* short windows (laptops): tighten the welcome screen so it fits without scrolling */
@media (max-height: 720px) {
    #hero { margin: 0 0 12px; }
    #hero h1 { font-size: 26px; margin-bottom: 4px; }
    .card { padding: 11px 14px; min-height: 0; }
    .card h4 { margin: 5px 0 3px; }
    .card p { line-height: 1.5; }
    .chips { margin: 10px 0 10px; }
    .chip { padding: 8px 12px !important; }
}
@media (max-width: 1000px) {
    #main { --col: 100%; }
    .cards, .chips { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 560px) {
    .cards, .chips { grid-template-columns: 1fr; }
    .chip { justify-self: stretch; }
    #chat-window { height: calc(100dvh - 160px) !important; }
}

/* ---------- Chat ---------- */
#chat-window { border: none !important; box-shadow: none !important; background: transparent !important; }
#chat-window .message { font-size: 15px; line-height: 1.65; }
/* every message is a full-width card with an avatar on the left */
#chat-window .message-row { width: 100% !important; max-width: 100% !important; align-self: stretch !important; margin: 6px 0 !important; }
#chat-window .message-row > *, #chat-window .flex-wrap { width: 100% !important; max-width: 100% !important; }
#chat-window .message.user, #chat-window .message.bot {
    position: relative; width: 100% !important; max-width: 100% !important; box-sizing: border-box;
    padding: 16px 20px 16px 62px !important; border-radius: 16px !important;
    background: rgba(255,255,255,.03) !important; border: 1px solid rgba(255,255,255,.09) !important;
    box-shadow: none !important;
}
#chat-window .message.user, #chat-window .message.user * { color: #f1f1f7 !important; }
#chat-window .message.user::before, #chat-window .message.bot::before {
    position: absolute; left: 16px; top: 11px; width: 32px; height: 32px;
    display: flex; align-items: center; justify-content: center; font-size: 17px;
    border-radius: 9px; background: #0b0b14; border: 1px solid rgba(255,255,255,.12);
}
#chat-window .message.user::before { content: "🧑"; }
#chat-window .message.bot::before { content: "🤖"; }
#chat-window .message h1, #chat-window .message h2 { font-size: 22px; margin: 0 0 10px; }
#chat-window .message img { border-radius: 12px; max-width: min(100%, 420px); }
#chat-window table { border-collapse: collapse; margin: 8px 0; }
#chat-window th, #chat-window td { border: 1px solid var(--border-color-primary); padding: 6px 10px; }

.file-card {
    display: flex; align-items: center; gap: 12px; padding: 10px 16px; margin: 2px 0;
    border: 1px solid rgba(255,255,255,.12); border-radius: 14px;
    background: rgba(255,255,255,.04);
}
.file-card .icon {
    background: #ef4444; color: #fff !important; font-size: 11px; font-weight: 700;
    padding: 8px 6px; border-radius: 8px;
}
.file-card small { color: var(--body-text-color-subdued) !important; }

#message-box {
    border-radius: 12px !important; border: 1px solid rgba(255,255,255,.14) !important;
    background: rgba(255,255,255,.03) !important;
}
#message-box:focus-within { border-color: #8b5cf6 !important; }

/* Send arrow normally; it turns into a Stop button while the AI is working */
body:not(:has(.wrap.generating)) #message-box .stop-button { display: none !important; }
body:has(.wrap.generating) #message-box .submit-button { display: none !important; }
"""

# Always use the dark look, whatever the browser/OS theme is
FORCE_DARK = "() => { document.body.classList.add('dark'); }"

CARDS = [
    ("💬", "Chat", "Programming, science, general knowledge & small talk"),
    ("📄", "Read PDFs", "Attach one or more PDFs and ask questions about them"),
    ("🖼️", "Picture search", '"Show me pictures of..." with credits'),
    ("📝", "Summaries", "Get a short or detailed summary of your PDF"),
    ("🧮", "Calculator", "Quick, exact answers to math questions"),
    ("🔒", "Private & local", "Runs on your machine with Ollama. No API keys."),
]

# chip label -> the question it sends
CHIPS = {
    "👋 Hi there!": "Hi there!",
    "💡 Explain machine learning": "Explain machine learning in simple words",
    "🖼️ Show me pictures of red pandas": "Show me pictures of red pandas",
    "🐍 Reverse a string in Python": "Write a Python function to reverse a string",
    "📖 Define serendipity": "Define serendipity",
    "🧮 What is 128 * 46?": "What is 128 * 46?",
}

HERO_HTML = (
    '<div id="hero"><h1>Llama AI Chatbot</h1>'
    "<p>Your local assistant. Ask anything, search pictures, or drop in a PDF.</p></div>"
)

CARDS_HTML = '<div class="cards">' + "".join(
    f'<div class="card"><span class="emoji">{emoji}</span><h4>{title}</h4><p>{text}</p></div>'
    for emoji, title, text in CARDS
) + "</div>"


# ------------------------------------------
# Small helpers
# ------------------------------------------

def file_card(name):
    """A little 'PDF' attachment card shown above the user's message."""
    return (f'<div class="file-card"><span class="icon">PDF</span>'
            f'<span><b>{html.escape(name)}</b><br><small>PDF</small></span></div>')


def status_text(document=None, busy=None):
    """One quiet line in the sidebar: the loaded PDFs, or a hint."""
    if busy:
        return f"⏳ Processing {busy}..."

    if document:
        return (f"📄 {', '.join(document.names)} · {document.pages} pages · "
                "ready for questions")

    return "Attach PDFs with the 📎 button in the chat box."


def stats_html(history=None, document=None):
    """The two numbers in the sidebar."""
    messages = sum(1 for item in history or [] if item.get("role") == "user"
                   and "file-card" not in chat.message_text(item.get("content")))
    pages = document.pages if document else 0

    return (f'<div class="stats"><div><span>PDF pages</span><b>{pages:,}</b></div>'
            f'<div><span>Messages</span><b>{messages:,}</b></div></div>')


def pdf_paths(files):
    """Paths of the uploaded PDFs, whatever shape Gradio gives them."""
    paths = []

    for item in files or []:
        path = item if isinstance(item, str) else (
            item.get("path") if isinstance(item, dict) else getattr(item, "path", None))

        if path and str(path).lower().endswith(".pdf"):
            paths.append(str(path))

    return paths


# ------------------------------------------
# Event handlers (generators, so the screen updates while we work)
# ------------------------------------------

def respond(message, history, document):
    """Handle one submitted message: process any new PDF, then answer."""
    text = (message.get("text") or "").strip()
    paths = pdf_paths(message.get("files"))

    if not text and not paths:
        yield history, gr.skip(), document, gr.skip()
        return

    names = ", ".join(os.path.basename(path) for path in paths)
    past = history

    new_messages = []

    if paths:
        cards = "".join(file_card(os.path.basename(path)) for path in paths)
        new_messages.append({"role": "user", "content": cards})

    if text:
        new_messages.append({"role": "user", "content": text})

    history = history + new_messages + [{"role": "assistant", "content": "⏳ *Thinking...*"}]

    # clear the message box; the stop button replaces send while we work
    yield (history, gr.MultimodalTextbox(value=None), document,
           status_text(document, names if paths else None))

    problem = llm.check_ollama()

    if problem:
        history[-1]["content"] = f"⚠️ {problem}"
        yield history, gr.skip(), document, status_text(document)
        return

    # --- a new PDF: read it while "Thinking..." is shown ---
    if paths:
        for step in rag.build_index(paths):
            if step["stage"] == "error":
                history[-1]["content"] = f"⚠️ {step['detail']}"
                yield history, gr.skip(), document, status_text(document)
                return

            if step["stage"] == "ready":
                document = step["document"]

        if not text:
            history[-1]["content"] = (
                f"✅ **{names}** is ready ({document.pages} pages). Ask me anything about it.")
            yield history, gr.skip(), document, status_text(document)
            return

    # --- answer the question ---
    for answer in chat.chatbot(text, past, document):
        history[-1]["content"] = answer
        yield history, gr.skip(), document, gr.skip()

    yield history, gr.skip(), document, status_text(document)


def stop_generating(history, document):
    """Called when the user presses Stop: keep what was written, mark the rest."""
    if history:
        last = chat.message_text(history[-1].get("content"))

        if last.startswith("⏳"):
            history[-1] = {"role": "assistant", "content": "*Stopped.*"}

    return history, status_text(document), gr.skip()


def remove_pdf():
    """Forget the uploaded PDF."""
    return None, status_text()


def ask_chip(label, history, document):
    """A suggestion chip was clicked: send its question."""
    yield from respond({"text": CHIPS.get(label, label), "files": []}, history, document)


def show_chat():
    """Swap the welcome screen for the conversation."""
    return gr.Column(visible=False), gr.Chatbot(visible=True)


def new_chat():
    """Empty the conversation and bring the welcome screen back."""
    return gr.Chatbot(value=[], visible=False), gr.Column(visible=True)


# ------------------------------------------
# Layout
# ------------------------------------------

THEME = gr.themes.Base(
    primary_hue="violet",
    neutral_hue="slate",
    font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
)

COLORS = {
    "body_background_fill": "#0b0b14",
    "body_text_color": "#e7e7f0",
    "body_text_color_subdued": "#8b8ba3",
    "background_fill_primary": "#0b0b14",
    "background_fill_secondary": "#0d0d17",
    "block_background_fill": "transparent",
    "block_border_color": "rgba(255,255,255,0.09)",
    "border_color_primary": "rgba(255,255,255,0.12)",
    "input_background_fill": "#12121e",
    "button_secondary_background_fill": "rgba(255,255,255,0.04)",
    "button_secondary_background_fill_hover": "rgba(139,92,246,0.14)",
    "button_secondary_text_color": "#e7e7f0",
    "button_secondary_border_color": "rgba(255,255,255,0.12)",
    "color_accent_soft": "rgba(139,92,246,0.14)",
}
# same colours whether Gradio thinks it is in light or dark mode
THEME.set(**{key: value for name, value in COLORS.items()
             for key in (name, name + "_dark")})

with gr.Blocks(title="Llama AI Chatbot", fill_width=True) as demo:
    document_state = gr.State(None)  # each browser session keeps its own PDF

    with gr.Sidebar(width=300):
        gr.HTML('<div id="brand"><h2>🦙 Llama AI</h2>'
                "<p>A PDF chatbot that runs locally. No API keys.</p></div>")
        new_chat_button = gr.Button("✨ New chat", elem_id="new-chat")

        gr.HTML('<div class="side-title">📎 Your files</div>')
        status = gr.Markdown(status_text(), elem_id="status")
        remove_button = gr.Button("Remove PDF", size="sm", variant="secondary",
                                  elem_id="remove-pdf")

        gr.HTML('<div class="side-title">📊 Stats</div>')
        stats = gr.HTML(stats_html())

        gr.HTML('<div class="side-title">⚙️ Model</div>'
                f'<div class="model-info"><code>{html.escape(config.MODEL_NAME)}</code>'
                "<br>Running on Ollama</div>")

    with gr.Column(elem_id="main"):
        with gr.Column(visible=True, elem_id="welcome") as welcome:
            gr.HTML(HERO_HTML + CARDS_HTML)

            with gr.Row(elem_classes="chips"):
                chip_buttons = [gr.Button(label, elem_classes="chip") for label in CHIPS]

        chat_window = gr.Chatbot(
            show_label=False,
            elem_id="chat-window",
            buttons=["copy"],
            visible=False,
        )

        message_box = gr.MultimodalTextbox(
            file_types=[".pdf"],
            file_count="multiple",
            sources=["upload"],
            placeholder="Ask anything, or click 📎 to attach a PDF...",
            show_label=False,
            autofocus=True,
            stop_btn=True,
            elem_id="message-box",
        )

    chat_outputs = [chat_window, message_box, document_state, status]
    stats_inputs = [chat_window, document_state]

    # the events Stop has to cancel: the answering step itself, not the steps chained after it
    answering = []

    started = message_box.submit(show_chat, None, [welcome, chat_window])
    answering.append(started.then(
        respond, [message_box, chat_window, document_state], chat_outputs))
    answering[-1].then(stats_html, stats_inputs, stats)

    for chip in chip_buttons:
        started = chip.click(show_chat, None, [welcome, chat_window])
        answering.append(started.then(
            ask_chip, [chip, chat_window, document_state], chat_outputs))
        answering[-1].then(stats_html, stats_inputs, stats)

    message_box.stop(
        stop_generating, [chat_window, document_state],
        [chat_window, status, message_box],
        cancels=answering,
    ).then(stats_html, stats_inputs, stats)
    remove_button.click(remove_pdf, None, [document_state, status]).then(
        stats_html, stats_inputs, stats)
    new_chat_button.click(new_chat, None, [chat_window, welcome]).then(
        stats_html, stats_inputs, stats)


if __name__ == "__main__":
    problem = llm.check_ollama()

    if problem:
        print("WARNING:", problem, flush=True)

    threading.Thread(target=llm.warm_up, daemon=True).start()

    demo.launch(server_name="0.0.0.0", server_port=config.PORT, theme=THEME, css=CSS, js=FORCE_DARK)

