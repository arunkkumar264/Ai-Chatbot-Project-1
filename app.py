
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
.gradio-container { max-width: 820px !important; width: 100% !important; margin: auto !important; }
footer { display: none !important; }

#chat-window { border: none !important; box-shadow: none !important; background: transparent !important; }
#chat-window .message { font-size: 15px; line-height: 1.65; }
#chat-window .message.user {
    background: #e8f1ff !important; color: #111827 !important;
    border: none !important; border-radius: 18px !important;
}
#chat-window .message.user * { color: #111827 !important; }
.dark #chat-window .message.user { background: #1e3a5f !important; }
.dark #chat-window .message.user, .dark #chat-window .message.user * { color: #f1f5f9 !important; }
#chat-window .message.bot { background: transparent !important; border: none !important; }
#chat-window table { border-collapse: collapse; margin: 8px 0; }
#chat-window th, #chat-window td { border: 1px solid var(--border-color-primary); padding: 6px 10px; }

.file-card {
    display: flex; align-items: center; gap: 12px; padding: 10px 16px; margin: 2px 0;
    border: 1px solid var(--border-color-primary); border-radius: 14px;
    background: var(--background-fill-primary);
}
.file-card .icon {
    background: #ef4444; color: #fff !important; font-size: 11px; font-weight: 700;
    padding: 8px 6px; border-radius: 8px;
}
.file-card small { color: var(--body-text-color-subdued) !important; }

#message-box { border-radius: 24px !important; }

/* Send arrow normally; it turns into a Stop button while the AI is working */
body:not(:has(.wrap.generating)) #message-box .stop-button { display: none !important; }
body:has(.wrap.generating) #message-box .submit-button { display: none !important; }
#status { margin: 0; color: var(--body-text-color-subdued); font-size: 13px; }
#status-row { align-items: center; }
"""


# ------------------------------------------
# Small helpers
# ------------------------------------------

def file_card(name):
    """A little 'PDF' attachment card shown above the user's message."""
    return (f'<div class="file-card"><span class="icon">PDF</span>'
            f'<span><b>{html.escape(name)}</b><br><small>PDF</small></span></div>')


def status_text(document=None, busy=None):
    """One quiet line under the chat; empty when no PDF is loaded."""
    if busy:
        return f"⏳ Processing {busy}..."

    if document:
        return (f"📄 {', '.join(document.names)} · {document.pages} pages · "
                "ready for questions")

    return ""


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

    return history, status_text(document)


def remove_pdf():
    """Forget the uploaded PDF."""
    return None, status_text()


# ------------------------------------------
# Layout
# ------------------------------------------

THEME = gr.themes.Default(
    primary_hue="blue",
    neutral_hue="slate",
    font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
)

with gr.Blocks(title="Llama AI Chatbot", fill_width=True) as demo:
    document_state = gr.State(None)  # each browser session keeps its own PDF

    chat_window = gr.Chatbot(
        height="70vh",
        show_label=False,
        elem_id="chat-window",
        buttons=["copy"],
        placeholder=(
            "### Llama AI Chatbot\n"
            "How can I help? Click **+** to attach a PDF, then ask me about it."
        ),
    )

    message_box = gr.MultimodalTextbox(
        file_types=[".pdf"],
        file_count="multiple",
        sources=["upload"],
        placeholder="Ask anything, or click + to attach a PDF",
        show_label=False,
        autofocus=True,
        stop_btn=True,
        elem_id="message-box",
    )

    with gr.Row(elem_id="status-row"):
        status = gr.Markdown(status_text(), elem_id="status")
        remove_button = gr.Button("Remove PDF", size="sm", variant="secondary",
                                  scale=0, min_width=110)
        clear_button = gr.Button("Clear chat", size="sm", variant="secondary",
                                 scale=0, min_width=110)

    answering = message_box.submit(
        respond,
        [message_box, chat_window, document_state],
        [chat_window, message_box, document_state, status],
    )
    message_box.stop(
        stop_generating, [chat_window, document_state], [chat_window, status],
        cancels=[answering],
    )
    remove_button.click(remove_pdf, None, [document_state, status])
    clear_button.click(lambda: [], None, chat_window)


if __name__ == "__main__":
    problem = llm.check_ollama()

    if problem:
        print("WARNING:", problem, flush=True)

    threading.Thread(target=llm.warm_up, daemon=True).start()

    demo.launch(server_name="0.0.0.0", server_port=config.PORT, theme=THEME, css=CSS)

