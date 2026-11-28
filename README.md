# PDF Chatbot

Upload a PDF and chat with it. Everything runs **locally on your PC** with
[Ollama](https://ollama.com), so there is no API key and your documents never leave
your machine.

## Features

- **PDF Q&A (RAG)** - answers come from your document, with page numbers.
- **Answer length follows your request** - "short summary" is short, "explain in detail" is detailed.
- **Follow-up questions** - "What are its types?" understands the previous answer.
- **Structured answers** - headings, lists, tables and code blocks.
- **General chat, calculator and image search** (Wikimedia Commons).
- **Simple chat interface** with a Stop button, a "Thinking..." state and friendly errors.

## Setup

1. Install Ollama from https://ollama.com/download and start it.
2. Download the two models (one time):

   ```powershell
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```

3. Install the Python libraries:

   ```powershell
   pip install -r requirements.txt
   ```

4. (Optional) Copy `.env.example` to `.env` to change settings.
5. Start the app:

   ```powershell
   python app.py
   ```

6. Open http://localhost:7860

## Using it

1. Click **+** in the message box and attach a PDF (you can add a question too).
2. Ask anything: `Describe this PDF`, `Give me a short summary`,
   `Explain the main topics in detail`, `Give me the most important questions`.
   Press the **Stop** button to cancel an answer.
3. Ask follow-ups naturally: `Explain supervised learning` then `What are its types?`
4. Say `use general knowledge` to get an answer from outside the PDF
   (it is labelled separately).
5. Other things to try: `What is 15% of 2480?`, `show me images of tiger`.

## How it works

| Step | File | What happens |
|---|---|---|
| Read and clean | `rag.py` | Extracts text, removes repeated headers/footers, fixes split words |
| Chunk | `rag.py` | Splits into ~200-word pieces made of whole sentences, with overlap |
| Embed | `llm.py` | `nomic-embed-text` turns every chunk into a vector |
| Retrieve | `rag.py` | Specific question: the 5 most similar chunks. Overview question: 10 chunks (half most similar, half spread across the whole PDF) |
| Answer | `chat.py` | Chunks + recent chat history + a strong system prompt go to the model |

## Settings (`.env`)

Everything is configurable without touching the code. See `.env.example`.

| Setting | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `llama3.2:3b` | Chat model (any Ollama model you have pulled) |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model |
| `MAX_OUTPUT_TOKENS` | `1500` | Ceiling for long answers |
| `TOP_K` / `BROAD_TOP_K` | `5` / `10` | Chunks sent for specific / overview questions |
| `NUM_CTX` | `8192` | Context window (tokens) |
| `HISTORY_MESSAGES` | `8` | Recent messages remembered |

Bigger models (for example `qwen2.5:7b`) give better answers but are slower on a CPU.
Never commit your `.env` file; it is listed in `.gitignore`.

## Project files

- `app.py` - web interface (Llama AI Chatbot)
- `chat.py` - routing, prompts, answer length, conversation memory
- `rag.py` - PDF reading, chunking, retrieval
- `llm.py` - Ollama connection, health check, error messages
- `tools.py` - calculator, agent, image search
- `config.py` - settings loaded from `.env`

## Limitations

- Scanned (image-only) PDFs have no text and need OCR first.
- A small local model on a CPU is slower and less precise than a cloud model.
- Very detailed answers can take a minute or more; they stream in as they are written.
