# SelfQuery – Personal Knowledge Base Chatbot

## Description
SelfQuery is a **Retrieval-Augmented Generation (RAG)** chatbot that lets you query your personal collection of notes, certificates, and project documents.  It indexes any `.pdf`, `.md`, or `.txt` files under the `knowledge/` folder, stores embeddings locally with **ChromaDB**, and answers questions using OpenAI's `gpt-3.5-turbo` model.  All answers cite the source document filenames, and the system gracefully admits when the knowledge base does not contain the requested information.

## Features
- Recursive ingestion of PDFs, Markdown, and plain-text files.
- Automatic metadata capture (filename, file type, last-modified timestamp).
- Type-aware chunking (smaller chunks for notes, larger for PDFs).
- Embeddings via HuggingFace `all-MiniLM-L6-v2`.
- Vector store persisted in `storage/` (local, no external DB).
- Conversational memory (last 5 exchanges) with source citations.
- Streamlit UI with sidebar file explorer, **Clear conversation**, and **Re-index knowledge base** buttons.

## Project Structure
```text
selfquery/
├── knowledge/          # <-- your personal PDFs, .md, .txt (git-ignored)
│   ├── notes/
│   ├── certs/
│   └── projects/
├── storage/            # <-- ChromaDB persistence (git-ignored)
├── ingest.py           # Ingestion script
├── query.py            # Query helper (stand-alone REPL)
├── app.py              # Streamlit chat UI
├── utils/
│   ├── __init__.py
│   └── chunker.py      # Type-aware chunking helper
├── logging_config.py   # Logging setup
├── requirements.txt    # Python dependencies
├── .gitignore
├── .env.example        # Template for environment variables
└── README.md           # You are reading it!
```

## Setup
1. **Create a virtual environment** (recommended)
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure environment variables**
   - Copy `.env.example` to `.env` and add your OpenAI API key:
     ```text
     OPENAI_API_KEY=your-key-here
     ```
4. **Add your documents**
   - Place any `.pdf`, `.md`, or `.txt` files under `knowledge/` (e.g., `knowledge/notes/`, `knowledge/certs/`).
5. **Run the ingestion step**
   ```bash
   python ingest.py
   ```
   This will load, chunk, embed, and persist the vector store in `storage/`.

## Usage
### Streamlit UI (recommended)
```bash
streamlit run app.py
```
- The chat interface appears in your browser.
- The sidebar lists every file under `knowledge/`.
- Use **Clear conversation** to reset memory.
- Use **Re-index knowledge base** to re-run ingestion after adding/removing files.

### Command-line REPL
```bash
python query.py
```
Enter questions; the script will return answers with source citations.

## Example Questions
- "What certification did I obtain in 2022?"
- "Summarize the key points from my project proposal `project-x.md`."
- "Which notes mention 'gradient descent'?"

## Architecture Diagram (ASCII)
```text
+-------------------+        +-------------------+        +-------------------+
|  knowledge/ dir   |  -->  |  ingest.py        |  -->  |  ChromaDB store   |
| (.pdf/.md/.txt)  |        | (loader, splitter|        | (storage/)        |
+-------------------+        |  embedder)        |        +-------------------+
                               +-------------------+                |
                                        |                           |
                                        v                           v
                                +-------------------+   +-------------------+
                                | query.py         |   | app.py (Streamlit) |
                                | (retrieval chain)|   | (UI + memory)      |
                                +-------------------+   +-------------------+
```

## Privacy & Security
- All document processing and vector storage happen **locally** on your machine.
- The only external call is to OpenAI's API for generating replies; no data is sent to any other service.
- The `knowledge/` directory, `.env`, and `storage/` are excluded via `.gitignore` to keep personal data out of version control.
>>>>>>> 8615ccc (Initial commit of SelfQuery project)
