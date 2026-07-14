"""
app.py – Flask web server for SelfQuery Personal Knowledge Base Chatbot.
Replaces the previous Streamlit UI with a standalone Flask + HTML/JS chat interface.
"""
import os
import json
from flask import Flask, request, jsonify, render_template_string
from logging_config import setup_logger
import ingest
from query import get_qa_chain, ask

logger = setup_logger(__name__)

app = Flask(__name__)

# Global chain – loaded once on first request
_qa_chain = None


def _get_chain():
    global _qa_chain
    if _qa_chain is None:
        _qa_chain = get_qa_chain()
    return _qa_chain


def _list_knowledge_files():
    files = []
    if os.path.exists(ingest.KNOWLEDGE_DIR):
        for root, _, fnames in os.walk(ingest.KNOWLEDGE_DIR):
            for f in fnames:
                if f.endswith((".pdf", ".md", ".txt")):
                    rel = os.path.relpath(os.path.join(root, f), ingest.KNOWLEDGE_DIR)
                    files.append(rel)
    return sorted(files)


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SelfQuery — Personal Knowledge Base</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg:        #0d0f17;
    --panel:     #13161f;
    --card:      #1a1e2e;
    --border:    #252a3a;
    --accent:    #6c63ff;
    --accent2:   #00d4aa;
    --text:      #e2e8f0;
    --muted:     #718096;
    --user-bg:   linear-gradient(135deg, #6c63ff 0%, #5a52d5 100%);
    --bot-bg:    #1a1e2e;
    --radius:    14px;
    --font:      'Inter', system-ui, sans-serif;
  }

  body {
    font-family: var(--font);
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    overflow: hidden;
  }

  /* ── SIDEBAR ─────────────────────────────────── */
  .sidebar {
    width: 280px;
    min-width: 280px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    padding: 24px 16px;
    gap: 20px;
    overflow-y: auto;
  }

  .logo {
    font-size: 1.3rem;
    font-weight: 700;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
  }
  .logo span { font-weight: 300; }

  .sidebar-section h3 {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: var(--muted);
    margin-bottom: 10px;
  }

  .btn {
    width: 100%;
    padding: 10px 14px;
    border-radius: 10px;
    border: none;
    font-family: var(--font);
    font-size: 0.85rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s ease;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .btn-primary {
    background: linear-gradient(135deg, var(--accent), #5a52d5);
    color: #fff;
    box-shadow: 0 4px 15px rgba(108,99,255,0.3);
  }
  .btn-primary:hover { transform: translateY(-1px); box-shadow: 0 6px 20px rgba(108,99,255,0.45); }
  .btn-secondary {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
  }
  .btn-secondary:hover { background: var(--border); }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none !important; }

  .file-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: 300px;
    overflow-y: auto;
  }
  .file-item {
    font-size: 0.78rem;
    color: var(--muted);
    padding: 7px 10px;
    background: var(--card);
    border-radius: 8px;
    border: 1px solid var(--border);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .file-item::before { content: "📄 "; }

  .status-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--accent2);
    box-shadow: 0 0 6px var(--accent2);
    flex-shrink: 0;
  }
  .status-row { display: flex; align-items: center; gap: 8px; font-size: 0.8rem; color: var(--muted); }

  /* ── MAIN CHAT ───────────────────────────────── */
  .main {
    flex: 1;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  .topbar {
    padding: 18px 28px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--panel);
  }
  .topbar-title { font-weight: 600; font-size: 1rem; }
  .topbar-sub { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }

  .messages {
    flex: 1;
    overflow-y: auto;
    padding: 28px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    scroll-behavior: smooth;
  }
  .messages::-webkit-scrollbar { width: 5px; }
  .messages::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }

  /* Empty state */
  .empty-state {
    margin: auto;
    text-align: center;
    color: var(--muted);
  }
  .empty-state .icon { font-size: 3rem; margin-bottom: 12px; }
  .empty-state h2 { font-size: 1.1rem; font-weight: 600; color: var(--text); margin-bottom: 8px; }
  .empty-state p { font-size: 0.85rem; line-height: 1.6; }

  /* Message bubbles */
  .msg { display: flex; gap: 12px; max-width: 760px; animation: fadeUp 0.25s ease; }
  .msg.user { align-self: flex-end; flex-direction: row-reverse; }
  .msg.bot  { align-self: flex-start; }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .avatar {
    width: 36px; height: 36px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; flex-shrink: 0;
  }
  .msg.user .avatar { background: linear-gradient(135deg, var(--accent), #5a52d5); }
  .msg.bot  .avatar { background: var(--card); border: 1px solid var(--border); }

  .bubble {
    padding: 14px 18px;
    border-radius: var(--radius);
    font-size: 0.9rem;
    line-height: 1.65;
    max-width: 640px;
  }
  .msg.user .bubble {
    background: var(--user-bg);
    color: #fff;
    border-radius: var(--radius) 4px var(--radius) var(--radius);
  }
  .msg.bot .bubble {
    background: var(--bot-bg);
    border: 1px solid var(--border);
    border-radius: 4px var(--radius) var(--radius) var(--radius);
    color: var(--text);
  }

  .sources {
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    font-size: 0.75rem;
    color: var(--muted);
  }
  .sources span {
    display: inline-block;
    background: rgba(108,99,255,0.15);
    color: var(--accent);
    border: 1px solid rgba(108,99,255,0.3);
    padding: 2px 8px;
    border-radius: 99px;
    margin: 3px 3px 0 0;
  }

  /* Typing indicator */
  .typing .bubble { display: flex; gap: 5px; align-items: center; padding: 16px 18px; }
  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--muted);
    animation: bounce 1.2s infinite;
  }
  .dot:nth-child(2) { animation-delay: 0.2s; }
  .dot:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce {
    0%, 80%, 100% { transform: scale(0.7); opacity: 0.5; }
    40%            { transform: scale(1);   opacity: 1; }
  }

  /* ── INPUT BAR ───────────────────────────────── */
  .input-bar {
    padding: 18px 28px;
    border-top: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    gap: 12px;
    align-items: flex-end;
  }
  .input-wrap {
    flex: 1;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px 16px;
    transition: border-color 0.2s;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .input-wrap:focus-within { border-color: var(--accent); }
  #msg-input {
    flex: 1;
    background: none;
    border: none;
    outline: none;
    color: var(--text);
    font-family: var(--font);
    font-size: 0.9rem;
    resize: none;
    max-height: 120px;
    line-height: 1.5;
  }
  #msg-input::placeholder { color: var(--muted); }

  .send-btn {
    width: 44px; height: 44px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(135deg, var(--accent), #5a52d5);
    color: #fff;
    font-size: 1.1rem;
    cursor: pointer;
    flex-shrink: 0;
    transition: all 0.2s;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 4px 15px rgba(108,99,255,0.3);
  }
  .send-btn:hover { transform: scale(1.05); }
  .send-btn:disabled { opacity: 0.4; transform: none; cursor: not-allowed; }

  #toast {
    position: fixed; bottom: 24px; right: 24px;
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 12px 20px;
    border-radius: 12px;
    font-size: 0.85rem;
    opacity: 0;
    transition: opacity 0.3s;
    pointer-events: none;
    z-index: 999;
    max-width: 320px;
  }
  #toast.show { opacity: 1; }
  #toast.error { border-color: #ff6b6b; color: #ff6b6b; }
  #toast.success { border-color: var(--accent2); color: var(--accent2); }
</style>
</head>
<body>

<!-- SIDEBAR -->
<aside class="sidebar">
  <div class="logo">Self<span>Query</span></div>

  <div class="sidebar-section">
    <h3>Actions</h3>
    <button class="btn btn-primary" id="reindex-btn" onclick="reindex()">
      <span>⚡</span> Re-index Knowledge Base
    </button>
    <button class="btn btn-secondary" style="margin-top:8px" onclick="clearChat()">
      <span>🗑</span> Clear Conversation
    </button>
  </div>

  <div class="sidebar-section">
    <h3>Knowledge Files</h3>
    <div class="file-list" id="file-list">
      <div class="file-item" style="color:var(--muted);font-style:italic">Loading…</div>
    </div>
  </div>

  <div style="margin-top:auto">
    <div class="status-row">
      <div class="status-dot" id="status-dot"></div>
      <span id="status-text">Knowledge base ready</span>
    </div>
  </div>
</aside>

<!-- MAIN -->
<main class="main">
  <div class="topbar">
    <div>
      <div class="topbar-title">Personal Knowledge Base Chatbot</div>
      <div class="topbar-sub">Ask anything about your notes, certs, and projects</div>
    </div>
  </div>

  <div class="messages" id="messages">
    <div class="empty-state" id="empty-state">
      <div class="icon">🧠</div>
      <h2>Your personal AI assistant</h2>
      <p>Add files to <code>knowledge/</code>, click <strong>Re-index</strong>,<br>then ask anything about them.</p>
    </div>
  </div>

  <div class="input-bar">
    <div class="input-wrap">
      <textarea id="msg-input" rows="1" placeholder="Ask about your knowledge base…"></textarea>
    </div>
    <button class="send-btn" id="send-btn" onclick="sendMessage()">➤</button>
  </div>
</main>

<div id="toast"></div>

<script>
  const messages = document.getElementById('messages');
  const input    = document.getElementById('msg-input');
  const sendBtn  = document.getElementById('send-btn');

  // Auto-resize textarea
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 120) + 'px';
  });

  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });

  function toast(msg, type='') {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.className = 'show ' + type;
    setTimeout(() => el.className = '', 3500);
  }

  function appendMsg(role, text, sources=[]) {
    const empty = document.getElementById('empty-state');
    if (empty) empty.remove();

    const wrap = document.createElement('div');
    wrap.className = `msg ${role}`;

    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = role === 'user' ? '👤' : '🤖';

    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    bubble.innerHTML = text.replace(/\\n/g, '<br>');

    if (sources.length) {
      const src = document.createElement('div');
      src.className = 'sources';
      src.innerHTML = '📎 ' + sources.map(s => `<span>${s}</span>`).join('');
      bubble.appendChild(src);
    }

    wrap.appendChild(avatar);
    wrap.appendChild(bubble);
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
    return wrap;
  }

  function addTyping() {
    const wrap = document.createElement('div');
    wrap.className = 'msg bot typing';
    wrap.id = 'typing';
    wrap.innerHTML = `<div class="avatar">🤖</div><div class="bubble"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>`;
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
  }

  function removeTyping() {
    const t = document.getElementById('typing');
    if (t) t.remove();
  }

  async function sendMessage() {
    const text = input.value.trim();
    if (!text) return;

    input.value = '';
    input.style.height = 'auto';
    sendBtn.disabled = true;

    appendMsg('user', text);
    addTyping();

    try {
      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text })
      });
      const data = await res.json();
      removeTyping();
      if (data.error) {
        appendMsg('bot', '⚠️ ' + data.error);
        toast(data.error, 'error');
      } else {
        appendMsg('bot', data.answer, data.sources || []);
      }
    } catch (err) {
      removeTyping();
      appendMsg('bot', '⚠️ Network error. Is the server running?');
      toast('Network error', 'error');
    }

    sendBtn.disabled = false;
    input.focus();
  }

  function clearChat() {
    fetch('/clear', { method: 'POST' }).then(() => {
      messages.innerHTML = `<div class="empty-state" id="empty-state">
        <div class="icon">🧠</div>
        <h2>Conversation cleared</h2>
        <p>Ask anything about your knowledge base.</p>
      </div>`;
      toast('Conversation cleared', 'success');
    });
  }

  async function reindex() {
    const btn = document.getElementById('reindex-btn');
    const statusText = document.getElementById('status-text');
    const dot = document.getElementById('status-dot');
    btn.disabled = true;
    btn.innerHTML = '<span>⏳</span> Indexing…';
    statusText.textContent = 'Indexing…';
    dot.style.background = '#f6c90e';
    dot.style.boxShadow = '0 0 6px #f6c90e';

    try {
      const res = await fetch('/reindex', { method: 'POST' });
      const data = await res.json();
      loadFiles();
      if (data.error) {
        toast(data.error, 'error');
        statusText.textContent = 'Error indexing';
      } else {
        toast(`✅ Indexed ${data.chunks} chunks from ${data.docs} documents`, 'success');
        statusText.textContent = 'Knowledge base ready';
        dot.style.background = 'var(--accent2)';
        dot.style.boxShadow = '0 0 6px var(--accent2)';
      }
    } catch {
      toast('Indexing failed', 'error');
    }

    btn.disabled = false;
    btn.innerHTML = '<span>⚡</span> Re-index Knowledge Base';
  }

  async function loadFiles() {
    const list = document.getElementById('file-list');
    const res  = await fetch('/files');
    const data = await res.json();
    if (!data.files.length) {
      list.innerHTML = '<div class="file-item" style="color:var(--muted);font-style:italic">No files yet</div>';
    } else {
      list.innerHTML = data.files.map(f => `<div class="file-item" title="${f}">${f}</div>`).join('');
    }
  }

  loadFiles();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    question = (data.get("message") or "").strip()
    if not question:
        return jsonify({"error": "Empty message"}), 400
    try:
        chain = _get_chain()
        resp = ask(chain, question)
        return jsonify(resp)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        logger.error(f"Chat error: {exc}", exc_info=True)
        return jsonify({"error": str(exc)}), 500


@app.route("/clear", methods=["POST"])
def clear():
    global _qa_chain
    if _qa_chain is not None:
        try:
            _qa_chain.memory.clear()
        except Exception:
            pass
    return jsonify({"status": "cleared"})


@app.route("/reindex", methods=["POST"])
def reindex():
    global _qa_chain
    try:
        result = ingest.main()
        _qa_chain = None  # force chain reload with fresh DB
        return jsonify(result or {"docs": 0, "chunks": 0})
    except Exception as exc:
        logger.error(f"Reindex error: {exc}", exc_info=True)
        return jsonify({"error": str(exc)}), 500


@app.route("/files")
def files():
    return jsonify({"files": _list_knowledge_files()})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False)
