from collections import defaultdict, deque
from pathlib import Path
import threading
import time

from flask import Flask, jsonify, render_template_string, request

from answer import ask
from audit import log_event

BASE = Path(__file__).parent

app = Flask(__name__)


@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(500)
def _api_error(e):
    if request.path.startswith("/api/"):
        code = getattr(e, "code", 500)
        return jsonify({"error": getattr(e, "description", str(e))}), code
    return e

# Simple in-memory rate limit: N requests per window per client IP
RATE_LIMIT = 20          # requests
RATE_WINDOW_SEC = 60     # per minute
_rate_hits: dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()


def rate_limited(ip: str) -> bool:
    now = time.time()
    with _rate_lock:
        q = _rate_hits[ip]
        while q and now - q[0] > RATE_WINDOW_SEC:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return True
        q.append(now)
        return False

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Harry Potter RAG</title>
<style>
  :root {
    --bg: #1a1208; --panel: #241a0e; --border: #4a3a22;
    --gold: #d4af37; --text: #e8dcc8; --muted: #9a8b70;
    --user: #3a2f1a; --bot: #2a2214; --danger: #c0392b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: Georgia, 'Times New Roman', serif;
    background: var(--bg); color: var(--text);
    height: 100vh; display: flex; flex-direction: column;
  }
  header {
    background: var(--panel); border-bottom: 2px solid var(--gold);
    padding: 14px 24px; display: flex; align-items: center; gap: 12px;
  }
  header h1 { font-size: 1.25rem; color: var(--gold); font-weight: normal; }
  header span { color: var(--muted); font-size: 0.8rem; }
  #chat {
    flex: 1; overflow-y: auto; padding: 24px;
    display: flex; flex-direction: column; gap: 16px;
    max-width: 860px; width: 100%; margin: 0 auto;
  }
  .msg { max-width: 85%; padding: 12px 16px; border-radius: 10px; line-height: 1.55; font-size: 0.95rem; }
  .user { align-self: flex-end; background: var(--user); border: 1px solid var(--border); }
  .bot  { align-self: flex-start; background: var(--bot); border: 1px solid var(--border); }
  .bot .meta { display: block; margin-top: 8px; font-size: 0.75rem; color: var(--muted); }
  .bot .meta b { color: var(--gold); font-weight: normal; }
  .blocked { border-color: var(--danger); color: #f5b7b1; }
  .badge {
    display: inline-block; font-size: 0.7rem; padding: 2px 8px;
    border-radius: 999px; margin-right: 6px; background: var(--border); color: var(--text);
  }
  .badge.warn { background: #7a4a12; color: #f5d78e; }
  .badge.ok { background: #1e5631; color: #a9dfbf; }
  .badge.cache { background: #1a3a5c; color: #aed6f1; }
  form {
    display: flex; gap: 10px; padding: 16px 24px;
    background: var(--panel); border-top: 1px solid var(--border);
    max-width: 860px; width: 100%; margin: 0 auto;
  }
  input {
    flex: 1; padding: 12px 16px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--bg);
    color: var(--text); font-size: 1rem; font-family: inherit;
  }
  input:focus { outline: none; border-color: var(--gold); }
  button {
    padding: 12px 24px; border-radius: 8px; border: none;
    background: var(--gold); color: #1a1208; font-weight: bold;
    font-size: 0.95rem; cursor: pointer; font-family: inherit;
  }
  button:disabled { opacity: 0.5; cursor: wait; }
  .typing { color: var(--muted); font-style: italic; }
  .sources { margin-top: 8px; font-size: 0.8rem; color: var(--muted); }
  .sources li { margin-left: 1.2em; margin-top: 3px; }
</style>
</head>
<body>
<header>
  <h1>&#9733; Harry Potter RAG</h1>
  <span>hybrid retrieval &middot; rerank &middot; faithfulness &middot; guardrails</span>
</header>
<div id="chat">
  <div class="msg bot">Ask me anything about the seven Harry Potter books.</div>
</div>
<form id="f">
  <input id="q" autocomplete="off" placeholder="Who killed Dumbledore?" maxlength="2000" required>
  <button id="b" type="submit">Ask</button>
</form>
<script>
const chat = document.getElementById('chat');
const f = document.getElementById('f');
const q = document.getElementById('q');
const b = document.getElementById('b');
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

f.addEventListener('submit', async e => {
  e.preventDefault();
  const text = q.value.trim();
  if (!text) return;
  q.value = ''; b.disabled = true;
  add('user', esc(text));
  const pend = add('bot', '<span class="typing">Consulting the books&hellip;</span>');
  try {
    const r = await fetch('/api/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text})
    });
    const ct = (r.headers.get('content-type') || '');
    if (!ct.includes('application/json')) {
      const t = await r.text();
      throw new Error(`Server returned ${r.status}, not JSON`);
    }
    const d = await r.json();
    pend.remove();
    if (d.error) { add('bot', 'Error: ' + esc(d.error)); }
    else render(d);
  } catch (err) {
    pend.remove();
    add('bot', 'Error: ' + esc(err.message));
  }
  b.disabled = false; q.focus();
});

function add(cls, html) {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.innerHTML = html;
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

function render(d) {
  let badges = '';
  if (d.blocked) badges += '<span class="badge">BLOCKED</span>';
  else if (d.refused) badges += '<span class="badge warn">LOW CONFIDENCE</span>';
  else if (d.cached) badges += '<span class="badge cache">CACHE</span>';
  else badges += '<span class="badge ok">FRESH</span>';
  if (d.faithfulness)
    badges += `<span class="badge ${d.faithfulness.faithful ? 'ok' : 'warn'}">faith ${d.faithfulness.score}</span>`;

  let html = badges + '<div>' + esc(d.answer).replace(/\\n/g, '<br>') + '</div>';
  if (d.sources && d.sources.length) {
    html += '<div class="sources"><b>Sources</b><ul>' + d.sources.map(s => {
      const p = s.payload || {};
      return `<li>${esc(p.book || '?')} &mdash; ${esc(p.chapter || '-')}</li>`;
    }).join('') + '</ul></div>';
  }
  add('bot' + (d.blocked ? ' blocked' : ''), html);
}
</script>
</body>
</html>"""


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/ask")
def api_ask():
    ip = request.remote_addr or "unknown"
    if rate_limited(ip):
        log_event("rate_limited", ip=ip)
        return jsonify({"error": "rate limit exceeded — try again in a minute"}), 429

    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "empty question"}), 400
    try:
        result = ask(question)
    except Exception as e:
        log_event("error", query=question, error=str(e))
        return jsonify({"error": str(e)}), 500

    sources = [
        {
            "payload": {
                "book": h["payload"].get("book"),
                "chapter": h["payload"].get("chapter"),
            },
            "score": h.get("score"),
        }
        for h in result.get("sources", [])
    ]
    return jsonify(
        {
            "answer": result.get("answer", ""),
            "blocked": result.get("blocked", False),
            "refused": result.get("refused", False),
            "cached": result.get("cached", False),
            "greeting": result.get("greeting", False),
            "block_reason": result.get("block_reason"),
            "faithfulness": result.get("faithfulness"),
            "sources": sources,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
