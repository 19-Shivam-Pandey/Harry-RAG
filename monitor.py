"""Monitoring dashboard — audit log, accuracy metrics, cache stats.

Run: python monitor.py   →  http://127.0.0.1:5001
"""

import json
import sqlite3
import threading
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

from audit import LOG_PATH

BASE = Path(__file__).parent
CACHE_DB = BASE / "db" / "semantic_cache.db"
EVAL_CACHE = BASE / "db" / "eval_results.json"

app = Flask(__name__)

# --- data loaders (read-only, no Qdrant) ---


def load_audit(limit: int = 500) -> list[dict]:
    if not LOG_PATH.exists():
        return []
    rows = []
    with open(LOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-limit:]


def audit_summary(rows: list[dict]) -> dict:
    events = Counter(r.get("event", "?") for r in rows)
    return {
        "total": len(rows),
        "events": dict(events.most_common()),
        "blocked": events.get("blocked", 0),
        "answered": events.get("answered", 0),
        "cache_hits": events.get("cache_hit", 0),
        "greetings": events.get("greeting", 0),
        "refusals": events.get("low_score_refusal", 0),
        "unfaithful": events.get("unfaithful", 0),
        "rate_limited": events.get("rate_limited", 0),
        "pii": events.get("pii_redacted_input", 0) + events.get("output_filtered", 0),
        "errors": events.get("error", 0),
    }


def cache_stats() -> dict:
    if not CACHE_DB.exists():
        return {"count": 0}
    conn = sqlite3.connect(str(CACHE_DB))
    try:
        n = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        return {"count": n}
    finally:
        conn.close()


def load_eval() -> dict | None:
    if EVAL_CACHE.exists():
        return json.loads(EVAL_CACHE.read_text(encoding="utf-8"))
    return None


# --- eval runner (needs exclusive Qdrant; run in background thread) ---
_eval_running = False


def _run_eval() -> None:
    global _eval_running
    _eval_running = True
    try:
        from eval_retrieval import GOLDEN, precision_at_k, recall_at_k, K_VALUES
        from retrieval import HybridRetriever

        retriever = HybridRetriever()
        totals = {k: {"p": 0.0, "r": 0.0} for k in K_VALUES}
        rows = []
        for q, expected in GOLDEN:
            hits = retriever.search(q, k=max(K_VALUES), mode="hybrid", rerank=True)
            row = {"q": q, "expected": expected}
            for k in K_VALUES:
                p = precision_at_k(hits, expected, k)
                r = recall_at_k(hits, expected, k)
                totals[k]["p"] += p
                totals[k]["r"] += r
                row[f"P@{k}"] = round(p, 3)
                row[f"R@{k}"] = round(r, 3)
            rows.append(row)
        n = len(GOLDEN)
        averages = {
            f"P@{k}": round(totals[k]["p"] / n, 3) for k in K_VALUES
        } | {f"R@{k}": round(totals[k]["r"] / n, 3) for k in K_VALUES}
        payload = {"rows": rows, "averages": averages, "n": n}
        EVAL_CACHE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as e:
        # Keep prior good results; surface the error separately
        err_path = BASE / "db" / "eval_error.txt"
        err_path.write_text(str(e), encoding="utf-8")
    finally:
        _eval_running = False


# --- API ---


@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(500)
def _api_error(e):
    from flask import request as _req

    if _req.path.startswith("/api/"):
        code = getattr(e, "code", 500)
        return jsonify({"error": getattr(e, "description", str(e))}), code
    return e


@app.get("/api/stats")
def api_stats():
    try:
        rows = load_audit()
        return jsonify(
            {
                "summary": audit_summary(rows),
                "cache": cache_stats(),
                "eval": load_eval(),
                "eval_running": _eval_running,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.get("/api/logs")
def api_logs():
    try:
        limit = request.args.get("limit", 200, type=int)
        rows = load_audit(limit=limit)
        rows.reverse()  # newest first
        return jsonify(rows)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.post("/api/eval/run")
def api_eval_run():
    global _eval_running
    if _eval_running:
        return jsonify({"error": "eval already running"}), 409
    # Eval needs Qdrant exclusively — only works when main app is stopped
    t = threading.Thread(target=_run_eval, daemon=True)
    t.start()
    return jsonify({"started": True})


# --- page ---

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Monitor</title>
<style>
  :root {
    --bg:#0f1117; --panel:#171a23; --border:#2a2f3d; --text:#e6e9f0;
    --muted:#8b93a7; --gold:#d4af37; --ok:#3dd68c; --warn:#f5a623;
    --bad:#ff6b6b; --info:#5b9dff;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:ui-monospace,Consolas,monospace; background:var(--bg); color:var(--text); min-height:100vh; }
  header {
    background:var(--panel); border-bottom:1px solid var(--border);
    padding:14px 24px; display:flex; align-items:center; gap:16px; flex-wrap:wrap;
  }
  header h1 { color:var(--gold); font-size:1.1rem; font-weight:600; }
  header a { color:var(--info); text-decoration:none; font-size:.8rem; }
  header a:hover { text-decoration:underline; }
  .spacer { flex:1; }
  .auto { font-size:.75rem; color:var(--muted); }
  main { padding:20px 24px; max-width:1200px; margin:0 auto; display:flex; flex-direction:column; gap:20px; }
  .cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(140px,1fr)); gap:12px; }
  .card {
    background:var(--panel); border:1px solid var(--border); border-radius:10px;
    padding:14px 16px;
  }
  .card .label { font-size:.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
  .card .value { font-size:1.6rem; font-weight:700; margin-top:4px; }
  .card .value.ok { color:var(--ok); } .card .value.warn { color:var(--warn); }
  .card .value.bad { color:var(--bad); } .card .value.info { color:var(--info); }
  .card .value.gold { color:var(--gold); }
  section { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  section h2 { font-size:.85rem; color:var(--gold); margin-bottom:12px; font-weight:600; }
  table { width:100%; border-collapse:collapse; font-size:.78rem; }
  th { text-align:left; color:var(--muted); font-weight:500; padding:6px 8px; border-bottom:1px solid var(--border); }
  td { padding:6px 8px; border-bottom:1px solid #1e2230; vertical-align:top; }
  tr:hover td { background:#1b1f2b; }
  .ev { display:inline-block; padding:1px 7px; border-radius:999px; font-size:.7rem; }
  .ev.answered, .ev.cache_hit, .ev.greeting { background:#123528; color:var(--ok); }
  .ev.blocked, .ev.low_score_refusal, .ev.rate_limited { background:#3a2a12; color:var(--warn); }
  .ev.unfaithful, .ev.error, .ev.circuit_open { background:#3a1518; color:var(--bad); }
  .ev.pii_redacted_input, .ev.output_filtered { background:#122a3a; color:var(--info); }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
  @media (max-width:800px){ .grid2 { grid-template-columns:1fr; } }
  .bars { display:flex; flex-direction:column; gap:6px; font-size:.78rem; }
  .bar-row { display:grid; grid-template-columns:160px 1fr 50px; gap:8px; align-items:center; }
  .bar-track { background:#1e2230; border-radius:4px; height:14px; overflow:hidden; }
  .bar-fill { height:100%; background:var(--gold); border-radius:4px; }
  .muted { color:var(--muted); font-size:.75rem; }
  button {
    background:var(--gold); color:#111; border:none; border-radius:6px;
    padding:6px 14px; font-weight:700; cursor:pointer; font-family:inherit; font-size:.78rem;
  }
  button:disabled { opacity:.5; cursor:wait; }
  .tag { font-size:.7rem; color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>&#9881; RAG Monitor</h1>
  <a href="http://127.0.0.1:5000/">← Chat UI</a>
  <div class="spacer"></div>
  <span class="auto">auto-refresh 5s</span>
  <button id="evalBtn" onclick="runEval()">Run accuracy eval</button>
</header>
<main>
  <div class="cards" id="cards"></div>

  <div class="grid2">
    <section>
      <h2>Event breakdown</h2>
      <div class="bars" id="events"></div>
    </section>
    <section>
      <h2>Retrieval accuracy <span class="tag" id="evalTag"></span></h2>
      <div id="evalBox" class="muted">No eval results yet — click "Run accuracy eval".</div>
      <div class="muted" style="margin-top:8px">Note: eval needs exclusive Qdrant access — stop the chat app first if it fails.</div>
    </section>
  </div>

  <section>
    <h2>Audit log <span class="tag" id="logCount"></span></h2>
    <div style="max-height:420px; overflow:auto">
      <table>
        <thead><tr><th>Time</th><th>Event</th><th>Query</th><th>Detail</th></tr></thead>
        <tbody id="logs"></tbody>
      </table>
    </div>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

async function jget(url) {
  const r = await fetch(url);
  const ct = (r.headers.get('content-type') || '');
  if (!ct.includes('application/json')) {
    const t = await r.text();
    throw new Error(`Expected JSON from ${url} (got ${r.status}): ${t.slice(0,120)}`);
  }
  return r.json();
}

async function refresh() {
  try {
    const [s, logs] = await Promise.all([
      jget('/api/stats'),
      jget('/api/logs?limit=300'),
    ]);
    renderCards(s);
    renderEvents(s.summary);
    renderEval(s.eval, s.eval_running);
    renderLogs(logs);
  } catch (e) {
    console.error(e);
    const el = document.getElementById('logCount');
    if (el) el.textContent = `update error: ${e.message}`;
  }
}

function renderCards(s) {
  const x = s.summary, c = s.cache;
  const items = [
    ['Total events', x.total, 'gold'],
    ['Answered', x.answered, 'ok'],
    ['Cache hits', x.cache_hits, 'info'],
    ['Greetings', x.greetings, 'ok'],
    ['Blocked', x.blocked, 'warn'],
    ['Refusals', x.refusals, 'warn'],
    ['Unfaithful', x.unfaithful, 'bad'],
    ['Rate limited', x.rate_limited, 'warn'],
    ['PII filtered', x.pii, 'info'],
    ['Errors', x.errors, 'bad'],
    ['Cache entries', c.count, 'info'],
  ];
  $('cards').innerHTML = items.map(([l, v, cls]) =>
    `<div class="card"><div class="label">${l}</div><div class="value ${cls}">${v}</div></div>`
  ).join('');
}

function renderEvents(ev) {
  const entries = Object.entries(ev.events);
  const max = Math.max(1, ...entries.map(([, v]) => v));
  $('events').innerHTML = entries.length
    ? entries.map(([k, v]) =>
        `<div class="bar-row"><span>${esc(k)}</span><div class="bar-track"><div class="bar-fill" style="width:${(v/max*100).toFixed(1)}%"></div></div><span>${v}</span></div>`
      ).join('')
    : '<div class="muted">No events yet.</div>';
}

function renderEval(ev, running) {
  if (running) { $('evalTag').textContent = 'running…'; return; }
  if (!ev) { $('evalTag').textContent = ''; return; }
  if (ev.error) {
    $('evalTag').textContent = '';
    $('evalBox').innerHTML = `<span style="color:var(--bad)">Eval failed: ${esc(ev.error)}</span>`;
    return;
  }
  $('evalTag').textContent = `n=${ev.n}`;
  const a = ev.averages;
  const keys = ['P@1','R@1','P@3','R@3','P@5','R@5'];
  $('evalBox').innerHTML =
    `<div class="cards" style="grid-template-columns:repeat(3,1fr)">` +
    keys.map(k => `<div class="card"><div class="label">${k}</div><div class="value gold">${(a[k]*100).toFixed(1)}%</div></div>`).join('') +
    `</div>` +
    `<div style="max-height:200px;overflow:auto;margin-top:10px"><table><thead><tr><th>Question</th><th>Expected</th><th>P@1</th><th>R@3</th></tr></thead><tbody>` +
    ev.rows.map(r => `<tr><td>${esc(r.q)}</td><td>${esc(r.expected)}</td><td>${r['P@1']}</td><td>${r['R@3']}</td></tr>`).join('') +
    `</tbody></table></div>`;
}

function renderLogs(rows) {
  $('logCount').textContent = `(${rows.length} newest first)`;
  $('logs').innerHTML = rows.map(r => {
    let detail = '';
    if (r.reason) detail = r.reason;
    else if (r.similarity != null) detail = `sim=${r.similarity} ← ${r.matched_query || ''}`;
    else if (r.faith_score != null) detail = `faith=${r.faith_score}`;
    else if (r.top_rerank_score != null) detail = `rerank=${r.top_rerank_score}`;
    else if (r.error) detail = r.error;
    else if (r.types) detail = r.types.join(', ');
    else if (r.n_sources != null) detail = `sources=${r.n_sources} faith=${r.faithfulness ?? '-'}`;
    return `<tr><td class="muted">${esc(r.ts)}</td><td><span class="ev ${esc(r.event)}">${esc(r.event)}</span></td><td>${esc(r.query || '')}</td><td class="muted">${esc(detail)}</td></tr>`;
  }).join('');
}

async function runEval() {
  const b = $('evalBtn'); b.disabled = true; b.textContent = 'Running…';
  try {
    const r = await fetch('/api/eval/run', {method:'POST'});
    const ct = (r.headers.get('content-type') || '');
    if (!ct.includes('application/json')) {
      const t = await r.text();
      throw new Error(`Server returned ${r.status}: ${t.slice(0,100)}`);
    }
    const d = await r.json();
    if (d.error) alert(d.error);
    setTimeout(refresh, 1000);
  } catch (e) {
    alert('Eval failed to start: ' + e.message);
  } finally {
    setTimeout(() => { b.disabled = false; b.textContent = 'Run accuracy eval'; }, 3000);
  }
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>"""


@app.get("/")
def index():
    return render_template_string(PAGE)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
