#pragma once

static const char* BILGE_UI_HTML = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>bilge-amd — Bilge-9B Local Engine</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --user:#1f6feb22; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); height:100vh; display:flex; flex-direction:column; }
  header { padding:12px 18px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; background:var(--panel); }
  header h1 { margin:0; font-size:16px; font-weight:600; }
  header .controls { display:flex; gap:10px; align-items:center; font-size:13px; color:var(--muted); }
  header select, header input, header button { background:var(--bg); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:4px 8px; font-size:13px; }
  header button:hover { border-color:var(--accent); cursor:pointer; }
  #chat { flex:1; overflow-y:auto; padding:18px; display:flex; flex-direction:column; gap:12px; max-width:920px; width:100%; margin:0 auto; }
  .msg { padding:12px 14px; border-radius:10px; border:1px solid var(--border); white-space:pre-wrap; line-height:1.5; font-size:14px; }
  .msg.user { background:var(--user); border-color:#1f6feb55; align-self:flex-end; max-width:85%; }
  .msg.assistant { background:var(--panel); align-self:stretch; }
  .meta { font-size:11px; color:var(--muted); margin-top:6px; }
  footer { border-top:1px solid var(--border); padding:12px 18px; background:var(--panel); }
  .input-row { max-width:920px; margin:0 auto; display:flex; gap:10px; }
  textarea { flex:1; background:var(--bg); color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-size:14px; resize:none; height:52px; font-family:inherit; }
  #send { background:var(--accent); color:#0d1117; border:none; border-radius:8px; padding:0 18px; font-weight:600; cursor:pointer; }
</style>
</head>
<body>
<header>
  <h1>bilge-amd · Bilge-9B (AMD Zen 5 AVX-512)</h1>
  <div class="controls">
    <label>Mode <select id="mode"><option value="complete">Completion (Base)</option><option value="chat">Chat (ChatML)</option></select></label>
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.6" style="width:58px"/></label>
    <label>Max <input id="maxt" type="number" step="64" min="16" max="8192" value="256" style="width:72px"/></label>
    <button id="clear">Clear</button>
  </div>
</header>
<div id="chat"></div>
<footer>
  <div class="input-row">
    <textarea id="inp" placeholder="Enter Turkish or English prompt... (Enter to send, Shift+Enter for newline)"></textarea>
    <button id="send">Send</button>
  </div>
</footer>
<script>
const chat = document.getElementById('chat');
const inp = document.getElementById('inp');
let history = [];
let busy = false;

function addMsg(role, text) {
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.textContent = text;
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

document.getElementById('clear').onclick = () => { history = []; chat.innerHTML = ''; };

async function send() {
  if (busy) return;
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  busy = true;
  addMsg('user', text);
  const out = addMsg('assistant', '');
  const meta = document.createElement('div');
  meta.className = 'meta';
  out.appendChild(meta);

  const mode = document.getElementById('mode').value;
  const temp = parseFloat(document.getElementById('temp').value || '0.6');
  const max_tokens = parseInt(document.getElementById('maxt').value || '256', 10);
  const t0 = performance.now();
  let tokCount = 0;
  let full = '';

  try {
    const endpoint = mode === 'chat' ? '/v1/chat/completions' : '/v1/completions';
    let payload;
    if (mode === 'chat') {
      history.push({role:'user', content:text});
      payload = {model:'bilge-9b', messages:history, temperature:temp, max_tokens, stream:true};
    } else {
      payload = {model:'bilge-9b', prompt:text, temperature:temp, max_tokens, stream:true};
    }
    const resp = await fetch(endpoint, {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (data === '[DONE]') continue;
        try {
          const j = JSON.parse(data);
          const ch = j.choices && j.choices[0];
          const delta = ch ? (ch.delta ? ch.delta.content : ch.text) : '';
          if (delta) {
            full += delta;
            tokCount++;
            out.firstChild ? (out.firstChild.nodeValue = full) : out.insertBefore(document.createTextNode(full), meta);
            const dt = (performance.now() - t0) / 1000;
            meta.textContent = `${tokCount} tok · ${(tokCount / Math.max(0.01, dt)).toFixed(1)} tok/s`;
            chat.scrollTop = chat.scrollHeight;
          }
        } catch {}
      }
    }
    if (mode === 'chat') history.push({role:'assistant', content:full});
  } catch (e) {
    meta.textContent = 'Error: ' + e;
  }
  busy = false;
}

document.getElementById('send').onclick = send;
inp.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
</script>
</body>
</html>
)HTML";
