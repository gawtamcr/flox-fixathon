#!/usr/bin/env python3
"""Live generation demo (runs on the GPU VM): prompt suggestions -> brand-new AI call from our fine-tuned models.

  cd ~/work/Fixathon && TF_VAE=... python Code/gen/live_demo.py --port 7862
No extra dependencies: Python's built-in HTTP server + the TangoFlux env. Models load once:
  deer + wolf: ../ckpt/ft1_e10 (final deer/wolf model)   birds: ../ckpt/birds6_e3 (6-species model, epoch 3)
Every output is SYNTHETIC (file name + page label). One generation at a time (GPU lock).
"""
from __future__ import annotations

import argparse
import json
import random
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code" / "gen"))
from tf_local import generate_seeded, load_tangoflux  # noqa: E402

OUT = ROOT.parent / "live_out"
BIRDS = {"canada goose", "jackdaw", "hooded crow"}
# suggestions in the training caption format (what the fine-tuned models understand best)
SUGGEST = [
    "roe deer | alarm bark | count: 1 | call length: 0.4 s | distance: near | background: quiet",
    "roe deer | alarm bark | count: 3 | interval: 2.0 s | call length: 0.4 s | distance: near | background: quiet",
    "roe deer | alarm bark | count: 5 | interval: 1.0 s | call length: 0.4 s | distance: far | background: quiet",
    "red deer | alarm bark | count: 2 | interval: 1.5 s | call length: 0.4 s | distance: near | background: quiet",
    "grey wolf | howl | count: 1 | call length: 2.5 s | distance: near | background: quiet",
    "grey wolf | howl | count: 3 | call length: 2.5 s | distance: far | background: quiet",
    "canada goose | honk | count: 4 | interval: 0.5 s | call length: 0.1 s | distance: near | background: quiet",
    "hooded crow | caw | count: 3 | interval: 1.0 s | call length: 0.4 s | distance: near | background: quiet",
    "jackdaw | chak call | count: 2 | interval: 0.5 s | call length: 0.1 s | distance: near | background: quiet",
]
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Djurovision live</title><style>
:root{--bg:#f6f4ee;--card:#fff;--ink:#1b2220;--muted:#5a6561;--line:#e2ded3;--accent:#b8561a;--syn:#a3402a}
@media (prefers-color-scheme:dark){:root{--bg:#0e1412;--card:#151d1a;--ink:#e8ece9;--muted:#9ba7a2;--line:#27322e;--accent:#f0904a;--syn:#ef8a72}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,sans-serif}
.w{max-width:860px;margin:0 auto;padding:28px 16px}h1{margin:0 0 4px;font-size:2rem}h1 em{font-style:italic}
.sub{color:var(--muted);margin:0 0 18px}.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 12px}
.chips button{font:13px ui-monospace,Menlo,monospace;padding:6px 10px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer;text-align:left}
.chips button:hover{border-color:var(--accent)}textarea{width:100%;min-height:64px;font:14px ui-monospace,Menlo,monospace;padding:10px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
.go{margin-top:10px;font:inherit;font-weight:700;padding:11px 22px;border:0;border-radius:999px;background:var(--accent);color:#fff;cursor:pointer}
.go[disabled]{opacity:.5;cursor:wait}.st{color:var(--muted);font-size:.9rem;margin:8px 0}
.res{display:flex;flex-direction:column;gap:10px;margin-top:14px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
.badge{display:inline-block;font:700 11px ui-monospace,Menlo,monospace;letter-spacing:.06em;color:#fff;background:var(--syn);padding:2px 7px;border-radius:5px;margin-right:6px}
.meta{color:var(--muted);font-size:.82rem;margin-top:4px;overflow-wrap:anywhere}audio{width:100%;margin-top:6px}
</style></head><body><div class="w">
<h1><em>Djur</em>ovision · live</h1>
<p class="sub">Pick a suggestion or edit the tags, then generate. Every click is a <b>brand-new</b> call from our fine-tuned model, made on our GPU right now (~5 s). All output is AI-generated (SYNTHETIC).</p>
<div class="chips" id="chips"></div>
<textarea id="p" aria-label="Prompt (tags)"></textarea>
<button class="go" id="go">Generate</button><div class="st" id="st"></div>
<div class="res" id="res"></div></div>
<script>
const S = __SUGGEST__;
const p = document.getElementById('p'), go = document.getElementById('go'), st = document.getElementById('st'), res = document.getElementById('res');
p.value = S[1];
S.forEach(s => { const b = document.createElement('button'); b.textContent = s.split(' | ').slice(0, 4).join(' | ');
  b.title = s; b.onclick = () => { p.value = s; }; document.getElementById('chips').appendChild(b); });
let n = 0;
go.onclick = async () => {
  go.disabled = true; st.textContent = 'Generating on the GPU…'; const t0 = performance.now();
  try {
    const r = await fetch('generate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({prompt: p.value})});
    const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status);
    n++; const c = document.createElement('div'); c.className = 'card';
    c.innerHTML = '<span class="badge">SYNTHETIC</span><b>Variant ' + n + '</b> · ' + j.species +
      '<audio controls autoplay src="' + j.audio + '"></audio><div class="meta">' + j.prompt + '<br>model: ' + j.model +
      ' · seed ' + j.seed + ' · ' + j.seconds + ' s on GPU</div>';
    res.prepend(c); st.textContent = 'Done in ' + ((performance.now() - t0) / 1000).toFixed(1) + ' s. Click again for another variant.';
  } catch (e) { st.textContent = 'Error: ' + e.message; }
  go.disabled = false;
};
</script></body></html>"""


class Demo:
    def __init__(self) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        t = time.time()
        self.models = {"mammal": load_tangoflux(str(ROOT.parent / "ckpt" / "ft1_e10")),
                       "bird": load_tangoflux(str(ROOT.parent / "ckpt" / "birds6_e3"))}
        self.label = {"mammal": "fine-tuned deer/wolf model (ft1 epoch 10)", "bird": "fine-tuned 6-species model (epoch 3)"}
        self.lock = threading.Lock()
        print(f"models loaded in {time.time() - t:.0f} s", flush=True)

    def generate(self, prompt: str) -> dict:
        prompt = " ".join(prompt.split())[:300]
        species = prompt.split("|")[0].strip().lower()
        kind = "bird" if species in BIRDS else "mammal"
        count = 2
        for part in prompt.split("|"):
            if part.strip().startswith("count:"):
                try:
                    count = int(part.split(":")[1])
                except ValueError:
                    pass
        dur = 10.0 if "howl" in prompt else float(min(10, max(4, 1.5 * count + 2.5)))
        seed = random.randrange(1_000_000)
        tfi = self.models[kind]
        t = time.time()
        with self.lock:
            wave = generate_seeded(tfi, prompt, steps=50, duration=dur, guidance_scale=4.5, seed=seed)
        y = wave.float().mean(0).numpy() if wave.ndim > 1 else wave.float().numpy()
        nz = np.flatnonzero(np.abs(y) > 1e-3)
        y = y[: nz[-1] + int(0.3 * 44100)] if len(nz) else y
        y = y / (np.abs(y).max() + 1e-9) * 10 ** (-1 / 20)
        name = f"SYNTHETIC_live_{species.replace(' ', '-')}_{int(time.time())}_s{seed}.wav"
        sf.write(OUT / name, y, int(tfi.vae.config.sampling_rate), subtype="PCM_16")
        return {"audio": f"audio/{name}", "prompt": prompt, "species": species, "model": self.label[kind], "seed": seed,
                "seconds": round(time.time() - t, 1)}


DEMO: Demo | None = None


class H(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # CORS preflight
        self._send(204, b"", "text/plain")

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.replace("__SUGGEST__", json.dumps(SUGGEST)).encode(), "text/html; charset=utf-8")
        elif self.path == "/health":
            self._send(200, json.dumps({"ok": True, "suggestions": SUGGEST}).encode(), "application/json")
        elif self.path.startswith("/audio/"):
            f = OUT / Path(self.path).name
            if f.exists() and f.name.startswith("SYNTHETIC_"):
                self._send(200, f.read_bytes(), "audio/wav")
            else:
                self._send(404, b"not found", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/generate":
            self._send(404, b"not found", "text/plain")
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            out = DEMO.generate(str(body.get("prompt") or SUGGEST[1]))
            scheme = getattr(self.server, "scheme", "http")
            out["audio_url"] = f"{scheme}://{self.headers.get('Host', '')}/{out['audio']}"  # absolute, for other sites
            self._send(200, json.dumps(out).encode(), "application/json")
        except Exception as e:  # report, keep serving
            self._send(500, json.dumps({"error": str(e)[:200]}).encode(), "application/json")

    def log_message(self, fmt, *args) -> None:
        print(time.strftime("%H:%M:%S"), fmt % args, flush=True)


def main() -> None:
    global DEMO
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7862)
    ap.add_argument("--https-port", type=int, default=0, help="also serve https here (for https sites such as Lovable)")
    ap.add_argument("--cert", default=None)
    ap.add_argument("--key", default=None)
    a = ap.parse_args()
    DEMO = Demo()
    if a.https_port and a.cert and a.key:
        hs = ThreadingHTTPServer(("0.0.0.0", a.https_port), H)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(a.cert, a.key)
        hs.socket = ctx.wrap_socket(hs.socket, server_side=True)
        hs.scheme = "https"
        threading.Thread(target=hs.serve_forever, daemon=True).start()
        print(f"serving https on 0.0.0.0:{a.https_port}", flush=True)
    print(f"serving on 0.0.0.0:{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
