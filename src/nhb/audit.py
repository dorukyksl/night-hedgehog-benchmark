"""Blind check of the test labels: is a hedgehog visible in this picture?

Many frames carry the label of a whole camera burst, so the animal may already
have left. `python -m nhb.audit` opens a local page that shows the night test
frames labelled hedgehog, mixed with some that are not, in random order and
without label, file name or model score. Answers go to benchmark/audit.csv.
"""
import csv
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

from . import config as C
from .frames import manifest

OUT = C.ROOT / "benchmark" / "audit.csv"
ANSWERS = ("yes", "no", "unsure")

PAGE = """<!doctype html><meta charset=utf-8><title>Kirpi var mı?</title>
<style>body{margin:0;background:#111;color:#eee;font:16px system-ui;text-align:center}
img{width:min(96vw,1150px);display:block;margin:12px auto;background:#000}
button{font:inherit;padding:.7em 1.3em;margin:.2em;border-radius:8px;border:1px solid #666;background:#222;color:#eee}
input{vertical-align:middle;width:160px}</style>
<div id=n style="padding-top:12px"></div><img id=i>
<div><button onclick="a('yes')">Evet, kirpi görüyorum (E)</button>
<button onclick="a('no')">Hayır (H)</button><button onclick="a('unsure')">Emin değilim (B)</button>
<button onclick="back()">Geri (←)</button>
<label>Parlaklık <input type=range id=b min=50 max=400 value=100 oninput="i.style.filter=`brightness(${b.value}%)`"></label></div>
<script>
let q=[],k=0,busy=true;const i=document.getElementById('i'),b=document.getElementById('b'),n=document.getElementById('n');
fetch('/todo').then(r=>r.json()).then(d=>{q=d.ids;k=0;show()});
// No answer is taken while the last one is being saved or the next picture is loading.
i.onload=()=>{busy=false};
function show(){busy=true;if(k>=q.length){n.textContent='Bitti, teşekkürler. Pencereyi kapatabilirsin.';i.removeAttribute('src');return}
 n.textContent=`Kalan: ${q.length-k}`;i.src='/img/'+q[k]}
function a(v){if(busy||k>=q.length)return;busy=true;
 fetch('/answer',{method:'POST',body:JSON.stringify({id:q[k],answer:v})}).then(r=>{if(!r.ok)throw 0;k++;show()})
 .catch(()=>{busy=false;alert('Kaydedilemedi, tekrar dene')})}
function back(){if(k>0&&(!busy||k>=q.length)){k--;show()}}
const keys={e:()=>a('yes'),h:()=>a('no'),b:()=>a('unsure'),arrowleft:back};
onkeydown=e=>{const f=keys[e.key.toLowerCase()];if(!f||e.repeat||e.metaKey||e.ctrlKey||e.altKey)return;
 e.preventDefault();f()}
</script>"""


def queue(decoys=120):
    m = manifest()
    m = m[m.night & m.split.isin(["test", "heldout"]) & ~m.fresh]
    pos, neg = m[m.label == C.POSITIVE], m[m.label != C.POSITIVE]
    mix = pd.concat([pos, neg.sample(min(decoys, len(neg)), random_state=C.SEED)])
    return list(mix.sample(frac=1, random_state=C.SEED).id)


def answers():
    """Latest answer per frame."""
    if not OUT.exists():
        return {}
    with open(OUT, newline="") as f:
        return {r["id"]: r["answer"] for r in csv.DictReader(f)}


def save(frame, answer):
    new = not OUT.exists()
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "answer"])
        w.writerow([frame, answer])


class Handler(BaseHTTPRequestHandler):
    ids = ()

    def reply(self, body, kind="text/html; charset=utf-8", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(PAGE.encode())
        elif self.path == "/todo":
            done = answers()
            self.reply(json.dumps({"ids": [i for i in self.ids if i not in done]}).encode(), "application/json")
        elif self.path.startswith("/img/") and self.path[5:] in self.ids:
            self.reply((C.DATA / "frames" / f"{self.path[5:]}.jpg").read_bytes(), "image/jpeg")
        else:
            self.reply(b"not found", code=404)

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/answer" or d.get("id") not in self.ids or d.get("answer") not in ANSWERS:
            return self.reply(b"bad request", code=400)
        save(d["id"], d["answer"])
        self.reply(b"ok")

    def log_message(self, *a):
        pass


def main(port=8765):
    Handler.ids = tuple(queue())
    left = len(set(Handler.ids) - set(answers()))
    print(f"{left} frames left. http://localhost:{port}  (Ctrl+C stops, progress is kept)", flush=True)
    webbrowser.open(f"http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
