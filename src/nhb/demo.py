"""Try the int8 network by hand: `python -m nhb.demo` opens a local page (in Turkish).

It shows night test pictures, or a picture of your own, with the decision and
the grid cells that caused it. Nothing leaves the computer.
"""
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps

from . import config as C
from .frames import H, W, load, manifest, normalise
from .quantize import INT8

CELLS = "/Flatten_output_0_DequantizeLinear_Output"     # grid scores just before the soft maximum
ROWS, COLS = H // 16, W // 16
MAX_UPLOAD = 40_000_000

PAGE = """<!doctype html><html lang=tr><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Kirpi modeli</title>
<style>
body{margin:0;background:#111;color:#eee;font:16px/1.45 system-ui}main{max-width:min(900px,105vh);margin:0 auto;padding:16px}
h1{font-size:20px;margin:0 0 10px}.row{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
button,label.b{font:inherit;padding:.55em 1em;border-radius:8px;border:1px solid #666;background:#222;color:#eee;cursor:pointer}
button:hover,label.b:hover{background:#333}button:focus-visible,input:focus-visible+span{outline:2px solid #6af}
#box{position:relative;background:#000;border-radius:8px;overflow:hidden;aspect-ratio:1.6}
#box img,#box canvas{position:absolute;inset:0;width:100%;height:100%}#box.drop{outline:3px dashed #6af}
#v{font-size:26px;font-weight:700;margin:14px 0 2px}#t{color:#bbb;min-height:1.5em}
#bar{position:relative;height:12px;background:#333;border-radius:6px;margin:14px 0 4px}
#fill{position:absolute;inset:0 auto 0 0;border-radius:6px;background:#888}#mark{position:absolute;top:-5px;bottom:-5px;width:3px;background:#fff}
.s{color:#aaa;font-size:14px}input[type=file]{position:absolute;opacity:0;width:1px;height:1px}
</style><main><h1>Model bu resimde kirpi görüyor mu?</h1>
<div class=row><button data-k=hedgehog>Kirpi</button><button data-k=animal>Başka hayvan</button><button data-k=empty>Boş resim</button>
<button data-k=missed>Modelin kaçırdıkları</button><label class=b><input type=file id=f accept="image/*"><span>Kendi resmim</span></label></div>
<div id=box><img id=i alt=""><canvas id=c width=COLS height=ROWS></canvas></div>
<div id=v>&nbsp;</div><div id=t></div>
<div id=bar><div id=fill></div><div id=mark></div></div><div class=s id=p></div>
<div class=row><label class=s><input type=checkbox id=h checked> Modelin baktığı yeri turuncu göster</label></div>
<p class=s>Resimler modelin eğitimde görmediği gece resimleri. Etiketlerin bir kısmı yanlış olabilir. Kendi resmini buraya sürükleyebilirsin.
Model gece görüşlü (kızılötesi) resimler için eğitildi, gündüz fotoğraflarında güvenilir değil.</p></main>
<script>
const $=x=>document.getElementById(x),names={hedgehog:'kirpi',cat:'kedi',rabbit:'tavşan',rat:'sıçan',possum:'opossum',empty:'boş'};
let turn=0;
function draw(d){const g=$('c').getContext('2d'),m=g.createImageData(COLS,ROWS);
 d.cells.forEach((s,k)=>{const a=1/(1+Math.exp(-(s-d.threshold+1)*1.5));m.data.set([255,140,0,a>.15?a*170:0],k*4)});g.putImageData(m,0,0)}
function show(d,src){$('i').src=src;draw(d);
 $('v').textContent=d.stop?'DUR: kirpi gördü':'DEVAM: kirpi görmedi';$('v').style.color=d.stop?'#ffa733':'#7cc4ff';
 const hog=d.label==='hedgehog';
 $('t').textContent=!d.label?'Kendi resmin, model bunun gibi kırpılmış ve gri halini gördü.':
  'Etiket: '+names[d.label]+'. '+(hog?(d.stop?'Model doğru bildi.':'Model kirpiyi kaçırdı.'):(d.stop?'Gereksiz durma.':'Model doğru bildi.'));
 const pos=x=>100*Math.min(1,Math.max(0,(x+8)/14));$('fill').style.width=pos(d.score)+'%';$('fill').style.background=d.stop?'#ffa733':'#7cc4ff';
 $('mark').style.left=pos(d.threshold)+'%';$('p').textContent='Puan '+d.score.toFixed(1)+', durma eşiği '+d.threshold.toFixed(1)+' (beyaz çizgi). Puan eşiği geçerse robot durur.'}
function fail(m){$('v').textContent=m;$('v').style.color='#eee';$('t').textContent=''}
async function pick(k){const n=++turn;try{const r=await fetch('/pick?'+k);if(!r.ok)throw 0;const d=await r.json();if(n===turn)show(d,'/img/'+d.id)}
 catch{if(n===turn)fail('Sayfa çalışmıyor, sunucu kapanmış olabilir.')}}
async function own(file){if(!file)return;const n=++turn;let b;
 try{const p=await createImageBitmap(file,{imageOrientation:'from-image'}),r=RATIO,w=Math.min(p.width,p.height*r),h=w/r;
  const c=Object.assign(document.createElement('canvas'),{width:1040,height:Math.round(1040/r)});
  c.getContext('2d').drawImage(p,(p.width-w)/2,(p.height-h)/2,w,h,0,0,c.width,c.height);b=await new Promise(q=>c.toBlob(q,'image/jpeg',.92))}
 catch{return fail('Bu dosya açılamadı. JPG ya da PNG dene.')}
 try{const r=await fetch('/own',{method:'POST',body:b});if(!r.ok)throw 0;const d=await r.json();if(n===turn)show(d,URL.createObjectURL(b))}
 catch{fail('Model bu resmi okuyamadı.')}}
document.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>pick(b.dataset.k));
$('f').onchange=e=>{own(e.target.files[0]);e.target.value=''};$('h').onchange=()=>$('c').hidden=!$('h').checked;
ondragover=e=>{e.preventDefault();$('box').classList.add('drop')};ondragleave=()=>$('box').classList.remove('drop');
ondrop=e=>{e.preventDefault();$('box').classList.remove('drop');own(e.dataTransfer.files[0])};
pick('hedgehog');
</script></html>"""


class Model:
    def __init__(self):
        m = onnx.load(INT8)
        m.graph.output.append(onnx.helper.make_tensor_value_info(CELLS, onnx.TensorProto.FLOAT, None))
        self.s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        res = json.loads((C.RESULTS / "summary.json").read_text())
        self.threshold = res["hedgehog"]["int8"][f"{C.PRIMARY_IDLE:g}"]["threshold"]

    def __call__(self, grey):
        score, cells = self.s.run(["score", CELLS], {"x": normalise(grey[None])})
        score = float(score[0, 0])
        return dict(score=score, threshold=self.threshold, stop=score >= self.threshold,
                    cells=[round(float(c), 2) for c in cells.reshape(ROWS * COLS)])


def pictures():
    """Night pictures the network was not trained on, by button."""
    m = manifest()
    m = m[m.night & m.split.isin(["test", "heldout"])].merge(pd.read_parquet(C.DATA / "scores_int8.parquet"), on="id")
    hog = m.label == C.POSITIVE
    return m.set_index("id").label.to_dict(), {
        "hedgehog": list(m.id[hog]), "empty": list(m.id[m.label == "empty"]),
        "animal": list(m.id[~hog & (m.label != "empty")]),
        "missed": list(m.id[hog & (m.score < Model().threshold)])}


class Handler(BaseHTTPRequestHandler):
    model, labels, groups = None, {}, {}
    rng = np.random.default_rng()

    def reply(self, body, kind="text/html; charset=utf-8", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/":
            page = PAGE.replace("COLS", str(COLS)).replace("ROWS", str(ROWS)).replace("RATIO", str(W / H))
            self.reply(page.encode())
        elif path == "/pick" and self.groups.get(query):
            i = str(self.rng.choice(self.groups[query]))
            self.reply(json.dumps(dict(self.model(load([i])[0]), id=i, label=self.labels[i])).encode(), "application/json")
        elif path.startswith("/img/") and path[5:] in self.labels:
            self.reply((C.DATA / "frames" / f"{path[5:]}.jpg").read_bytes(), "image/jpeg")
        else:
            self.reply(b"not found", code=404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if self.path != "/own" or not 0 < n <= MAX_UPLOAD:
            return self.reply(b"bad request", code=400)
        try:
            with Image.open(io.BytesIO(self.rfile.read(n))) as im:
                grey = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((W, H), Image.BILINEAR))
        except (OSError, ValueError, Image.DecompressionBombError):
            return self.reply(b"not a picture", code=400)
        self.reply(json.dumps(self.model(grey)).encode(), "application/json")

    def log_message(self, *a):
        pass


def main(port=8767):
    Handler.model = Model()
    Handler.labels, Handler.groups = pictures()
    print({k: len(v) for k, v in Handler.groups.items()}, f"http://localhost:{port}  (Ctrl+C stops)", flush=True)
    webbrowser.open(f"http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
