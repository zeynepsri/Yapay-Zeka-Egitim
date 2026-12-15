"""
🎨 Çizimini Tahmin Eden Yapay Zekâ

    python egitim.py                       # modeli eğit (yoksa uygulama açılırken kendisi eğitir)
    uvicorn tahmin_uygulamasi:app --reload        # → http://127.0.0.1:8000

Uç noktalar:
    GET  /                Çizim sayfası
    GET  /saglik          Uygulama ayakta mı?
    GET  /siniflar        Tanınan şekiller
    POST /tahmin          {"resim": "data:image/png;base64,..."} → en olası 3 şekil
    POST /geri-bildirim   {"resim": ..., "dogru_sinif": "kalp"} → çizimi toplanan/ klasörüne kaydeder
"""
import base64
import binascii
import io
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from cizimler import EMOJILER, SINIFLAR, on_isle
from egitim import TOPLANAN, VARSAYILAN_YOL, egit, model_yukle

MODEL_YOLU = Path(os.environ.get("MODEL_YOLU", VARSAYILAN_YOL))
TOPLANAN_YOLU = Path(os.environ.get("TOPLANAN_YOLU", TOPLANAN))
log = logging.getLogger("cizim")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
DURUM = {}
EN_BUYUK_BAYT = 2_000_000


@asynccontextmanager
async def omur(app):
    if not MODEL_YOLU.exists():
        log.warning("Model yok, kısa bir eğitim yapılıyor (~30 sn)...")
        egit(MODEL_YOLU, sinif_basina=400, epok=4, rapor=False, defter=False, sessiz=True)
    DURUM["model"], DURUM["paket"] = model_yukle(MODEL_YOLU)
    log.info("Model yüklendi: %s", DURUM["paket"]["metrikler"])
    yield
    DURUM.clear()


app = FastAPI(title="Çizimini Tahmin Eden Yapay Zekâ", version="1.0.0", lifespan=omur)


class CizimIstegi(BaseModel):
    resim: str = Field(description="Tuvalin PNG hali, data URL ya da düz base64", min_length=10)


class GeriBildirim(CizimIstegi):
    dogru_sinif: str


def resmi_coz(veri: str) -> Image.Image:
    if veri.startswith("data:"):
        veri = veri.split(",", 1)[-1]
    try:
        bayt = base64.b64decode(veri, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(422, "Resim base64 olarak çözülemedi.")
    if len(bayt) > EN_BUYUK_BAYT:
        raise HTTPException(413, "Resim çok büyük.")
    try:
        return Image.open(io.BytesIO(bayt))
    except UnidentifiedImageError:
        raise HTTPException(422, "Bu bir resim dosyası değil.")


def tahmin_et(dizi: np.ndarray):
    with torch.no_grad():
        olasilik = torch.softmax(DURUM["model"](torch.tensor(dizi)[None, None]), dim=1)[0]
    sira = olasilik.argsort(descending=True)
    return [{"sinif": SINIFLAR[i], "emoji": EMOJILER[SINIFLAR[i]], "olasilik": round(olasilik[i].item(), 4)} for i in sira.tolist()]


@app.get("/saglik")
def saglik():
    return {"durum": "açık", "model_yuklu": "model" in DURUM, "metrikler": DURUM.get("paket", {}).get("metrikler")}


@app.get("/siniflar")
def siniflar():
    return [{"sinif": s, "emoji": EMOJILER[s]} for s in SINIFLAR]


@app.post("/tahmin")
def tahmin(istek: CizimIstegi):
    dizi = on_isle(resmi_coz(istek.resim))
    if dizi.max() == 0:
        raise HTTPException(422, "Tuval boş görünüyor, bir şey çiz! ✏️")
    sonuclar = tahmin_et(dizi)
    log.info("tahmin: %s %%%.0f", sonuclar[0]["sinif"], sonuclar[0]["olasilik"] * 100)
    onizleme = Image.fromarray((dizi * 255).astype(np.uint8)).resize((112, 112), Image.NEAREST)
    tampon = io.BytesIO()
    onizleme.save(tampon, format="PNG")
    return {"tahminler": sonuclar[:3], "emin_mi": sonuclar[0]["olasilik"] > 0.6,
            "modelin_gordugu": "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode()}


@app.post("/geri-bildirim")
def geri_bildirim(istek: GeriBildirim):
    if istek.dogru_sinif not in SINIFLAR:
        raise HTTPException(422, f"Bilinmeyen sınıf. Seçenekler: {SINIFLAR}")
    dizi = on_isle(resmi_coz(istek.resim))
    if dizi.max() == 0:
        raise HTTPException(422, "Boş tuval kaydedilmez.")
    klasor = TOPLANAN_YOLU / istek.dogru_sinif
    klasor.mkdir(parents=True, exist_ok=True)
    dosya = klasor / f"{datetime.now():%Y%m%d-%H%M%S-%f}.png"
    Image.fromarray((dizi * 255).astype(np.uint8)).save(dosya)
    toplam = sum(1 for _ in TOPLANAN_YOLU.glob("*/*.png"))
    return {"kaydedildi": True, "toplam_gercek_cizim": toplam,
            "mesaj": f"Teşekkürler! {toplam} gerçek çizim toplandı. 'python egitim.py' ile modeli yeniden eğitebilirsin."}


SAYFA = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Çizimini Tahmin Eden Yapay Zekâ</title>
<style>
  body { font-family: system-ui, sans-serif; background: #faf7f2; color: #222; max-width: 820px; margin: 24px auto; padding: 0 16px; }
  h1 { margin-bottom: 4px; } .alt { color: #666; margin-top: 0; }
  .izgara { display: flex; gap: 24px; flex-wrap: wrap; }
  canvas { background: #000; border-radius: 12px; touch-action: none; cursor: crosshair; box-shadow: 0 2px 10px #0003; }
  button { font-size: 16px; padding: 10px 16px; border: 0; border-radius: 8px; cursor: pointer; margin: 8px 6px 0 0; }
  .ana { background: #2d6cdf; color: #fff; } .ikincil { background: #ddd; }
  .cubuk { display: flex; align-items: center; gap: 8px; margin: 8px 0; }
  .cubuk .ad { width: 120px; } .cubuk .dolgu { height: 18px; background: #2d6cdf; border-radius: 4px; transition: width .3s; }
  #buyuk { font-size: 42px; min-height: 56px; }
  #gordugu { image-rendering: pixelated; border-radius: 6px; background: #000; }
  .sinif-listesi { color: #666; font-size: 14px; } select { font-size: 15px; padding: 6px; }
  #geri { display: none; margin-top: 12px; padding: 12px; background: #fff3d6; border-radius: 8px; }
</style></head><body>
<h1>🎨 Ne çizdiğini tahmin edeyim!</h1>
<p class="alt">Siyah tuvale bir şekil çiz, ben tahmin edeyim.</p>
<p class="sinif-listesi" id="liste"></p>
<div class="izgara">
  <div>
    <canvas id="tuval" width="280" height="280"></canvas><br>
    <button class="ana" onclick="tahminEt()">🔮 Tahmin et</button>
    <button class="ikincil" onclick="temizle()">🧽 Temizle</button>
  </div>
  <div style="flex:1; min-width:260px">
    <div id="buyuk">🤔</div>
    <div id="cubuklar"></div>
    <p><small>Modelin gördüğü (28×28):</small><br><img id="gordugu" width="112" height="112" alt=""></p>
    <div id="geri">Yanlış mı bildim? Doğrusu:
      <select id="dogru"></select> <button class="ikincil" onclick="geriBildirim()">📮 Gönder</button>
      <div id="geriMesaj"></div></div>
  </div>
</div>
<script>
const tuval = document.getElementById("tuval"), ctx = tuval.getContext("2d");
let ciziyor = false;
function temizle() {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, tuval.width, tuval.height);
  document.getElementById("buyuk").textContent = "🤔";
  document.getElementById("cubuklar").innerHTML = "";
  document.getElementById("geri").style.display = "none";
  document.getElementById("gordugu").removeAttribute("src");
}
function konum(e) { const r = tuval.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
tuval.addEventListener("pointerdown", e => { ciziyor = true; ctx.beginPath(); ctx.moveTo(...konum(e)); });
tuval.addEventListener("pointermove", e => {
  if (!ciziyor) return;
  ctx.lineTo(...konum(e)); ctx.strokeStyle = "#fff"; ctx.lineWidth = 12; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.stroke();
});
["pointerup", "pointerleave"].forEach(o => tuval.addEventListener(o, () => ciziyor = false));

async function tahminEt() {
  const r = await fetch("/tahmin", {method: "POST", headers: {"Content-Type": "application/json"},
                                    body: JSON.stringify({resim: tuval.toDataURL("image/png")})});
  const s = await r.json();
  if (!r.ok) { document.getElementById("buyuk").textContent = "✏️ " + s.detail; return; }
  const ilk = s.tahminler[0];
  document.getElementById("buyuk").textContent = (s.emin_mi ? "" : "Galiba... ") + ilk.emoji + " " + ilk.sinif;
  document.getElementById("cubuklar").innerHTML = s.tahminler.map(t =>
    `<div class="cubuk"><span class="ad">${t.emoji} ${t.sinif}</span>
     <div class="dolgu" style="width:${Math.max(2, t.olasilik * 200)}px"></div><span>%${(t.olasilik * 100).toFixed(0)}</span></div>`).join("");
  document.getElementById("gordugu").src = s.modelin_gordugu;
  document.getElementById("geri").style.display = "block";
  document.getElementById("geriMesaj").textContent = "";
}
async function geriBildirim() {
  const r = await fetch("/geri-bildirim", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({resim: tuval.toDataURL("image/png"), dogru_sinif: document.getElementById("dogru").value})});
  const s = await r.json();
  document.getElementById("geriMesaj").textContent = r.ok ? "✅ " + s.mesaj : "❌ " + JSON.stringify(s.detail);
}
fetch("/siniflar").then(r => r.json()).then(l => {
  document.getElementById("liste").textContent = "Tanıdıklarım: " + l.map(x => x.emoji + " " + x.sinif).join("  ");
  document.getElementById("dogru").innerHTML = l.map(x => `<option value="${x.sinif}">${x.emoji} ${x.sinif}</option>`).join("");
});
temizle();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def ana_sayfa():
    return SAYFA
