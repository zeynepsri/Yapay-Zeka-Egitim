"""
🏪 Hüseyin Bey'in Dijital Emlak Dükkânı: Ev fiyatı tahmin API'si

Çalıştır:
    python egit.py                           # önce modeli eğit (yoksa uygulama kendisi eğitir)
    uvicorn uygulama:app --reload            # → http://127.0.0.1:8000  (form sayfası)
                                             # → http://127.0.0.1:8000/docs  (otomatik API belgesi)

Uç noktalar (endpoints):
    GET  /               Basit HTML form
    GET  /saglik         Dükkân açık mı?
    GET  /model          Modelin kimlik kartı
    POST /tahmin         Tek ev
    POST /toplu-tahmin   En fazla 100 ev
    GET  /istatistik     Gelen isteklerin özeti + veri kayması (drift) kontrolü
"""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from egit import VARSAYILAN_YOL, egit
from veri import ILCE_M2_FIYATI

MODEL_YOLU = Path(os.environ.get("MODEL_YOLU", VARSAYILAN_YOL))
KAYIT_YOLU = Path(os.environ.get("KAYIT_YOLU", Path(__file__).parent / "kayitlar" / "tahminler.jsonl"))
log = logging.getLogger("dukkan")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

Ilce = Literal[tuple(ILCE_M2_FIYATI)]          # sadece bilinen ilçeler kabul edilir
DUKKAN = {}                                    # yüklenen model burada durur


# ======================= Gelen ve giden veri şekilleri =======================
class Ev(BaseModel):
    ilce: Ilce = Field(description="İlçe adı", examples=["Kadıköy"])
    m2: float = Field(gt=15, le=1000, description="Net metrekare", examples=[95])
    oda: int = Field(ge=1, le=10, examples=[3])
    bina_yasi: int = Field(ge=0, le=150, examples=[10])
    kat: int = Field(ge=-3, le=60, examples=[4])
    metro_mesafe_m: float = Field(ge=0, le=50_000, examples=[600])
    deniz_manzarasi: bool = False
    site_ici: bool = False


class Tahmin(BaseModel):
    fiyat_tl: int
    alt_sinir_tl: int
    ust_sinir_tl: int
    model_surumu: str
    uyarilar: list[str] = []


class TopluIstek(BaseModel):
    evler: list[Ev] = Field(min_length=1, max_length=100)


# ======================= Dükkânın açılışı ve kapanışı =======================
@asynccontextmanager
async def omur(app):
    if not MODEL_YOLU.exists():
        log.warning("Model dosyası yok, şimdi eğitiliyor: %s", MODEL_YOLU)
        egit(MODEL_YOLU)
    DUKKAN.update(joblib.load(MODEL_YOLU))
    DUKKAN["acilis"] = time.time()
    log.info("Model v%s yüklendi (%s)", DUKKAN["surum"], DUKKAN["egitim_tarihi"])
    yield
    DUKKAN.clear()


app = FastAPI(title="Hüseyin Bey'in Dijital Emlak Dükkânı", version="1.0.0", lifespan=omur,
              description="İstanbul'daki bir evin özelliklerini ver, tahmini fiyatını al.")


# ======================= Yardımcılar =======================
def uyarilari_bul(ev: Ev):
    uyarilar = []
    for alan, (alt, ust) in DUKKAN["egitim_araliklari"].items():
        deger = getattr(ev, alan)
        if not alt <= deger <= ust:
            uyarilar.append(f"{alan}={deger} eğitim verisindeki aralığın ({alt:g}-{ust:g}) dışında; tahmin güvenilmez olabilir.")
    return uyarilar


def tahmin_et(evler: list[Ev]) -> list[Tahmin]:
    df = pd.DataFrame([e.model_dump() for e in evler])
    df[["deniz_manzarasi", "site_ici"]] = df[["deniz_manzarasi", "site_ici"]].astype(int)
    fiyatlar = DUKKAN["model"].predict(df[DUKKAN["ozellikler"]])
    hata = DUKKAN["metrikler"]["ortalama_yuzde_hata"]
    sonuclar = []
    for ev, f in zip(evler, fiyatlar):
        sonuclar.append(Tahmin(fiyat_tl=round(f, -4), alt_sinir_tl=round(f * (1 - hata), -4),
                               ust_sinir_tl=round(f * (1 + hata), -4), model_surumu=DUKKAN["surum"],
                               uyarilar=uyarilari_bul(ev)))
    kaydet(evler, sonuclar)
    return sonuclar


def kaydet(evler, sonuclar):
    """Her tahmini deftere yaz: ileride 'model hâlâ iyi mi?' sorusunu cevaplamak için."""
    KAYIT_YOLU.parent.mkdir(parents=True, exist_ok=True)
    with open(KAYIT_YOLU, "a", encoding="utf-8") as f:
        for ev, s in zip(evler, sonuclar):
            f.write(json.dumps({"zaman": datetime.now().isoformat(timespec="seconds"), "girdi": ev.model_dump(),
                                "fiyat_tl": s.fiyat_tl, "surum": s.model_surumu}, ensure_ascii=False) + "\n")


# ======================= Uç noktalar =======================
@app.get("/saglik")
def saglik():
    return {"durum": "açık", "model_yuklu": "model" in DUKKAN, "calisma_suresi_sn": round(time.time() - DUKKAN.get("acilis", time.time()))}


@app.get("/model")
def model_bilgisi():
    return {k: v for k, v in DUKKAN.items() if k not in ("model", "acilis")}


@app.post("/tahmin", response_model=Tahmin)
def tek_tahmin(ev: Ev):
    t0 = time.perf_counter()
    sonuc = tahmin_et([ev])[0]
    log.info("tahmin %s %sm² → %s TL (%.1f ms)", ev.ilce, ev.m2, f"{sonuc.fiyat_tl:,}", (time.perf_counter() - t0) * 1000)
    return sonuc


@app.post("/toplu-tahmin", response_model=list[Tahmin])
def toplu_tahmin(istek: TopluIstek):
    return tahmin_et(istek.evler)


@app.get("/istatistik")
def istatistik():
    if not KAYIT_YOLU.exists():
        raise HTTPException(404, "Henüz hiç tahmin yapılmadı.")
    kayitlar = [json.loads(s) for s in KAYIT_YOLU.read_text(encoding="utf-8").splitlines() if s.strip()]
    girdiler = pd.DataFrame([k["girdi"] for k in kayitlar])
    kayma = {}
    for alan, egitim_ort in DUKKAN["egitim_ortalamalari"].items():
        gelen_ort = float(girdiler[alan].mean())
        fark = (gelen_ort - egitim_ort) / egitim_ort
        kayma[alan] = {"egitimde": round(egitim_ort, 1), "gelenlerde": round(gelen_ort, 1), "fark_yuzde": round(fark * 100, 1),
                       "alarm": abs(fark) > 0.25}
    return {"tahmin_sayisi": len(kayitlar), "en_cok_sorulan_ilceler": girdiler["ilce"].value_counts().head(3).to_dict(),
            "ortalama_tahmin_tl": round(sum(k["fiyat_tl"] for k in kayitlar) / len(kayitlar), -4), "veri_kaymasi": kayma}


@app.get("/", response_class=HTMLResponse)
def ana_sayfa():
    secenekler = "".join(f"<option>{i}</option>" for i in ILCE_M2_FIYATI)
    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Emlak Dükkânı</title>
<style>body{{font-family:system-ui;max-width:520px;margin:40px auto;padding:0 16px}}label{{display:block;margin:8px 0}}
input,select{{width:100%;padding:6px}}button{{margin-top:12px;padding:10px 18px;font-size:16px}}
#sonuc{{margin-top:20px;font-size:20px}}.uyari{{color:#b35900;font-size:14px}}</style></head><body>
<h1>🏪 Hüseyin Bey'in Dijital Emlak Dükkânı</h1>
<form id="f">
<label>İlçe <select name="ilce">{secenekler}</select></label>
<label>m² <input name="m2" type="number" value="95"></label>
<label>Oda <input name="oda" type="number" value="3"></label>
<label>Bina yaşı <input name="bina_yasi" type="number" value="10"></label>
<label>Kat <input name="kat" type="number" value="4"></label>
<label>Metroya mesafe (m) <input name="metro_mesafe_m" type="number" value="600"></label>
<label><input name="deniz_manzarasi" type="checkbox" style="width:auto"> Deniz manzarası</label>
<label><input name="site_ici" type="checkbox" style="width:auto"> Site içi</label>
<button>Fiyatı tahmin et</button></form><div id="sonuc"></div>
<script>
document.getElementById("f").onsubmit = async (e) => {{
  e.preventDefault();
  const v = Object.fromEntries(new FormData(e.target));
  const ev = {{ilce: v.ilce, m2: +v.m2, oda: +v.oda, bina_yasi: +v.bina_yasi, kat: +v.kat,
              metro_mesafe_m: +v.metro_mesafe_m, deniz_manzarasi: "deniz_manzarasi" in v, site_ici: "site_ici" in v}};
  const r = await fetch("/tahmin", {{method: "POST", headers: {{"Content-Type": "application/json"}}, body: JSON.stringify(ev)}});
  const s = await r.json();
  const tl = (x) => x.toLocaleString("tr-TR") + " TL";
  document.getElementById("sonuc").innerHTML = r.ok
    ? `💰 <b>${{tl(s.fiyat_tl)}}</b><br><small>${{tl(s.alt_sinir_tl)}} ile ${{tl(s.ust_sinir_tl)}} arası (model v${{s.model_surumu}})</small>`
      + s.uyarilar.map(u => `<p class="uyari">⚠️ ${{u}}</p>`).join("")
    : `❌ ${{JSON.stringify(s.detail)}}`;
}};
</script></body></html>"""
