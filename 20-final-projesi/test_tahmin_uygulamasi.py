"""
Final projesinin testleri:  pytest -q
İlk çalıştırmada test için küçük bir model eğitilir (~30 sn).
"""
import base64
import importlib
import io
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from cizimler import SINIFLAR, ciz, on_isle


# ======================= Tarayıcı tuvaline benzer çizimler =======================
def tuval_cizimi(sekil, merkez=(140, 140), r=90, kalem=12, ters=False):
    """280×280 siyah tuvale, kalın beyaz kalemle 'mükemmel' geometrik şekil (eğitim üreticisinden FARKLI)."""
    zemin, renk = (255, 0) if ters else (0, 255)
    resim = Image.new("L", (280, 280), zemin)
    k = ImageDraw.Draw(resim)
    cx, cy = merkez
    if sekil == "daire":
        k.ellipse([cx - r, cy - r, cx + r, cy + r], outline=renk, width=kalem)
    elif sekil == "kare":
        k.rectangle([cx - r, cy - r, cx + r, cy + r], outline=renk, width=kalem)
    elif sekil == "üçgen":
        k.line([(cx, cy - r), (cx + r, cy + r * 0.8), (cx - r, cy + r * 0.8), (cx, cy - r)], fill=renk, width=kalem, joint="curve")
    elif sekil == "ok":
        k.line([(cx - r, cy), (cx + r, cy)], fill=renk, width=kalem)
        k.line([(cx + r * 0.45, cy - r * 0.5), (cx + r, cy), (cx + r * 0.45, cy + r * 0.5)], fill=renk, width=kalem, joint="curve")
    elif sekil == "yıldız":
        noktalar = [(cx + r * math.cos(-math.pi / 2 + i * 4 * math.pi / 5), cy + r * math.sin(-math.pi / 2 + i * 4 * math.pi / 5)) for i in range(6)]
        k.line(noktalar, fill=renk, width=kalem, joint="curve")
    return resim


def data_url(resim):
    tampon = io.BytesIO()
    resim.save(tampon, format="PNG")
    return "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode()


# ======================= Ön işleme =======================
def test_bos_tuval_sifir():
    assert on_isle(Image.new("L", (280, 280), 0)).max() == 0


def test_konum_ve_boyut_fark_etmez():
    buyuk = on_isle(tuval_cizimi("kare", (140, 140), 100))
    kosede_kucuk = on_isle(tuval_cizimi("kare", (60, 60), 35, kalem=5))
    assert np.corrcoef(buyuk.ravel(), kosede_kucuk.ravel())[0, 1] > 0.7


def test_beyaz_kagit_siyah_kalem_de_olur():
    normal = on_isle(tuval_cizimi("daire"))
    ters = on_isle(tuval_cizimi("daire", ters=True))
    assert np.abs(normal - ters).mean() < 0.02


def test_seffaf_png():
    resim = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(resim).ellipse([20, 20, 80, 80], outline=(255, 255, 255, 255), width=6)
    assert on_isle(resim).max() > 0.5


def test_uretici_her_sinifi_cizer():
    rng = np.random.default_rng(0)
    for s in SINIFLAR:
        assert on_isle(ciz(s, rng)).max() > 0.5, s


# ======================= API =======================
@pytest.fixture(scope="module")
def istemci(tmp_path_factory):
    klasor = tmp_path_factory.mktemp("final")
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_YOLU", str(klasor / "model.pt"))
    mp.setenv("TOPLANAN_YOLU", str(klasor / "toplanan"))
    import egitim
    egitim.egit(klasor / "model.pt", sinif_basina=300, epok=4, rapor=False, defter=False, sessiz=True)
    import tahmin_uygulamasi
    importlib.reload(tahmin_uygulamasi)
    with TestClient(tahmin_uygulamasi.app) as c:
        c.toplanan = klasor / "toplanan"
        yield c
    mp.undo()


def test_saglik_ve_siniflar(istemci):
    assert istemci.get("/saglik").json()["model_yuklu"] is True
    assert [s["sinif"] for s in istemci.get("/siniflar").json()] == SINIFLAR


def test_tahmin_bicimi(istemci):
    r = istemci.post("/tahmin", json={"resim": data_url(tuval_cizimi("daire"))})
    assert r.status_code == 200
    s = r.json()
    assert len(s["tahminler"]) == 3
    olasiliklar = [t["olasilik"] for t in s["tahminler"]]
    assert olasiliklar == sorted(olasiliklar, reverse=True)
    assert s["modelin_gordugu"].startswith("data:image/png;base64,")


@pytest.mark.parametrize("sekil", ["daire", "kare", "üçgen", "ok", "yıldız"])
def test_tuval_cizimlerini_tanir(istemci, sekil):
    """Eğitimde hiç görmediği tarzda (mükemmel geometrik, kalın kalem) çizimler: ilk 2 tahminde olmalı."""
    s = istemci.post("/tahmin", json={"resim": data_url(tuval_cizimi(sekil))}).json()
    assert sekil in [t["sinif"] for t in s["tahminler"][:2]], s["tahminler"]


@pytest.mark.parametrize("bozuk", ["bu-base64-degil!!!", base64.b64encode(b"merhaba ben resim degilim").decode()])
def test_bozuk_resim_422(istemci, bozuk):
    assert istemci.post("/tahmin", json={"resim": bozuk}).status_code == 422


def test_bos_tuval_422(istemci):
    r = istemci.post("/tahmin", json={"resim": data_url(Image.new("L", (280, 280), 0))})
    assert r.status_code == 422 and "boş" in r.json()["detail"]


def test_geri_bildirim_kaydeder(istemci):
    r = istemci.post("/geri-bildirim", json={"resim": data_url(tuval_cizimi("kare")), "dogru_sinif": "kare"})
    assert r.status_code == 200 and r.json()["toplam_gercek_cizim"] == 1
    kayitlar = list((istemci.toplanan / "kare").glob("*.png"))
    assert len(kayitlar) == 1 and Image.open(kayitlar[0]).size == (28, 28)
    assert istemci.post("/geri-bildirim", json={"resim": data_url(tuval_cizimi("kare")), "dogru_sinif": "zürafa"}).status_code == 422


def test_toplananlar_egitimde_okunur(istemci):
    import egitim
    X, y = egitim.toplananlari_oku(istemci.toplanan)
    assert X.shape == (1, 28, 28) and SINIFLAR[y[0]] == "kare"


def test_ana_sayfa(istemci):
    r = istemci.get("/")
    assert r.status_code == 200 and "<canvas" in r.text
