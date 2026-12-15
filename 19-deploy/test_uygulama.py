"""API testleri: pytest -q   (gerçek sunucu açmadan, TestClient ile)"""
import importlib

import pytest
from fastapi.testclient import TestClient

ORNEK_EV = {"ilce": "Kadıköy", "m2": 95, "oda": 3, "bina_yasi": 10, "kat": 4,
            "metro_mesafe_m": 600, "deniz_manzarasi": False, "site_ici": False}


@pytest.fixture(scope="module")
def istemci(tmp_path_factory):
    klasor = tmp_path_factory.mktemp("dukkan")
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_YOLU", str(klasor / "model.joblib"))       # model yoksa uygulama kendisi eğitir
    mp.setenv("KAYIT_YOLU", str(klasor / "tahminler.jsonl"))
    import uygulama
    importlib.reload(uygulama)
    with TestClient(uygulama.app) as c:
        yield c
    mp.undo()


def test_saglik(istemci):
    r = istemci.get("/saglik")
    assert r.status_code == 200
    assert r.json()["model_yuklu"] is True


def test_model_bilgisi_modeli_sizdirmaz(istemci):
    bilgi = istemci.get("/model").json()
    assert bilgi["surum"] == "1.0.0"
    assert "model" not in bilgi
    assert bilgi["metrikler"]["r2"] > 0.8


def test_tahmin_mantikli(istemci):
    r = istemci.post("/tahmin", json=ORNEK_EV)
    assert r.status_code == 200
    s = r.json()
    assert 3_000_000 < s["fiyat_tl"] < 20_000_000
    assert s["alt_sinir_tl"] < s["fiyat_tl"] < s["ust_sinir_tl"]
    assert s["uyarilar"] == []


def test_deniz_manzarasi_fiyati_artirir(istemci):
    normal = istemci.post("/tahmin", json=ORNEK_EV).json()["fiyat_tl"]
    manzarali = istemci.post("/tahmin", json={**ORNEK_EV, "deniz_manzarasi": True}).json()["fiyat_tl"]
    assert manzarali > normal


def test_besiktas_esenyurttan_pahali(istemci):
    b = istemci.post("/tahmin", json={**ORNEK_EV, "ilce": "Beşiktaş"}).json()["fiyat_tl"]
    e = istemci.post("/tahmin", json={**ORNEK_EV, "ilce": "Esenyurt"}).json()["fiyat_tl"]
    assert b > 2 * e


@pytest.mark.parametrize("bozuk", [
    {**ORNEK_EV, "ilce": "Paris"},          # bilinmeyen ilçe
    {**ORNEK_EV, "m2": -50},                # negatif metrekare
    {**ORNEK_EV, "oda": "üç"},              # yazıyla sayı
    {k: v for k, v in ORNEK_EV.items() if k != "m2"},   # eksik alan
])
def test_bozuk_girdi_422(istemci, bozuk):
    assert istemci.post("/tahmin", json=bozuk).status_code == 422


def test_aralik_disi_uyari(istemci):
    s = istemci.post("/tahmin", json={**ORNEK_EV, "m2": 600, "oda": 9}).json()
    assert any("m2" in u for u in s["uyarilar"])


def test_toplu_tahmin(istemci):
    r = istemci.post("/toplu-tahmin", json={"evler": [ORNEK_EV] * 5})
    assert r.status_code == 200 and len(r.json()) == 5
    assert istemci.post("/toplu-tahmin", json={"evler": []}).status_code == 422
    assert istemci.post("/toplu-tahmin", json={"evler": [ORNEK_EV] * 101}).status_code == 422


def test_istatistik_ve_kayma(istemci):
    for _ in range(5):
        istemci.post("/tahmin", json={**ORNEK_EV, "m2": 240})     # hep çok büyük evler soruluyor
    s = istemci.get("/istatistik").json()
    assert s["tahmin_sayisi"] > 5
    assert s["veri_kaymasi"]["m2"]["gelenlerde"] > s["veri_kaymasi"]["m2"]["egitimde"]


def test_ana_sayfa_html(istemci):
    r = istemci.get("/")
    assert r.status_code == 200 and "<form" in r.text and "Beşiktaş" in r.text
