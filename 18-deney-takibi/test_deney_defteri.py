"""Deney defterinin testleri:  pytest -q"""
import json

import pytest

from deney_defteri import Deney, deneyleri_oku, farklar, main, parametre_ozeti, sirala, tekrar_edenler


def test_deney_klasoru_ve_meta_yazilir(tmp_path):
    with Deney("ilk", parametreler={"lr": 0.1}, klasor=tmp_path) as d:
        d.olcum_kaydet(epok=0, kayip=1.0)
        d.olcum_kaydet(epok=1, kayip=0.5)
        d.sonuc_kaydet(dogruluk=0.9)
    meta = json.loads((d.klasor / "meta.json").read_text(encoding="utf-8"))
    assert meta["durum"] == "tamamlandi"
    assert meta["parametreler"] == {"lr": 0.1}
    assert meta["sonuclar"] == {"dogruluk": 0.9}
    assert "python" in meta["ortam"]
    assert len((d.klasor / "olcumler.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_hata_olursa_durum_hata_ve_hata_yutulmaz(tmp_path):
    with pytest.raises(ZeroDivisionError):
        with Deney("patlayan", klasor=tmp_path):
            1 / 0
    meta = deneyleri_oku(tmp_path)[0]
    assert meta["durum"] == "hata"
    assert "ZeroDivisionError" in meta["hata"]


def test_dosya_kaydet(tmp_path):
    kaynak = tmp_path / "grafik.png"
    kaynak.write_bytes(b"resim")
    with Deney("dosyali", klasor=tmp_path / "deneyler") as d:
        hedef = d.dosya_kaydet(kaynak)
    assert hedef.read_bytes() == b"resim"


def test_parametre_ozeti_sira_bagimsiz():
    assert parametre_ozeti({"a": 1, "b": 2}) == parametre_ozeti({"b": 2, "a": 1})
    assert parametre_ozeti({"a": 1}) != parametre_ozeti({"a": 2})


def test_siralama_ve_tekrar(tmp_path):
    for lr, acc in [(0.1, 0.8), (0.01, 0.95), (0.1, 0.82)]:
        with Deney("d", parametreler={"lr": lr}, klasor=tmp_path) as d:
            d.sonuc_kaydet(acc=acc)
    deneyler = deneyleri_oku(tmp_path)
    assert [x["sonuclar"]["acc"] for x in sirala(deneyler, "acc")] == [0.95, 0.82, 0.8]
    tekrar = tekrar_edenler(deneyler)
    assert len(tekrar) == 1 and len(next(iter(tekrar.values()))) == 2


def test_farklar(tmp_path):
    with Deney("a", parametreler={"lr": 0.1, "katman": 2}, klasor=tmp_path) as d:
        d.sonuc_kaydet(acc=0.8)
    with Deney("b", parametreler={"lr": 0.01, "katman": 2}, klasor=tmp_path) as d:
        d.sonuc_kaydet(acc=0.9)
    d1, d2 = deneyleri_oku(tmp_path)
    f = farklar(d1, d2)
    assert f["parametreler.lr"] == (0.1, 0.01)
    assert "parametreler.katman" not in f
    assert f["sonuclar.acc"] == (0.8, 0.9)


def test_terminal_liste(tmp_path, capsys):
    main(["liste"], klasor=tmp_path)
    assert "Henüz hiç deney yok" in capsys.readouterr().out
    with Deney("x", parametreler={"lr": 0.1}, klasor=tmp_path) as d:
        d.sonuc_kaydet(acc=0.7)
    main(["liste", "--sirala", "acc"], klasor=tmp_path)
    cikti = capsys.readouterr().out
    assert "acc" in cikti and "0.7" in cikti
