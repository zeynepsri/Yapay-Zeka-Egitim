"""
🔬 Deney Defteri: Kütüphanesiz, mini bir deney takip sistemi.

Kullanım (kod içinde):

    from deney_defteri import Deney

    with Deney("rakam-tanici", parametreler={"lr": 0.01, "katman": 2}) as d:
        for epok in range(10):
            ...
            d.olcum_kaydet(epok=epok, dogruluk=acc, kayip=loss)
        d.sonuc_kaydet(test_dogrulugu=0.97)
        d.dosya_kaydet("ciktilar/grafik.png")

Kullanım (terminalden):

    python deney_defteri.py liste                        # bütün deneyler, en iyiden kötüye
    python deney_defteri.py liste --sirala test_dogrulugu
    python deney_defteri.py goster <deney_id>            # bir deneyin bütün detayı
    python deney_defteri.py karsilastir <id1> <id2>      # iki deneyin farkı
    python deney_defteri.py grafik dogruluk              # bütün deneylerin eğrileri tek grafikte

Her deney, deneyler/<id>/ klasörüne şunları yazar:
    meta.json      → ad, zaman, süre, durum, parametreler, sonuçlar, ortam (Python, kütüphane sürümleri, git)
    olcumler.jsonl → adım adım ölçümler (her satır bir JSON)
    dosyalar/      → grafikler, modeller...
"""
import argparse
import hashlib
import json
import platform
import secrets
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

VARSAYILAN_KLASOR = Path(__file__).parent / "deneyler"
IZLENEN_KUTUPHANELER = ("numpy", "pandas", "scikit-learn", "torch", "transformers")


def ortam_bilgisi():
    """'Bende çalışıyordu!' dememek için: deney hangi ortamda yapıldı?"""
    from importlib.metadata import PackageNotFoundError, version

    surumler = {}
    for k in IZLENEN_KUTUPHANELER:
        try:
            surumler[k] = version(k)
        except PackageNotFoundError:
            pass
    bilgi = {"python": platform.python_version(), "isletim_sistemi": platform.platform(), "kutuphaneler": surumler}
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        degisik = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        if commit.returncode == 0:
            bilgi["git_commit"] = commit.stdout.strip()
            bilgi["git_kaydedilmemis_degisiklik"] = bool(degisik.stdout.strip())
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return bilgi


def parametre_ozeti(parametreler):
    """Aynı parametreler → aynı kısa kod. Aynı deneyi iki kez yapıp yapmadığını anlamak için."""
    metin = json.dumps(parametreler, sort_keys=True, default=str)
    return hashlib.sha1(metin.encode()).hexdigest()[:8]


class Deney:
    def __init__(self, ad, parametreler=None, etiketler=None, klasor=VARSAYILAN_KLASOR, not_=""):
        self.ad = ad
        self.parametreler = dict(parametreler or {})
        self.etiketler = list(etiketler or [])
        self.not_ = not_
        zaman = datetime.now()
        self.id = f"{zaman:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"     # örn. 20261214-153012-a3f9
        self.klasor = Path(klasor) / self.id
        self.sonuclar = {}
        self._baslangic = None

    # ---------- with bloğu ----------
    def __enter__(self):
        self.klasor.mkdir(parents=True, exist_ok=False)
        (self.klasor / "dosyalar").mkdir()
        self._baslangic = time.perf_counter()
        self._meta_yaz(durum="calisiyor")
        return self

    def __exit__(self, hata_turu, hata, iz):
        durum = "tamamlandi" if hata_turu is None else "hata"
        ek = {}
        if hata_turu is not None:
            ek["hata"] = "".join(traceback.format_exception(hata_turu, hata, iz))[-2000:]
        if hata_turu is KeyboardInterrupt:
            durum = "durduruldu"
        self._meta_yaz(durum=durum, sure_sn=round(time.perf_counter() - self._baslangic, 2), **ek)
        return False                                            # hatayı yutma, yukarı ilet

    # ---------- kayıt ----------
    def olcum_kaydet(self, **olcumler):
        satir = {"zaman": round(time.perf_counter() - self._baslangic, 3), **olcumler}
        with open(self.klasor / "olcumler.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(satir, ensure_ascii=False, default=float) + "\n")

    def sonuc_kaydet(self, **sonuclar):
        self.sonuclar.update({k: float(v) if hasattr(v, "__float__") else v for k, v in sonuclar.items()})
        self._meta_yaz(durum="calisiyor")

    def dosya_kaydet(self, yol):
        yol = Path(yol)
        hedef = self.klasor / "dosyalar" / yol.name
        shutil.copy2(yol, hedef)
        return hedef

    def _meta_yaz(self, **ek):
        meta = {
            "id": self.id, "ad": self.ad, "baslangic": self.id[:15], "not": self.not_, "etiketler": self.etiketler,
            "parametreler": self.parametreler, "parametre_ozeti": parametre_ozeti(self.parametreler),
            "sonuclar": self.sonuclar, "ortam": ortam_bilgisi() if not hasattr(self, "_ortam") else self._ortam,
            "komut": " ".join(sys.argv), **ek,
        }
        self._ortam = meta["ortam"]
        (self.klasor / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# ======================= Okuma ve karşılaştırma =======================
def deneyleri_oku(klasor=VARSAYILAN_KLASOR):
    klasor = Path(klasor)
    if not klasor.exists():
        return []
    deneyler = []
    for meta_yolu in sorted(klasor.glob("*/meta.json")):
        meta = json.loads(meta_yolu.read_text(encoding="utf-8"))
        olcum_yolu = meta_yolu.parent / "olcumler.jsonl"
        meta["olcumler"] = [json.loads(s) for s in olcum_yolu.read_text(encoding="utf-8").splitlines()] if olcum_yolu.exists() else []
        deneyler.append(meta)
    return deneyler


def deney_bul(id_parcasi, klasor=VARSAYILAN_KLASOR):
    adaylar = [d for d in deneyleri_oku(klasor) if id_parcasi in d["id"]]
    if len(adaylar) != 1:
        raise SystemExit(f"'{id_parcasi}' ile eşleşen {len(adaylar)} deney var. Daha uzun bir parça yaz.")
    return adaylar[0]


def sirala(deneyler, olcut, buyuk_iyi=True):
    olanlar = [d for d in deneyler if olcut in d.get("sonuclar", {})]
    return sorted(olanlar, key=lambda d: d["sonuclar"][olcut], reverse=buyuk_iyi)


def tekrar_edenler(deneyler):
    """Aynı parametrelerle birden fazla kez yapılmış deneyler: {özet: [id, ...]}"""
    gruplar = {}
    for d in deneyler:
        gruplar.setdefault(d["parametre_ozeti"], []).append(d["id"])
    return {k: v for k, v in gruplar.items() if len(v) > 1}


def farklar(d1, d2):
    """İki deneyin parametre ve sonuç farkları: {anahtar: (d1_değeri, d2_değeri)}"""
    sonuc = {}
    for bolum in ("parametreler", "sonuclar"):
        anahtarlar = set(d1.get(bolum, {})) | set(d2.get(bolum, {}))
        for k in sorted(anahtarlar):
            a, b = d1.get(bolum, {}).get(k), d2.get(bolum, {}).get(k)
            if a != b:
                sonuc[f"{bolum}.{k}"] = (a, b)
    k1, k2 = d1["ortam"].get("kutuphaneler", {}), d2["ortam"].get("kutuphaneler", {})
    for k in sorted(set(k1) | set(k2)):
        if k1.get(k) != k2.get(k):
            sonuc[f"ortam.{k}"] = (k1.get(k), k2.get(k))
    return sonuc


# ======================= Terminal arayüzü =======================
def _kisalt(deger, n=10):
    if isinstance(deger, float):
        return str(int(deger)) if deger.is_integer() and abs(deger) >= 1 else f"{deger:.4g}"
    s = str(deger)
    return s if len(s) <= n else s[:n - 1] + "…"


def liste_yazdir(deneyler, olcut=None):
    if not deneyler:
        print("📭 Henüz hiç deney yok.")
        return
    if olcut:
        deneyler = sirala(deneyler, olcut) + [d for d in deneyler if olcut not in d.get("sonuclar", {})]
    param_ad = sorted({k for d in deneyler for k in d["parametreler"]})
    sonuc_ad = sorted({k for d in deneyler for k in d.get("sonuclar", {})})
    baslik = ["id", "ad", "durum", "süre"] + param_ad + sonuc_ad
    satirlar = []
    for d in deneyler:
        satirlar.append([d["id"], d["ad"], d.get("durum", "?"), _kisalt(d.get("sure_sn", "-"))]
                        + [_kisalt(d["parametreler"].get(k, "-")) for k in param_ad]
                        + [_kisalt(d.get("sonuclar", {}).get(k, "-")) for k in sonuc_ad])
    genislik = [max(len(str(x)) for x in sutun) for sutun in zip(baslik, *satirlar)]
    print("  ".join(b.ljust(g) for b, g in zip(baslik, genislik)))
    print("  ".join("─" * g for g in genislik))
    for s in satirlar:
        print("  ".join(str(x).ljust(g) for x, g in zip(s, genislik)))
    tekrar = tekrar_edenler(deneyler)
    if tekrar:
        print(f"\n🔁 Aynı parametrelerle tekrarlanmış {len(tekrar)} grup var (sonuçlar farklıysa: tohum sabit mi?)")


def main(argv=None, klasor=VARSAYILAN_KLASOR):
    p = argparse.ArgumentParser(description="🔬 Deney Defteri")
    alt = p.add_subparsers(dest="komut", required=True)
    l = alt.add_parser("liste")
    l.add_argument("--sirala")
    g = alt.add_parser("goster")
    g.add_argument("id")
    k = alt.add_parser("karsilastir")
    k.add_argument("id1")
    k.add_argument("id2")
    gr = alt.add_parser("grafik")
    gr.add_argument("olcum")
    gr.add_argument("--cikti", default="deney_grafigi.png")
    a = p.parse_args(argv)

    if a.komut == "liste":
        liste_yazdir(deneyleri_oku(klasor), a.sirala)
    elif a.komut == "goster":
        d = deney_bul(a.id, klasor)
        d.pop("olcumler")
        print(json.dumps(d, ensure_ascii=False, indent=2))
    elif a.komut == "karsilastir":
        d1, d2 = deney_bul(a.id1, klasor), deney_bul(a.id2, klasor)
        fark = farklar(d1, d2)
        print(f"🆚 {d1['id']}\n   {d2['id']}\n")
        if not fark:
            print("   Hiçbir fark yok!")
        for anahtar, (x, y) in fark.items():
            print(f"   {anahtar:<30} {_kisalt(x, 20):>20}  →  {_kisalt(y, 20)}")
    elif a.komut == "grafik":
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 5))
        for d in deneyleri_oku(klasor):
            noktalar = [(i, o[a.olcum]) for i, o in enumerate(d["olcumler"]) if a.olcum in o]
            if noktalar:
                x, y = zip(*noktalar)
                etiket = ", ".join(f"{k}={_kisalt(v, 8)}" for k, v in d["parametreler"].items())
                ax.plot(x, y, label=etiket[:50])
        ax.set_xlabel("adım")
        ax.set_ylabel(a.olcum)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.cikti, dpi=90)
        print(f"✅ {a.cikti}")


if __name__ == "__main__":
    main()
