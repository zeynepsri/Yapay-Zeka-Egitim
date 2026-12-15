"""
🛠️ Dünya 18 Projesi: Deney Avı 🔬🎯

Kendi yazdığımız deney defterini (deney_defteri.py) kullanarak:
  1. Rastgele arama ile 12 farklı hiperparametre kombinasyonu deniyoruz. Her biri deftere yazılıyor.
  2. Defterden en iyi 3 deneyi buluyoruz.
  3. En iyi ayarı 5 FARKLI TOHUMLA tekrar çalıştırıyoruz: şans mıydı, gerçek mi?
  4. Bütün eğrileri tek grafikte çiziyoruz.

Kullanım:
    python proje_deney_avi.py                 # ~30 sn
    python deney_defteri.py liste --sirala dogrulama_dogrulugu
    python deney_defteri.py karsilastir <id1> <id2>
"""
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from deney_defteri import Deney, deneyleri_oku, liste_yazdir, sirala

KOK = Path(__file__).parent
KLASOR = KOK / "deneyler"
(KOK / "ciktilar").mkdir(exist_ok=True)

# Veri: eğitim / doğrulama / test. Test setine SADECE en sonda, BİR kez bakacağız!
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_gecici, X_test, y_gecici, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
X_egitim, X_dog, y_egitim, y_dog = train_test_split(X_gecici, y_gecici, test_size=0.25, random_state=0, stratify=y_gecici)


def tohum_sabitle(t):
    random.seed(t)
    np.random.seed(t)
    torch.manual_seed(t)


def egit_ve_kaydet(p, deney):
    tohum_sabitle(p["tohum"])
    katmanlar, girdi = [], 64
    for _ in range(p["katman"]):
        katmanlar += [nn.Linear(girdi, p["gizli"]), nn.ReLU(), nn.Dropout(p["dropout"])]
        girdi = p["gizli"]
    model = nn.Sequential(*katmanlar, nn.Linear(girdi, 10))
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    Xe, ye, Xd, yd = map(torch.tensor, (X_egitim, y_egitim, X_dog, y_dog))
    for epok in range(p["epok"]):
        model.train()
        for i in torch.randperm(len(Xe)).split(p["batch"]):
            kayip = nn.functional.cross_entropy(model(Xe[i]), ye[i])
            opt.zero_grad()
            kayip.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            dog_kayip = nn.functional.cross_entropy(model(Xd), yd).item()
            dog_acc = (model(Xd).argmax(1) == yd).float().mean().item()
        deney.olcum_kaydet(epok=epok, egitim_kaybi=kayip.item(), dogrulama_kaybi=dog_kayip, dogrulama_dogrulugu=dog_acc)
    deney.sonuc_kaydet(dogrulama_dogrulugu=dog_acc, parametre_sayisi=sum(x.numel() for x in model.parameters()))
    return model, dog_acc


def rastgele_ayar(rng):
    return {
        "lr": float(10 ** rng.uniform(-4, -1.5)),              # log ölçekte: 0.0001 ile 0.03 arası
        "gizli": int(rng.choice([16, 32, 64, 128])),
        "katman": int(rng.choice([1, 2, 3])),
        "dropout": float(rng.choice([0.0, 0.2, 0.5])),
        "weight_decay": float(rng.choice([0.0, 1e-4, 1e-3])),
        "batch": int(rng.choice([16, 64])),
        "epok": 25,
        "tohum": 0,
    }


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(18)

    print("🎯 1) Rastgele arama: 12 deney")
    for i in range(12):
        ayar = rastgele_ayar(rng)
        with Deney("arama", parametreler=ayar, etiketler=["rastgele-arama"], klasor=KLASOR) as d:
            _, acc = egit_ve_kaydet(ayar, d)
        print(f"   deney {i + 1:>2}: lr={ayar['lr']:.4f} gizli={ayar['gizli']:<3} katman={ayar['katman']} "
              f"dropout={ayar['dropout']} → doğrulama %{acc * 100:.1f}")

    print("\n📓 2) Defterden en iyi 3 deney:")
    aramalar = [d for d in deneyleri_oku(KLASOR) if "rastgele-arama" in d["etiketler"]]
    en_iyiler = sirala(aramalar, "dogrulama_dogrulugu")[:3]
    liste_yazdir(en_iyiler)
    en_iyi = en_iyiler[0]["parametreler"]

    print("\n🎲 3) En iyi ayar, 5 farklı tohumla (şans mıydı?)")
    tohum_sonuclari = []
    for t in range(1, 6):
        ayar = {**en_iyi, "tohum": t}
        with Deney("tohum-testi", parametreler=ayar, etiketler=["tohum-testi"], klasor=KLASOR) as d:
            _, acc = egit_ve_kaydet(ayar, d)
        tohum_sonuclari.append(acc)
    ort, ss = np.mean(tohum_sonuclari), np.std(tohum_sonuclari)
    print(f"   tohumlar: {' '.join(f'%{a * 100:.1f}' for a in tohum_sonuclari)}")
    print(f"   ortalama %{ort * 100:.1f} ± {ss * 100:.1f}  (aramada görülen: %{en_iyiler[0]['sonuclar']['dogrulama_dogrulugu'] * 100:.1f})")
    ikinci = en_iyiler[1]["sonuclar"]["dogrulama_dogrulugu"]
    if abs(en_iyiler[0]["sonuclar"]["dogrulama_dogrulugu"] - ikinci) < 2 * ss:
        print("   🪤 Birinci ile ikinci arasındaki fark, tohumdan gelen oynamadan küçük: aslında berabereler!")

    print("\n🏁 4) Final: en iyi ayarla eğit, test setine İLK ve SON kez bak")
    with Deney("final", parametreler={**en_iyi, "tohum": 0}, etiketler=["final"], klasor=KLASOR,
               not_="Test seti sadece burada kullanıldı.") as d:
        model, _ = egit_ve_kaydet({**en_iyi, "tohum": 0}, d)
        model.eval()
        with torch.no_grad():
            test_acc = (model(torch.tensor(X_test)).argmax(1) == torch.tensor(y_test)).float().mean().item()
        d.sonuc_kaydet(test_dogrulugu=test_acc)
        torch.save(model.state_dict(), KOK / "ciktilar" / "en_iyi_model.pt")
        d.dosya_kaydet(KOK / "ciktilar" / "en_iyi_model.pt")
    print(f"   Test doğruluğu: %{test_acc * 100:.1f}   (deney klasörü: {d.klasor.name})")

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for den in deneyleri_oku(KLASOR):
        if "rastgele-arama" not in den["etiketler"]:
            continue
        y_ = [o["dogrulama_dogrulugu"] for o in den["olcumler"]]
        p = den["parametreler"]
        iyi = den["id"] == en_iyiler[0]["id"]
        ax[0].plot(y_, lw=3 if iyi else 1, alpha=1 if iyi else 0.5,
                   label=f"lr={p['lr']:.4f} g={p['gizli']} k={p['katman']}" + ("  ⟵ en iyi" if iyi else ""))
        ax[1].scatter(p["lr"], den["sonuclar"]["dogrulama_dogrulugu"], s=p["gizli"] * 2, alpha=0.7)
    ax[0].set_title("12 deneyin doğrulama eğrileri")
    ax[0].set_xlabel("epok")
    ax[0].legend(fontsize=7)
    ax[1].set_xscale("log")
    ax[1].set_title("Öğrenme oranı ve sonuç (nokta boyu = gizli nöron)")
    ax[1].set_xlabel("öğrenme oranı (log)")
    ax[1].set_ylabel("doğrulama doğruluğu")
    fig.tight_layout()
    fig.savefig(KOK / "ciktilar" / "deney_avi.png", dpi=90)
    print(f"\n✅ Grafik: ciktilar/deney_avi.png | {len(deneyleri_oku(KLASOR))} deney deftere yazıldı | {time.perf_counter() - t0:.0f} sn")
    print("   Şimdi dene:  python deney_defteri.py liste --sirala dogrulama_dogrulugu")


if __name__ == "__main__":
    main()
