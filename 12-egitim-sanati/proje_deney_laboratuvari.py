"""
🛠️ Dünya 12 Projesi: Rıfat Usta'nın Deney Laboratuvarı 🧪

Rakam verisinin KÜÇÜK bir kısmıyla (300 eğitim örneği) ezberlemeyi kolaylaştırıp
4 deney yapıyoruz:
  1) 🌡️ Learning rate
  2) 🏃 Optimizer yarışı
  3) 🍞 Ezbere karşı önlemler (Dropout, Weight Decay, BatchNorm)
  4) ⏱️ Erken durdurma

Çıktı: ciktilar/deney_laboratuvari.png  (CPU'da yarım dakika kadar)
"""
import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)


def veri_hazirla(egitim_sayisi=300):
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    X_tr, X_kalan, y_tr, y_kalan = train_test_split(X, y, train_size=egitim_sayisi, stratify=y, random_state=0)
    X_dog, X_te, y_dog, y_te = train_test_split(X_kalan, y_kalan, test_size=0.5, stratify=y_kalan, random_state=0)
    t = lambda a, d=torch.float32: torch.tensor(a, dtype=d)
    return (t(X_tr), t(y_tr, torch.long)), (t(X_dog), t(y_dog, torch.long)), (t(X_te), t(y_te, torch.long))


def model_kur(dropout=0.0, batchnorm=False, gizli=256):
    katmanlar = []
    girdi = 64
    for _ in range(2):
        katmanlar.append(nn.Linear(girdi, gizli))
        if batchnorm:
            katmanlar.append(nn.BatchNorm1d(gizli))
        katmanlar.append(nn.ReLU())
        if dropout:
            katmanlar.append(nn.Dropout(dropout))
        girdi = gizli
    katmanlar.append(nn.Linear(gizli, 10))
    return nn.Sequential(*katmanlar)


def olc(model, X, y):
    model.eval()
    with torch.no_grad():
        cikti = model(X)
        return nn.functional.cross_entropy(cikti, y).item(), (cikti.argmax(1) == y).float().mean().item()


def egit(model, optimizer, egitim, dogrulama, epoch=60, batch=32, erken_durdur=0, tohum=0):
    torch.manual_seed(tohum)
    yukleyici = DataLoader(TensorDataset(*egitim), batch_size=batch, shuffle=True)
    gecmis = {"egitim_kayip": [], "dog_kayip": [], "dog_dogruluk": []}
    en_iyi = (float("inf"), None, 0)
    sabir = 0
    for e in range(epoch):
        model.train()
        for Xb, yb in yukleyici:
            kayip = nn.functional.cross_entropy(model(Xb), yb)
            optimizer.zero_grad()
            kayip.backward()
            optimizer.step()
        ek, _ = olc(model, *egitim)
        dk, dd = olc(model, *dogrulama)
        if not np.isfinite(ek):
            ek = dk = 10.0
        gecmis["egitim_kayip"].append(ek)
        gecmis["dog_kayip"].append(dk)
        gecmis["dog_dogruluk"].append(dd)
        if dk < en_iyi[0]:
            en_iyi = (dk, copy.deepcopy(model.state_dict()), e)
            sabir = 0
        else:
            sabir += 1
            if erken_durdur and sabir >= erken_durdur:
                break
    return gecmis, en_iyi


def main():
    egitim, dogrulama, test = veri_hazirla()
    print(f"🧪 Eğitim: {len(egitim[0])} | Doğrulama: {len(dogrulama[0])} | Test: {len(test[0])}\n")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # ---------- 1) Learning rate ----------
    print("🌡️ DENEY 1: Learning rate (Adam, 40 epoch)")
    ax = axes[0, 0]
    for lr in [1e-5, 1e-3, 1e-2, 0.3]:
        torch.manual_seed(0)
        m = model_kur()
        g, _ = egit(m, torch.optim.Adam(m.parameters(), lr=lr), egitim, dogrulama, epoch=40)
        ax.plot(g["egitim_kayip"], label=f"lr={lr}")
        print(f"   lr={lr:<7} son eğitim loss {g['egitim_kayip'][-1]:.4f}  doğrulama %{g['dog_dogruluk'][-1] * 100:.1f}")
    ax.set_yscale("log")
    ax.set_title("1) Fırının ısısı: learning rate")
    ax.set_xlabel("epoch")
    ax.set_ylabel("eğitim kaybı (log)")
    ax.legend()

    # ---------- 2) Optimizer ----------
    print("\n🏃 DENEY 2: Optimizer yarışı (40 epoch)")
    ax = axes[0, 1]
    for ad, kur in [("SGD (lr=0.01)", lambda p: torch.optim.SGD(p, lr=0.01)),
                    ("SGD+Momentum (lr=0.01)", lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9)),
                    ("Adam (lr=0.001)", lambda p: torch.optim.Adam(p, lr=1e-3))]:
        torch.manual_seed(0)
        m = model_kur()
        g, _ = egit(m, kur(m.parameters()), egitim, dogrulama, epoch=40)
        ax.plot(np.array(g["dog_dogruluk"]) * 100, label=ad)
        print(f"   {ad:<24} doğrulama %{g['dog_dogruluk'][-1] * 100:.1f}")
    ax.set_title("2) Optimizer yarışı")
    ax.set_xlabel("epoch")
    ax.set_ylabel("doğrulama doğruluğu (%)")
    ax.legend()

    # ---------- 3) Ezbere karşı önlemler ----------
    print("\n🍞 DENEY 3: Ezbere karşı önlemler (150 epoch, sadece 300 eğitim örneği!)")
    ax = axes[1, 0]
    ayarlar = {
        "Önlem yok": dict(),
        "Dropout 0.5": dict(dropout=0.5),
        "Weight decay 0.05": dict(wd=0.05),
        "BatchNorm": dict(batchnorm=True),
        "Dropout+WD+BN": dict(dropout=0.5, wd=0.05, batchnorm=True),
    }
    for ad, a in ayarlar.items():
        torch.manual_seed(0)
        m = model_kur(dropout=a.get("dropout", 0), batchnorm=a.get("batchnorm", False))
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=a.get("wd", 0.0))
        g, en_iyi = egit(m, opt, egitim, dogrulama, epoch=150)
        cizgi, = ax.plot(g["dog_kayip"], label=ad)
        ax.plot(g["egitim_kayip"], ls=":", color=cizgi.get_color(), alpha=0.6)
        print(f"   {ad:<18} eğitim loss {g['egitim_kayip'][-1]:.4f} | doğrulama loss {g['dog_kayip'][-1]:.3f} "
              f"(en iyi {en_iyi[0]:.3f}, epoch {en_iyi[2]}) | doğrulama %{g['dog_dogruluk'][-1] * 100:.1f}")
    print("   💡 Hepsinde eğitim kaybı ~0 (ezber!) ama doğrulama kaybı önlemlerle daha düşük kalıyor.\n"
          "      Doğruluk farkları küçük: tek tohumla %1'lik farka güvenme (Sıra Sende 5'i dene).")
    ax.set_ylim(0, 1.0)
    ax.set_title("3) Ezbere karşı önlemler (düz: doğrulama, noktalı: eğitim)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("kayıp")
    ax.legend()

    # ---------- 4) Erken durdurma ----------
    print("\n⏱️ DENEY 4: Erken durdurma (sabır = 10 epoch)")
    torch.manual_seed(0)
    m = model_kur()
    g, (en_iyi_kayip, en_iyi_durum, en_iyi_epoch) = egit(
        m, torch.optim.Adam(m.parameters(), lr=1e-3), egitim, dogrulama, epoch=300, erken_durdur=10)
    son_kayip, son_dogruluk = olc(m, *test)
    m.load_state_dict(en_iyi_durum)
    iyi_kayip, iyi_dogruluk = olc(m, *test)
    print(f"   {len(g['dog_kayip'])}. epoch'ta durdu (300 yerine). En iyi epoch: {en_iyi_epoch}")
    print(f"   TEST → son model: loss {son_kayip:.3f}, %{son_dogruluk * 100:.1f} | "
          f"en iyi model: loss {iyi_kayip:.3f}, %{iyi_dogruluk * 100:.1f}")
    print("   💡 En iyi model daha düşük test kaybına sahip (olasılıkları daha iyi ayarlanmış).\n"
          f"      Doğruluktaki küçük fark ise gürültü düzeyinde. Üstelik {300 - len(g['dog_kayip'])} epoch'luk boşuna eğitimden kurtulduk!")
    ax = axes[1, 1]
    ax.plot(g["egitim_kayip"], label="eğitim")
    ax.plot(g["dog_kayip"], label="doğrulama")
    ax.axvline(en_iyi_epoch, color="green", ls="--", label=f"en iyi an (epoch {en_iyi_epoch})")
    ax.axvline(len(g["dog_kayip"]) - 1, color="red", ls=":", label="durduruldu")
    ax.set_title("4) Erken durdurma: ekmeği tam kıvamında çıkar")
    ax.set_xlabel("epoch")
    ax.legend()

    fig.suptitle("Rıfat Usta'nın Deney Laboratuvarı", fontsize=15)
    fig.tight_layout()
    fig.savefig(CIKTI / "deney_laboratuvari.png", dpi=90)
    print(f"\n✅ Grafik: {CIKTI / 'deney_laboratuvari.png'}")


if __name__ == "__main__":
    main()
