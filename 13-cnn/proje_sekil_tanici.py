"""
🛠️ Dünya 13 Projesi: Şekil Tanıyıcı 🔺⭕⬛⭐➕

1) Sentetik veri: 5 şekil, 32x32 (sekiller.py)
2) MLP vs CNN yarışı (doğruluk + parametre sayısı)
3) Kaydırma testi: merkezde eğit, köşelerde test et
4) İlk katman filtrelerini görselleştir
5) Bir yıldızın özellik haritaları

Çıktı: ciktilar/sekil_tanici.png   (CPU'da 1-2 dakika)
"""
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sekiller import SINIFLAR, sekil_veri_seti

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)
torch.set_num_threads(max(1, torch.get_num_threads()))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.ag = nn.Sequential(nn.Flatten(), nn.Linear(32 * 32, 256), nn.ReLU(),
                                nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, len(SINIFLAR)))

    def forward(self, x):
        return self.ag(x)


class SekilCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.goz = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 32 → 16
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 16 → 8
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),                     # 8
            nn.AdaptiveMaxPool2d(1),                                        # "resmin herhangi bir yerinde var mı?"
        )
        self.beyin = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(64, len(SINIFLAR)))

    def forward(self, x):
        return self.beyin(self.goz(x))


def egit(model, X, y, epoch=12, lr=2e-3):
    yukleyici = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=64, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch)
    for _ in range(epoch):
        model.train()
        for Xb, yb in yukleyici:
            kayip = nn.functional.cross_entropy(model(Xb), yb)
            opt.zero_grad()
            kayip.backward()
            opt.step()
        sched.step()
    return model


def dogruluk(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(torch.tensor(X)).argmax(1).numpy() == y).mean()


def parametre(model):
    return sum(p.numel() for p in model.parameters())


def main():
    X_tr, y_tr = sekil_veri_seti(6000, tohum=0)
    X_te, y_te = sekil_veri_seti(1500, tohum=1)
    print(f"🔺 Veri: {len(X_tr)} eğitim, {len(X_te)} test, sınıflar: {SINIFLAR}")

    # ---------- 2) MLP vs CNN ----------
    print("\n🏁 MLP vs CNN (her yerde konumlanmış şekiller)")
    sonuc = {}
    for ad, sinif in [("MLP", MLP), ("CNN", SekilCNN)]:
        torch.manual_seed(0)
        t0 = time.perf_counter()
        m = egit(sinif(), X_tr, y_tr)
        sonuc[ad] = m
        print(f"   {ad}: test %{dogruluk(m, X_te, y_te) * 100:.1f} | {parametre(m):>7,} parametre | {time.perf_counter() - t0:.0f} sn")

    # ---------- 3) Kaydırma testi ----------
    print("\n↔️ KAYDIRMA TESTİ: sadece MERKEZDEKİ şekillerle eğit, KÖŞELERDEKİLERLE test et")
    X_m, y_m = sekil_veri_seti(4000, konum="merkez", tohum=2)
    X_k, y_k = sekil_veri_seti(1000, konum="kose", tohum=3)
    X_mt, y_mt = sekil_veri_seti(1000, konum="merkez", tohum=4)
    kaydirma = {}
    for ad, sinif in [("MLP", MLP), ("CNN", SekilCNN)]:
        torch.manual_seed(0)
        m = egit(sinif(), X_m, y_m)
        kaydirma[ad] = (dogruluk(m, X_mt, y_mt), dogruluk(m, X_k, y_k))
        print(f"   {ad}: merkezde %{kaydirma[ad][0] * 100:.1f} → köşelerde %{kaydirma[ad][1] * 100:.1f}")
    print("   → CNN'nin fenerleri her yerde aynı deseni arar. MLP ise her pikseli ayrı ayrı ezberlemişti.")

    # ---------- 4-5) Görselleştirme ----------
    cnn = sonuc["CNN"]
    cnn.eval()
    yildiz = X_te[np.where(y_te == 3)[0][0]]
    with torch.no_grad():
        olas = torch.softmax(cnn(torch.tensor(yildiz)[None]), 1)[0].numpy()
        harita1 = cnn.goz[1](cnn.goz[0](torch.tensor(yildiz)[None]))[0].numpy()          # 1. conv + ReLU
        harita2 = cnn.goz[:5](torch.tensor(yildiz)[None])[0].numpy()                     # 2. conv + ReLU
    print(f"\n⭐ Örnek yıldız için tahmin: " + ", ".join(f"{s} %{p * 100:.0f}" for s, p in zip(SINIFLAR, olas)))

    fig = plt.figure(figsize=(16, 13))
    izgara = fig.add_gridspec(6, 8)

    ax = fig.add_subplot(izgara[0:2, 0:4])
    adlar = ["MLP\n(her yer)", "CNN\n(her yer)", "MLP\n(kaydırma)", "CNN\n(kaydırma)"]
    degerler = [dogruluk(sonuc["MLP"], X_te, y_te), dogruluk(sonuc["CNN"], X_te, y_te), kaydirma["MLP"][1], kaydirma["CNN"][1]]
    cubuk = ax.bar(adlar, np.array(degerler) * 100, color=["#bbb", "teal", "#bbb", "teal"])
    ax.bar_label(cubuk, fmt="%.0f%%")
    ax.set_ylim(0, 105)
    ax.set_title(f"Test doğruluğu  (MLP {parametre(sonuc['MLP']):,} / CNN {parametre(cnn):,} parametre)")

    ornek_X, ornek_y = sekil_veri_seti(8, konum="kose", tohum=9)
    for k in range(8):
        ax = fig.add_subplot(izgara[0 if k < 4 else 1, 4 + k % 4])
        ax.imshow(ornek_X[k, 0], cmap="gray")
        ax.set_title(f"köşe: {SINIFLAR[ornek_y[k]]}", fontsize=8)
        ax.axis("off")

    filtreler = cnn.goz[0].weight.detach().numpy()[:, 0]          # (16, 3, 3)
    for k in range(16):
        ax = fig.add_subplot(izgara[2 + k // 8, k % 8])
        ax.imshow(filtreler[k], cmap="RdBu_r")
        ax.set_title(f"fener {k + 1}", fontsize=8)
        ax.axis("off")

    ax = fig.add_subplot(izgara[4, 0])
    ax.imshow(yildiz[0], cmap="gray")
    ax.set_title("girdi: yıldız", fontsize=9)
    ax.axis("off")
    for k in range(7):
        ax = fig.add_subplot(izgara[4, k + 1])
        ax.imshow(harita1[k], cmap="magma")
        ax.set_title(f"katman1 harita {k + 1}", fontsize=8)
        ax.axis("off")
    for k in range(8):
        ax = fig.add_subplot(izgara[5, k])
        ax.imshow(harita2[k], cmap="magma")
        ax.set_title(f"katman2 harita {k + 1}", fontsize=8)
        ax.axis("off")
    fig.suptitle("CNN ile Şekil Tanıma: Sonuçlar, Öğrenilen Fenerler ve Özellik Haritaları", fontsize=14)
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil_tanici.png", dpi=85)
    torch.save(cnn.state_dict(), CIKTI / "sekil_cnn.pt")
    print(f"\n✅ Grafik: {CIKTI / 'sekil_tanici.png'}")


if __name__ == "__main__":
    main()
