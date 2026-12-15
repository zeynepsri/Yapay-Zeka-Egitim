"""
🛠️ Dünya 11 Projesi: El Yazısı Rakam Tanıyıcı ✍️

Veri: sklearn.datasets.load_digits → 1797 rakam, 8x8 gri piksel (internet gerektirmez)

1) Veriyi tensöre çevir, DataLoader kur
2) nn.Module ile model
3) 5 adımlık eğitim döngüsü + eğitim/test kaybı takibi
4) Confusion matrix: hangi rakamlar karışıyor?
5) En emin olduğu ve en çok yanıldığı örnekler
6) Kaydet → yükle → kontrol

Çıktılar: ciktilar/rakam_tanici.png, modeller/rakam_tanici.pt
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

KOK = Path(__file__).parent
(KOK / "ciktilar").mkdir(exist_ok=True)
(KOK / "modeller").mkdir(exist_ok=True)
torch.manual_seed(42)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


class RakamTanici(nn.Module):
    def __init__(self, girdi=64, gizli=128, sinif=10):
        super().__init__()
        self.katmanlar = nn.Sequential(
            nn.Linear(girdi, gizli),
            nn.ReLU(),
            nn.Linear(gizli, gizli // 2),
            nn.ReLU(),
            nn.Linear(gizli // 2, sinif),     # logit
        )

    def forward(self, x):
        return self.katmanlar(x)


def degerlendir(model, yukleyici, kayip_fonk):
    model.eval()
    toplam_kayip, dogru, n = 0.0, 0, 0
    with torch.no_grad():
        for Xb, yb in yukleyici:
            Xb, yb = Xb.to(CIHAZ), yb.to(CIHAZ)
            cikti = model(Xb)
            toplam_kayip += kayip_fonk(cikti, yb).item() * len(yb)
            dogru += (cikti.argmax(dim=1) == yb).sum().item()
            n += len(yb)
    return toplam_kayip / n, dogru / n


def main():
    # ---------- 1) Veri ----------
    digits = load_digits()
    X = digits.data / 16.0                                  # Pikseller 0-16 arası → 0-1
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    tensor = lambda a, tip=torch.float32: torch.tensor(a, dtype=tip)
    egitim = DataLoader(TensorDataset(tensor(X_tr), tensor(y_tr, torch.long)), batch_size=64, shuffle=True)
    test = DataLoader(TensorDataset(tensor(X_te), tensor(y_te, torch.long)), batch_size=256)
    print(f"✍️ {len(X_tr)} eğitim, {len(X_te)} test rakamı | cihaz: {CIHAZ}")

    # ---------- 2) Model ----------
    model = RakamTanici().to(CIHAZ)
    print(f"🧱 Model: {sum(p.numel() for p in model.parameters()):,} parametre")
    kayip_fonk = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ---------- 3) Eğitim ----------
    gecmis = {"egitim_kayip": [], "test_kayip": [], "test_dogruluk": []}
    for epoch in range(1, 41):
        model.train()
        toplam, n = 0.0, 0
        for Xb, yb in egitim:
            Xb, yb = Xb.to(CIHAZ), yb.to(CIHAZ)
            cikti = model(Xb)                       # 1️⃣
            kayip = kayip_fonk(cikti, yb)           # 2️⃣
            optimizer.zero_grad()                   # 3️⃣
            kayip.backward()                        # 4️⃣
            optimizer.step()                        # 5️⃣
            toplam += kayip.item() * len(yb)
            n += len(yb)
        t_kayip, t_dogru = degerlendir(model, test, kayip_fonk)
        gecmis["egitim_kayip"].append(toplam / n)
        gecmis["test_kayip"].append(t_kayip)
        gecmis["test_dogruluk"].append(t_dogru)
        if epoch % 5 == 0:
            print(f"   epoch {epoch:>2}: eğitim loss {toplam / n:.4f} | test loss {t_kayip:.4f} | test doğruluk %{t_dogru * 100:.1f}")

    # ---------- 4) Confusion matrix ----------
    model.eval()
    with torch.no_grad():
        logit = model(tensor(X_te).to(CIHAZ)).cpu()
    olas = torch.softmax(logit, dim=1).numpy()
    tahmin = olas.argmax(axis=1)
    cm = confusion_matrix(y_te, tahmin)
    karisan = [(cm[i, j], i, j) for i in range(10) for j in range(10) if i != j and cm[i, j] > 0]
    print(f"\n🎯 Son test doğruluğu: %{(tahmin == y_te).mean() * 100:.2f}")
    print("🔀 En çok karışan rakamlar:", ", ".join(f"{i}→{j} ({c} kez)" for c, i, j in sorted(karisan, reverse=True)[:4]))

    # ---------- 5) En emin / en çok yanılan ----------
    guven = olas.max(axis=1)
    yanlis = np.where(tahmin != y_te)[0]
    en_kotu = yanlis[np.argsort(-guven[yanlis])][:5]          # emin ama yanlış!
    en_emin = np.argsort(-guven)[:5]

    # ---------- 6) Kaydet / yükle ----------
    yol = KOK / "modeller" / "rakam_tanici.pt"
    torch.save(model.state_dict(), yol)
    yeni = RakamTanici().to(CIHAZ)
    yeni.load_state_dict(torch.load(yol, map_location=CIHAZ))
    _, kontrol = degerlendir(yeni, test, kayip_fonk)
    print(f"💾 Kaydedildi ({yol.stat().st_size / 1024:.0f} KB), yüklenen model doğruluğu: %{kontrol * 100:.2f} (aynı ✅)")

    # ---------- Grafik ----------
    fig = plt.figure(figsize=(15, 10))
    izgara = fig.add_gridspec(4, 15)
    ax = fig.add_subplot(izgara[0:2, 0:5])
    ax.plot(gecmis["egitim_kayip"], label="eğitim")
    ax.plot(gecmis["test_kayip"], label="test")
    ax.set_title("Kayıp (loss)")
    ax.set_xlabel("epoch")
    ax.legend()
    ax = fig.add_subplot(izgara[0:2, 5:10])
    ax.plot(np.array(gecmis["test_dogruluk"]) * 100, color="green")
    ax.set_title("Test doğruluğu (%)")
    ax.set_xlabel("epoch")
    ax = fig.add_subplot(izgara[0:2, 10:15])
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title("Confusion matrix")

    for satir, (indisler, baslik) in enumerate([(en_emin, "En emin olduğu"), (en_kotu, "Emin ama YANLIŞ")]):
        for k, idx in enumerate(indisler):
            ax = fig.add_subplot(izgara[2 + satir, k * 3:(k + 1) * 3])
            ax.imshow(X_te[idx].reshape(8, 8), cmap="gray_r")
            renk = "green" if tahmin[idx] == y_te[idx] else "red"
            ax.set_title(f"{baslik}\ntahmin {tahmin[idx]}, gerçek {y_te[idx]} (%{guven[idx] * 100:.0f} emin)", fontsize=9, color=renk)
            ax.axis("off")
    fig.suptitle("PyTorch ile El Yazısı Rakam Tanıyıcı", fontsize=14)
    fig.tight_layout()
    fig.savefig(KOK / "ciktilar" / "rakam_tanici.png", dpi=90)
    print(f"✅ Grafik: {KOK / 'ciktilar' / 'rakam_tanici.png'}")


if __name__ == "__main__":
    main()
