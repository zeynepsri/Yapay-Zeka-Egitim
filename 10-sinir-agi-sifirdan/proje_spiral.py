"""
🛠️ Dünya 10 Projesi: NumPy ile Sinir Ağı, 3 Kollu Spiral 🌀

1) 3 kollu spiral veri üret (doğrusal modellerin ayıramayacağı bir şekil)
2) Lojistik regresyon dene → başarısız
3) Kendi yazdığımız SinirAgi ile eğit → başarılı
4) Karar sınırının eğitim boyunca nasıl şekillendiğini çiz
5) Farklı gizli katman boyutlarını karşılaştır

Çıktı: ciktilar/spiral.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from sinir_agi import SinirAgi

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)


def spiral_uret(n_sinif=3, n_nokta=200, gurultu=0.2, tohum=0):
    rng = np.random.default_rng(tohum)
    X, y = [], []
    for s in range(n_sinif):
        r = np.linspace(0.05, 1, n_nokta)
        aci = np.linspace(s * 4, (s + 1) * 4, n_nokta) + rng.normal(0, gurultu, n_nokta)
        X.append(np.column_stack([r * np.sin(aci), r * np.cos(aci)]))
        y.append(np.full(n_nokta, s))
    return np.vstack(X), np.concatenate(y)


def sinir_ciz(ax, tahmin_fonk, X, y, baslik):
    xx, yy = np.meshgrid(np.linspace(-1.1, 1.1, 250), np.linspace(-1.1, 1.1, 250))
    zz = tahmin_fonk(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.3, cmap="brg", levels=[-0.5, 0.5, 1.5, 2.5])
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="brg", s=8, edgecolor="k", linewidth=0.2)
    ax.set_title(baslik, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    X, y = spiral_uret()
    X_test, y_test = spiral_uret(tohum=1)
    print(f"🌀 Spiral: {len(X)} nokta, 3 sınıf")

    # --- Lojistik regresyon (doğrusal) ---
    lr_model = LogisticRegression(max_iter=1000).fit(X, y)
    print(f"\n❌ Lojistik regresyon test doğruluğu: %{lr_model.score(X_test, y_test) * 100:.1f} (şans %33)")

    # --- Sinir ağı ---
    ag = SinirAgi([2, 64, 64, 3], tohum=0)
    print(f"\n🏭 Sinir ağı: 2 → 64 → 64 → 3 ({ag.parametre_sayisi():,} ayar düğmesi)")
    anlik_goruntuler = {}

    def kaydet(epoch, model):
        if epoch in (1, 3, 6, 12, 2000):
            anlik_goruntuler[epoch] = [w.copy() for w in model.W], [b.copy() for b in model.b]

    gecmis = ag.egit(X, y, epoch=2000, lr=0.3, batch=64, rapor_araligi=400, geri_cagir=kaydet)
    print(f"\n✅ Sinir ağı test doğruluğu: %{ag.dogruluk(X_test, y_test) * 100:.1f}")

    # --- Gizli katman boyutu karşılaştırması ---
    print("\n📏 Gizli katman boyutu → test doğruluğu (1000 epoch):")
    boyut_sonuclari = {}
    for boyut in [2, 4, 8, 32]:
        m = SinirAgi([2, boyut, boyut, 3], tohum=0)
        m.egit(X, y, epoch=1000, lr=0.3, batch=64)
        boyut_sonuclari[boyut] = m
        print(f"   {boyut:>3} nöron: %{m.dogruluk(X_test, y_test) * 100:.1f}")

    # --- Grafikler ---
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    sinir_ciz(axes[0, 0], lr_model.predict, X, y, f"Lojistik regresyon\n%{lr_model.score(X_test, y_test) * 100:.0f} (düz çizgiler!)")
    gecici = SinirAgi([2, 64, 64, 3])
    for ax, epoch in zip(list(axes[0, 1:]) + list(axes[1, :2]), sorted(anlik_goruntuler)):
        gecici.W, gecici.b = anlik_goruntuler[epoch]
        sinir_ciz(ax, gecici.tahmin, X, y, f"Sinir ağı, epoch {epoch}\n%{gecici.dogruluk(X_test, y_test) * 100:.0f}")
    axes[1, 2].plot(gecmis)
    axes[1, 2].set_yscale("log")
    axes[1, 2].set_title("Loss (cross-entropy)")
    axes[1, 2].set_xlabel("epoch")
    axes[1, 3].axis("off")
    axes[1, 3].text(0.05, 0.5, "Karar sınırı eğitim boyunca\nadım adım kıvrılıyor.\n\nHer kıvrım, ReLU'ların\n"
                    "açılıp kapandığı yerlerden\ngeliyor.", fontsize=12, va="center")
    for ax, (boyut, m) in zip(axes[2], boyut_sonuclari.items()):
        sinir_ciz(ax, m.tahmin, X, y, f"{boyut} nöronlu gizli katmanlar\n%{m.dogruluk(X_test, y_test) * 100:.0f}")
    fig.suptitle("NumPy ile Sıfırdan Sinir Ağı: 3 Kollu Spiral", fontsize=15)
    fig.tight_layout()
    fig.savefig(CIKTI / "spiral.png", dpi=85)
    print(f"\n✅ Grafik: {CIKTI / 'spiral.png'}")


if __name__ == "__main__":
    main()
