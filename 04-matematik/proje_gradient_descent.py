"""
🛠️ Dünya 04 Projesi: Sıfırdan Gradient Descent ile Çizgi Uydurma 📉

Kafede sıcaklık arttıkça soğuk içecek satışı artıyor.
Hedef: satış ≈ w × sıcaklık + b  doğrusunu bulmak.

ML kütüphanesi YOK. Sadece:
  1) Hata (loss) fonksiyonu: MSE = tahminlerle gerçeklerin farkının karelerinin ortalaması
  2) Gradient: hatanın w ve b'ye göre eğimi
  3) Gradient descent döngüsü

Çıktı: ciktilar/gradient_descent.png
  - Veri ve çizginin adım adım düzelişi
  - Loss'un adımlara göre düşüşü
  - Hata dağının kontur haritası ve Pito'nun iniş yolu
  - Farklı learning rate'lerin karşılaştırması
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(4)

# ---------------- Veri: gerçek ilişki satış = 4.2 × sıcaklık + 15 (+ gürültü) ----------------
GERCEK_W, GERCEK_B = 4.2, 15.0
sicaklik = rng.uniform(5, 35, 80)
satis = GERCEK_W * sicaklik + GERCEK_B + rng.normal(0, 12, 80)

# 🪤 Ölçekleme: sıcaklık 5-35 arası, bu da gradientleri dengesiz yapar.
# Ortalaması 0, sapması 1 olacak şekilde standartlaştırıyoruz (Dünya 01'deki gibi).
x_ort, x_std = sicaklik.mean(), sicaklik.std()
x = (sicaklik - x_ort) / x_std
y = satis


def tahmin(w, b, x):
    return w * x + b


def loss(w, b):
    """Ortalama kare hata (MSE): dağın yüksekliği."""
    return np.mean((tahmin(w, b, x) - y) ** 2)


def gradyanlar(w, b):
    """MSE'nin w ve b'ye göre türevleri (zincir kuralı)."""
    hata = tahmin(w, b, x) - y          # her nokta için ne kadar yanıldık
    dw = 2 * np.mean(hata * x)
    db = 2 * np.mean(hata)
    return dw, db


def egit(lr, adim_sayisi=60, w=-20.0, b=0.0):
    yol = [(w, b, loss(w, b))]
    for _ in range(adim_sayisi):
        dw, db = gradyanlar(w, b)
        w -= lr * dw
        b -= lr * db
        yol.append((w, b, loss(w, b)))
        if not np.isfinite(yol[-1][2]) or yol[-1][2] > 1e9:
            break
    return np.array(yol)


def main():
    yol = egit(lr=0.1)
    w_son, b_son, l_son = yol[-1]

    # Standartlaştırılmış uzaydaki w, b'yi orijinal sıcaklık birimine geri çevir
    w_gercek_birim = w_son / x_std
    b_gercek_birim = b_son - w_son * x_ort / x_std

    print("📉 GRADIENT DESCENT İLE ÇİZGİ UYDURMA\n")
    for i in [0, 1, 2, 5, 10, 20, 40, 60]:
        w, b, l = yol[i]
        print(f"   adım {i:>2}: w={w:>8.3f}  b={b:>8.3f}  loss(MSE)={l:>10.2f}")
    print(f"\n🎯 Bulunan çizgi   : satış = {w_gercek_birim:.2f} × sıcaklık + {b_gercek_birim:.2f}")
    print(f"🔍 Gerçek ilişki   : satış = {GERCEK_W:.2f} × sıcaklık + {GERCEK_B:.2f}")
    print(f"📏 Ortalama hata   : ±{np.sqrt(l_son):.1f} içecek (gürültü 12 idi, daha iyisi zaten mümkün değil)")
    print(f"🔮 30°C'de tahmin  : {w_gercek_birim * 30 + b_gercek_birim:.0f} soğuk içecek")

    # Kontrol: NumPy'nin kapalı form çözümüyle karşılaştır
    w_np, b_np = np.polyfit(sicaklik, satis, 1)
    print(f"✅ np.polyfit ile   : satış = {w_np:.2f} × sıcaklık + {b_np:.2f}  (aynı!)")

    # ---------------- Grafikler ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.scatter(sicaklik, satis, alpha=0.6, label="Gerçek satışlar")
    xs = np.linspace(5, 35, 50)
    for i, renk in zip([0, 2, 5, 15, 60], ["#ddd", "#bbb", "#999", "#666", "crimson"]):
        w, b, _ = yol[i]
        ax.plot(xs, w * (xs - x_ort) / x_std + b, color=renk, lw=2 if i == 60 else 1.2, label=f"adım {i}")
    ax.set_title("Çizgi her adımda düzeliyor")
    ax.set_xlabel("Sıcaklık (°C)")
    ax.set_ylabel("Soğuk içecek satışı")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(yol[:, 2], marker=".", color="purple")
    ax.set_yscale("log")
    ax.set_title("Loss (hata) adım adım düşüyor (log ölçek)")
    ax.set_xlabel("Adım")
    ax.set_ylabel("MSE")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    W, B = np.meshgrid(np.linspace(-25, 60, 200), np.linspace(-20, 160, 200))
    L = np.mean((W[..., None] * x + B[..., None] - y) ** 2, axis=2)
    kontur = ax.contourf(W, B, np.log(L), levels=30, cmap="terrain")
    fig.colorbar(kontur, ax=ax, label="log(loss) = dağın yüksekliği")
    ax.plot(yol[:, 0], yol[:, 1], "o-", color="red", ms=3, label="Pito'nun yolu")
    ax.plot(yol[0, 0], yol[0, 1], "k^", ms=12, label="Başlangıç")
    ax.plot(w_son, b_son, "w*", ms=18, label="Vadi")
    ax.set_title("Hata dağının haritası ve iniş yolu")
    ax.set_xlabel("w (eğim)")
    ax.set_ylabel("b (kesişim)")
    ax.legend(loc="upper left")

    ax = axes[1, 1]
    for lr, renk in [(0.005, "gray"), (0.02, "orange"), (0.5, "green"), (0.85, "blue"), (1.02, "red")]:
        y_ = egit(lr, 60)[:, 2]
        ax.plot(y_, color=renk, label=f"lr={lr}")
    ax.set_yscale("log")
    ax.set_ylim(80, 1e5)
    ax.set_title("Adım büyüklüğü (learning rate) karşılaştırması")
    ax.set_xlabel("Adım")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle("Sisli Dağdan İniş: Gradient Descent", fontsize=16)
    fig.tight_layout()
    hedef = CIKTI / "gradient_descent.png"
    fig.savefig(hedef, dpi=100)
    print(f"\n✅ Grafik kaydedildi: {hedef}")

    print("\n🦶 Learning rate ve 60 adım sonraki loss:")
    for lr in [0.005, 0.02, 0.5, 0.85, 1.02]:
        son = egit(lr, 60)[-1, 2]
        yorum = "🐌 hâlâ iniyor" if son > 200 and lr < 0.1 else ("🤸 patladı" if son > 1e4 else "🏡 vadide")
        print(f"   lr={lr:<5}: {son:>14,.1f}  {yorum}")


if __name__ == "__main__":
    main()
