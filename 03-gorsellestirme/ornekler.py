"""📺 Dünya 03: Hava Durumu Spikeri (Matplotlib)

Her grafik türünden bir örnek → ciktilar/ornekler_*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(3)
print("📺 PİTO HAVA DURUMU STÜDYOSU\n")

# --- 1) Basit çizgi grafiği (plt yolu) ---
saatler = [6, 9, 12, 15, 18, 21]
sicaklik = [8, 11, 16, 17, 13, 10]
plt.figure(figsize=(6, 3))
plt.plot(saatler, sicaklik, marker="o")
plt.title("Yarın İstanbul")
plt.xlabel("Saat")
plt.ylabel("Sıcaklık (°C)")
plt.tight_layout()
plt.savefig(CIKTI / "ornekler_1_cizgi.png", dpi=110)
plt.close()

# --- 2) Altı grafik türü (fig, ax yolu) ---
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

# 📈 Çizgi: iki şehir
ax = axes[0, 0]
ax.plot(saatler, sicaklik, marker="o", label="İstanbul")
ax.plot(saatler, [s + 5 for s in sicaklik], marker="s", label="Antalya")
ax.set_title("Çizgi: Gün içinde sıcaklık")
ax.set_xlabel("Saat")
ax.set_ylabel("°C")
ax.legend()
ax.grid(alpha=0.3)

# 📊 Çubuk: şehirlere göre yağış
ax = axes[0, 1]
sehirler = ["Rize", "İstanbul", "Ankara", "Konya"]
yagis = [2300, 820, 390, 320]
ax.bar(sehirler, yagis, color="steelblue")
ax.set_title("Çubuk: Yıllık yağış (mm)")
for i, deger in enumerate(yagis):
    ax.text(i, deger + 30, str(deger), ha="center")

# 📶 Histogram: yıl boyu sıcaklık dağılımı
ax = axes[0, 2]
yillik = rng.normal(15, 7, 365)
ax.hist(yillik, bins=30, color="tomato", edgecolor="white")
ax.axvline(yillik.mean(), color="black", linestyle="--", label=f"ortalama {yillik.mean():.1f}°C")
ax.set_title("Histogram: Günlük sıcaklık dağılımı")
ax.legend()

# ⚫ Saçılım: sıcaklık vs dondurma satışı
ax = axes[1, 0]
sic = rng.uniform(0, 35, 200)
dondurma = 20 + sic * 6 + rng.normal(0, 25, 200)
ax.scatter(sic, dondurma, alpha=0.5)
ax.set_title("Saçılım: Sıcaklık ↑, dondurma ↑")
ax.set_xlabel("Sıcaklık (°C)")
ax.set_ylabel("Satılan dondurma")

# 📦 Kutu: mevsimler
ax = axes[1, 1]
mevsimler = {"Kış": rng.normal(7, 3, 90), "İlkbahar": rng.normal(15, 4, 90),
             "Yaz": rng.normal(26, 3, 90), "Sonbahar": rng.normal(17, 4, 90)}
ax.boxplot(list(mevsimler.values()), tick_labels=list(mevsimler.keys()))
ax.set_title("Kutu: Mevsimlere göre sıcaklık")
ax.set_ylabel("°C")

# 🟥 Isı haritası: korelasyon
ax = axes[1, 2]
nem = 90 - sic * 1.2 + rng.normal(0, 8, 200)
ruzgar = rng.uniform(0, 40, 200)
veri = np.vstack([sic, dondurma, nem, ruzgar])
kor = np.corrcoef(veri)
im = ax.imshow(kor, cmap="coolwarm", vmin=-1, vmax=1)
etiketler = ["sıcaklık", "dondurma", "nem", "rüzgar"]
ax.set_xticks(range(4), etiketler, rotation=30)
ax.set_yticks(range(4), etiketler)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{kor[i, j]:.2f}", ha="center", va="center")
ax.set_title("Isı haritası: Korelasyon")
fig.colorbar(im, ax=ax)

fig.suptitle("Hangi soruya hangi grafik?", fontsize=15)
fig.tight_layout()
fig.savefig(CIKTI / "ornekler_2_grafik_turleri.png", dpi=110)
plt.close(fig)

print("🔢 Korelasyonlar:")
for i in range(4):
    for j in range(i + 1, 4):
        print(f"   {etiketler[i]:>9} ↔ {etiketler[j]:<9}: {kor[i, j]:+.2f}")

# --- 3) Yanıltıcı vs dürüst grafik ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
partiler = ["A", "B"]
oylar = [50.5, 49.5]
ax1.bar(partiler, oylar, color=["orange", "gray"])
ax1.set_ylim(49, 51)
ax1.set_title("Yanıltıcı: A ezici üstün!?")
ax2.bar(partiler, oylar, color=["orange", "gray"])
ax2.set_ylim(0, 60)
ax2.set_title("Dürüst: Neredeyse eşit")
fig.tight_layout()
fig.savefig(CIKTI / "ornekler_3_yaniltici.png", dpi=110)
plt.close(fig)

print("\n✅ Grafikler kaydedildi:")
for p in sorted(CIKTI.glob("ornekler_*.png")):
    print("   ", p.name)
