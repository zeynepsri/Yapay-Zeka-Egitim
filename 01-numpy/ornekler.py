"""🥚 Dünya 01: Yumurta Kolisi (NumPy)"""
import time

import numpy as np

print("🥚 KADİR ABİ'NİN YUMURTA ÇİFTLİĞİ\n")

# --- Liste vs dizi ---
liste = [62, 58, 65]
print("Liste * 2 :", liste * 2, "  ← tekrarladı")
print("Dizi * 2  :", np.array(liste) * 2, "  ← her elemanı çarptı")

# --- Koli ve shape ---
koli = np.array([
    [62, 58, 65, 60, 59],
    [61, 64, 57, 63, 60],
    [59, 62, 66, 58, 61],
])
print(f"\n📦 Koli shape={koli.shape}, ndim={koli.ndim}, size={koli.size}, dtype={koli.dtype}")

# --- Hazır koliler ---
rng = np.random.default_rng(42)
print("arange   :", np.arange(0, 10, 2))
print("linspace :", np.linspace(0, 1, 5))
agirliklar = rng.normal(loc=60, scale=3, size=30_000)   # 30.000 yumurta
print(f"🥚 30.000 yumurta: ortalama {agirliklar.mean():.2f} g, sapma {agirliklar.std():.2f} g")

# --- İndeksleme / dilimleme ---
print("\n🎯 Seçmek")
print("  koli[0, 2]       :", koli[0, 2])
print("  koli[:, 0]       :", koli[:, 0])
print("  koli[0:2, 1:4]   :\n", koli[0:2, 1:4])

# --- Boolean maskeleme ---
print("\n🎭 Maske")
print("  62'den ağırlar   :", koli[koli > 62])
print("  Kaç tane?        :", (koli > 62).sum())
buyuk_oran = (agirliklar > 63).mean()
print(f"  30.000 içinde 63 g üstü oranı: %{buyuk_oran * 100:.1f}")

# --- İstatistik ve axis ---
print("\n📊 axis")
print("  Genel ortalama   :", koli.mean().round(2))
print("  Sütun ort (axis=0):", koli.mean(axis=0).round(2), "→ shape", koli.mean(axis=0).shape)
print("  Satır ort (axis=1):", koli.mean(axis=1).round(2), "→ shape", koli.mean(axis=1).shape)
print("  En ağır yumurtanın yeri:", tuple(int(i) for i in np.unravel_index(koli.argmax(), koli.shape)))

# --- Broadcasting ---
duzeltme = np.array([1, -2, 0, 3, -1])
print("\n📡 Broadcasting (3,5) + (5,):\n", koli + duzeltme)
satir_duzeltme = np.array([[10], [20], [30]])        # (3, 1)
print("📡 (3,5) + (3,1):\n", koli + satir_duzeltme)
try:
    koli + np.array([1, 2, 3])
except ValueError as hata:
    print("❌ (3,5) + (3,):", hata)

# --- Standardizasyon (ML'de çok yapılır) ---
notlar = rng.integers(30, 100, size=(30, 4)).astype(float)
std_notlar = (notlar - notlar.mean(axis=0)) / notlar.std(axis=0)
print("\n📏 Standardize edilmiş sütun ortalamaları:", std_notlar.mean(axis=0).round(6))
print("   Standardize edilmiş sütun sapmaları  :", std_notlar.std(axis=0).round(6))

# --- Reshape ---
x = np.arange(12)
print("\n🔁 reshape(3, 4):\n", x.reshape(3, 4))
print("   .T shape:", x.reshape(3, 4).T.shape, "| reshape(2, -1):", x.reshape(2, -1).shape)

# --- Matris çarpımı ---
A = np.array([[1, 2], [3, 4]])
B = np.array([[5], [6]])
print("\n✖️ A @ B =", (A @ B).ravel(), "| A * A (eleman eleman):", (A * A).ravel())

# --- Döngüsüz uzaklık matrisi ---
P = rng.random((100, 2))
Q = rng.random((50, 2))
uzakliklar = np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(axis=2))
print("\n📍 100x50 uzaklık matrisi shape:", uzakliklar.shape)

# --- Hız yarışı ---
N = 1_000_000
sayilar = list(range(N))
dizi = np.arange(N, dtype=np.int64)

t0 = time.perf_counter()
sonuc1 = sum(s * s for s in sayilar)
t_dongu = time.perf_counter() - t0

t0 = time.perf_counter()
sonuc2 = int((dizi * dizi).sum())
t_numpy = time.perf_counter() - t0

print(f"\n🏎️ {N:,} sayının kareleri toplamı")
print(f"   Python döngüsü: {t_dongu:.3f} sn 🐢")
print(f"   NumPy         : {t_numpy:.3f} sn 🚀  ({t_dongu / t_numpy:.0f} kat hızlı)")
print(f"   Sonuçlar aynı mı? {sonuc1 == sonuc2}")
