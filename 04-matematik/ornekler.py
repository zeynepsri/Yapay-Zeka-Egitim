"""⛰️ Dünya 04: Sisli Dağdan İniş (Yapay zekâ için matematik)"""
import numpy as np

print("⛰️ AHMET DEDE'NİN DAĞI\n")

# ===================== VEKTÖRLER ve BENZERLİK =====================
#                 aksiyon romantik komedi bilimkurgu
pito = np.array([5, 0, 3, 4])
ayse = np.array([4, 1, 2, 5])
mert = np.array([0, 5, 4, 0])


def kosinus(a, b):
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))


print("🎬 Film zevki benzerliği")
print(f"   Pito·Ayşe nokta çarpımı = {pito @ ayse} | kosinüs = {kosinus(pito, ayse):.2f} 🤝")
print(f"   Pito·Mert nokta çarpımı = {pito @ mert} | kosinüs = {kosinus(pito, mert):.2f} 🤷")

# Basit öneri: Pito'ya en benzeyenin sevdiği, Pito'nun izlemediği tür
herkes = {"Ayşe": ayse, "Mert": mert}
en_benzer = max(herkes, key=lambda ad: kosinus(pito, herkes[ad]))
print(f"   → Pito'ya en benzeyen: {en_benzer}")

# ===================== MATRİS: dönüşüm makinesi =====================
#                  süt kahve çikolata
tarifler = np.array([[1, 1, 0],     # latte
                     [1, 0, 1],     # sıcak çikolata
                     [1, 1, 1]])    # mocha
siparis = np.array([10, 4, 6])
print(f"\n☕ Sipariş {siparis} → malzeme ihtiyacı (süt, kahve, çikolata): {siparis @ tarifler}")

# Bir "katman": 3 girdi → 4 çıktı
rng = np.random.default_rng(0)
girdi = np.array([0.5, -1.0, 2.0])          # (3,)
agirliklar = rng.normal(size=(3, 4))        # (3, 4)
print(f"🧱 Katman: {girdi.shape} @ {agirliklar.shape} → {(girdi @ agirliklar).shape}")
try:
    agirliklar @ agirliklar
except ValueError:
    print("❌ (3,4) @ (3,4) çalışmaz: içteki boyutlar eşit değil!")


# ===================== TÜREV =====================
def f(x):
    return (x - 3) ** 2


def egim(fonk, x, h=1e-5):
    return (fonk(x + h) - fonk(x)) / h


print("\n📐 f(x) = (x - 3)² için eğim:")
for x in [0, 2, 3, 5]:
    yon = "→ sağa git" if egim(f, x) < -1e-3 else ("← sola git" if egim(f, x) > 1e-3 else "🏡 vadidesin!")
    print(f"   x={x}: sayısal eğim {egim(f, x):+.3f} | formül 2(x-3) = {2 * (x - 3):+d}   {yon}")

# ===================== GRADIENT DESCENT =====================
print("\n⬇️ Gradient descent (lr=0.1, başlangıç x=0)")
x = 0.0
for adim in range(1, 31):
    x = x - 0.1 * 2 * (x - 3)
    if adim in (1, 2, 3, 5, 10, 20, 30):
        print(f"   adım {adim:>2}: x = {x:.5f}  yükseklik = {f(x):.6f}")

print("\n🦶 Farklı adım büyüklükleri (20 adım sonra x):")
for lr in [0.001, 0.01, 0.1, 0.5, 0.9, 1.05]:
    x = 0.0
    for _ in range(20):
        x -= lr * 2 * (x - 3)
    durum = "🐌 çok yavaş" if abs(x - 3) > 1 and abs(x) < 3 else ("🤸 patladı!" if abs(x) > 10 else "✅")
    print(f"   lr={lr:<6} → x = {x:>12.4f}  {durum}")


# --- 2 boyutlu dağ ---
def dag2(p):
    x, y = p
    return (x - 2) ** 2 + 3 * (y + 1) ** 2


def gradyan2(p):
    x, y = p
    return np.array([2 * (x - 2), 6 * (y + 1)])


p = np.array([0.0, 0.0])
for _ in range(100):
    p = p - 0.1 * gradyan2(p)
print(f"\n🗺️ 2 boyutlu dağın vadisi: {p.round(4)} (beklenen [2, -1]), yükseklik {dag2(p):.6f}")

# ===================== İSTATİSTİK =====================
boylar = rng.normal(170, 8, 10_000)
maaslar = np.append(rng.normal(35_000, 5_000, 99), 5_000_000)   # bir milyarder 🤑
print("\n🎲 İstatistik")
print(f"   Boy: ortalama {boylar.mean():.1f} cm, sapma {boylar.std():.1f} cm")
print(f"   Boyların %{((boylar > 162) & (boylar < 178)).mean() * 100:.0f}'i ortalamanın ±1 sapması içinde (normal dağılım!)")
print(f"   Maaş ortalaması: {maaslar.mean():>12,.0f} TL  ← milyarder bozdu")
print(f"   Maaş medyanı   : {np.median(maaslar):>12,.0f} TL  ← medyan etkilenmedi ✅")
