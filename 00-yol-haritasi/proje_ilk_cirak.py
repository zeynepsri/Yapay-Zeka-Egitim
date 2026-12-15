"""
🛠️ Dünya 00 Projesi: Pito'nun İlk Çırağı ☕🧊

Pito bir kahveci açtı. Müşteri SICAK mı SOĞUK mu içecek ister?
Özellikler: hava sıcaklığı (°C), saat (0-23), yağmur var mı (0/1)

Yarışma:
  🥊 Pito: kuralları elle yazıyor
  🥊 Çırak: geçmiş 1000 siparişe bakarak (karar ağacı) kendi kuralını öğreniyor

İkisi de daha önce GÖRMEDİKLERİ 300 siparişte sınanıyor.
(Siparişleri gerçekçi bir şekilde kendimiz üretiyoruz.)
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

rng = np.random.default_rng(42)


# ---------------- 1) Geçmiş siparişleri üret ----------------
def siparis_uret(n):
    """Gizli, karmaşık bir 'gerçek dünya' kuralıyla sipariş üretir.
    Pito da çırak da bu kuralı BİLMİYOR."""
    sicaklik = rng.uniform(-5, 38, n)
    saat = rng.integers(7, 24, n)
    yagmur = (rng.random(n) < 0.25).astype(int)

    soguk_isteme_egilimi = (
        (sicaklik - 20) / 6           # sıcak hava → soğuk içecek
        - 1.5 * yagmur                # yağmur → sıcak içecek
        - 2.5 * (saat < 10)           # sabah → kahve!
        + 0.6 * ((saat >= 13) & (saat <= 17))   # öğleden sonra → soğuk
    )
    olasilik = 1 / (1 + np.exp(-soguk_isteme_egilimi))
    soguk = (rng.random(n) < olasilik).astype(int)   # insanlar biraz da rastgele :)
    X = np.column_stack([sicaklik, saat, yagmur])
    return X, soguk


X, y = siparis_uret(1300)
X_egitim, X_test, y_egitim, y_test = train_test_split(X, y, test_size=300, random_state=0)
print(f"☕ Geçmiş sipariş: {len(X_egitim)} | 🧪 Sınav için ayrılan: {len(X_test)}")
print(f"   Soğuk içecek oranı: %{y.mean() * 100:.0f}\n")


# ---------------- 2) Pito'nun elle yazdığı kurallar ----------------
def pito_kurali(sicaklik, saat, yagmur):
    if yagmur:
        return 0                 # yağmurda herkes sıcak ister (değil mi?)
    if sicaklik > 25:
        return 1
    return 0


pito_tahmin = np.array([pito_kurali(*satir) for satir in X_test])
pito_basari = (pito_tahmin == y_test).mean()


# ---------------- 3) Çırak örneklerden öğreniyor ----------------
cirak = DecisionTreeClassifier(max_depth=3, random_state=0)
cirak.fit(X_egitim, y_egitim)
cirak_basari = cirak.score(X_test, y_test)

# ---------------- 4) Sonuç ----------------
print("🥊 SINAV SONUÇLARI (hiç görülmemiş 300 sipariş)")
print(f"   🤖 Pito'nun kuralları : %{pito_basari * 100:.1f} doğru  {'█' * int(pito_basari * 30)}")
print(f"   🧑‍🔧 Çırağın modeli    : %{cirak_basari * 100:.1f} doğru  {'█' * int(cirak_basari * 30)}")

print("\n🧠 Çırağın kendi bulduğu kurallar (1 = soğuk, 0 = sıcak):")
print(export_text(cirak, feature_names=["sicaklik", "saat", "yagmur"]))

onem = dict(zip(["sıcaklık", "saat", "yağmur"], cirak.feature_importances_))
print("📊 Çırağa göre en önemli bilgi:")
for ad, deger in sorted(onem.items(), key=lambda x: -x[1]):
    print(f"   {ad:<9} {'▇' * int(deger * 40)} %{deger * 100:.0f}")

print("\n🔮 Bugünün müşterileri:")
for sicaklik, saat, yagmur in [(30, 15, 0), (8, 8, 1), (22, 9, 0), (26, 19, 1)]:
    p = cirak.predict_proba([[sicaklik, saat, yagmur]])[0][1]
    karar = "🧊 Soğuk" if p > 0.5 else "☕ Sıcak"
    print(f"   {sicaklik:>3}°C, saat {saat:02d}:00, {'yağmurlu' if yagmur else 'açık   '} → {karar} (soğuk olasılığı %{p * 100:.0f})")

print("""
💡 Ders: Pito "sabah insanlar kahve ister" kuralını unutmuştu.
   Çırak bunu kimse söylemeden VERİDEN buldu.
   Ama dikkat: çırak da %100 değil. Çünkü insanların seçimi biraz rastgele.
   Hiçbir model rastgeleliği tahmin edemez.
""")
