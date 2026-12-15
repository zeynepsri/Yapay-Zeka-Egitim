"""🏠 Dünya 05: Emlakçı Hüseyin Bey (Doğrusal Regresyon)"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(5)
print("🏠 HÜSEYİN BEY'İN EMLAK OFİSİ\n")

# --- Basit veri: sadece metrekare ---
m2 = rng.uniform(50, 180, 200)
fiyat = 60_000 * m2 + 800_000 + rng.normal(0, 600_000, 200)     # TL

# 1) Elle: normal denklem (doğrusal regresyonun kapalı form çözümü)
X = np.column_stack([m2, np.ones_like(m2)])                      # [m², 1]
w, b = np.linalg.lstsq(X, fiyat, rcond=None)[0]
print(f"📐 Elle (en küçük kareler): fiyat = {w:,.0f} × m² + {b:,.0f}")

# 2) scikit-learn ile
model = LinearRegression().fit(m2.reshape(-1, 1), fiyat)        # X 2 boyutlu olmalı!
print(f"🤖 sklearn                 : fiyat = {model.coef_[0]:,.0f} × m² + {model.intercept_:,.0f}")
print(f"🔮 95 m² tahmini: {model.predict([[95]])[0]:,.0f} TL")

try:
    LinearRegression().fit(m2, fiyat)
except ValueError:
    print("🪤 X'i 1 boyutlu verince: ValueError (reshape(-1, 1) ya da df[['s']] kullan)")

# --- Çok özellikli veri ---
n = 600
df = pd.DataFrame({
    "m2": rng.uniform(50, 180, n).round(),
    "oda": rng.integers(1, 6, n),
    "bina_yasi": rng.integers(0, 60, n),
    "ilce": rng.choice(["Kadıköy", "Beşiktaş", "Esenyurt"], n),
})
ilce_primi = df["ilce"].map({"Kadıköy": 2_500_000, "Beşiktaş": 3_200_000, "Esenyurt": 0})
df["fiyat"] = (55_000 * df["m2"] + 250_000 * df["oda"] - 40_000 * df["bina_yasi"]
               + ilce_primi + 1_000_000 + rng.normal(0, 500_000, n)).round(-3)

# One-hot encoding
X = pd.get_dummies(df.drop(columns="fiyat"), columns=["ilce"], drop_first=True, dtype=int)
y = df["fiyat"]
print("\n🏷️ One-hot sonrası sütunlar:", list(X.columns))

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_tr, y_tr)
tahmin = model.predict(X_te)

print("\n🧠 Modelin öğrendiği 'Hüseyin Bey hesabı':")
for ad, katsayi in zip(X.columns, model.coef_):
    print(f"   {ad:<15} {katsayi:>+14,.0f} TL")
print(f"   {'sabit':<15} {model.intercept_:>+14,.0f} TL")
print("   (Beşiktaş referans ilçe: drop_first alfabetik ilkini düşürdü, diğerleri Beşiktaş'a göre fark)")

print("\n📐 Test metrikleri")
print(f"   MAE : {mean_absolute_error(y_te, tahmin):>12,.0f} TL")
print(f"   RMSE: {mean_squared_error(y_te, tahmin) ** 0.5:>12,.0f} TL")
print(f"   R²  : {r2_score(y_te, tahmin):>12.3f}")

# Ortalama tahmincisiyle kıyas (R² = 0 olan "aptal" model)
aptal = np.full_like(y_te, y_tr.mean(), dtype=float)
print(f"   Kıyas: her eve ortalama fiyatı söylesek MAE = {mean_absolute_error(y_te, aptal):,.0f} TL, R² = {r2_score(y_te, aptal):.3f}")

# --- Ölçekleme: doğru ve yanlış yol ---
olcek = StandardScaler()
X_tr_o = olcek.fit_transform(X_tr)       # ✅ sadece eğitimden öğren
X_te_o = olcek.transform(X_te)           # ✅ testi aynı ölçüyle dönüştür
print(f"\n⚖️ Ölçekli eğitim verisi: ortalama ≈ {X_tr_o.mean():.3f}, sapma ≈ {X_tr_o.std():.3f}")

# --- Polinom: eğri ilişki ---
yas = rng.uniform(0, 100, 300)
yas_fiyati = 5_000_000 - 120_000 * yas + 1_300 * yas ** 2 + rng.normal(0, 300_000, 300)  # tarihi binalar pahalanıyor
duz = LinearRegression().fit(yas.reshape(-1, 1), yas_fiyati)
poli = PolynomialFeatures(degree=2, include_bias=False)
egri = LinearRegression().fit(poli.fit_transform(yas.reshape(-1, 1)), yas_fiyati)
print(f"\n〰️ Bina yaşı → fiyat:  düz çizgi R² = {duz.score(yas.reshape(-1, 1), yas_fiyati):.3f}  |  "
      f"polinom (x²) R² = {egri.score(poli.transform(yas.reshape(-1, 1)), yas_fiyati):.3f}")

# --- Ridge ve Lasso ---
gurultu = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"anlamsiz_{i}" for i in range(10)])
X_cok = pd.concat([X.reset_index(drop=True), gurultu], axis=1)
X_cok_o = StandardScaler().fit_transform(X_cok)
print("\n🔒 Lasso anlamsız özellikleri sıfırlıyor mu? (alpha=50.000)")
lasso = Lasso(alpha=50_000).fit(X_cok_o, y)
sifir = [ad for ad, k in zip(X_cok.columns, lasso.coef_) if abs(k) < 1e-6]
print(f"   Sıfırlanan {len(sifir)} özellik: {sifir}")
for alpha in [0.01, 100, 10_000]:
    k = Ridge(alpha=alpha).fit(X_cok_o, y).coef_
    print(f"   Ridge alpha={alpha:<7} → katsayıların büyüklüğü (ortalama |k|): {np.abs(k).mean():>12,.0f}")
