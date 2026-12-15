"""📝 Dünya 09: Ezberci Öğrenci (Overfitting, CV, Leakage)"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(0)
print("📝 EZBER EMRE ve ANLAYAN ASLI\n")

# ===================== Az öğrenme / tam kıvam / ezber =====================
x = np.sort(rng.uniform(0, 1, 15))          # Sadece 15 nokta: az veri ezberi kolaylaştırır
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 15)
x_test = rng.uniform(0, 1, 200)
y_test = np.sin(2 * np.pi * x_test) + rng.normal(0, 0.2, 200)

print("📐 Polinom derecesi ve hata (MSE):")
sonuclar = []
for derece in [1, 3, 5, 10, 14]:
    m = make_pipeline(PolynomialFeatures(derece), LinearRegression()).fit(x[:, None], y)
    e = np.mean((m.predict(x[:, None]) - y) ** 2)
    t = np.mean((m.predict(x_test[:, None]) - y_test) ** 2)
    sonuclar.append((derece, e, t))
en_iyi_test = min(t for _, _, t in sonuclar)
print(f"   {'derece':>6} {'eğitim':>10} {'test':>12}")
for derece, e, t in sonuclar:
    if e > 0.1:
        teshis = "😴 az öğrenme (ikisi de kötü)"
    elif t > 2 * en_iyi_test:
        teshis = "🤓 EZBER (eğitim süper, test kötü)"
    else:
        teshis = "😊 tam kıvam"
    print(f"   {derece:>6} {e:>10.4f} {t:>12.4g}   {teshis}")

# ===================== Cross-validation =====================
X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
skorlar = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print(f"\n🔄 5-katlı CV doğruluk: {skorlar.round(3)} → {skorlar.mean():.3f} ± {skorlar.std():.3f}")

print("\n🎲 Tek bir bölmeye güvenmek: farklı random_state'lerle test skoru")
for rs in range(5):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=rs)
    print(f"   random_state={rs}: {model.fit(Xa, ya).score(Xb, yb):.3f}")
print("   → Tek bölme şansa bağlı. CV ortalaması daha güvenilir.")

# ===================== Ağaç derinliği: eğitim vs CV =====================
print("\n🌳 Karar ağacı derinliği (eğitim skoru vs CV skoru):")
for d in [1, 3, 5, 10, None]:
    agac = DecisionTreeClassifier(max_depth=d, random_state=0)
    egitim = agac.fit(X, y).score(X, y)
    cv = cross_val_score(agac, X, y, cv=5).mean()
    print(f"   max_depth={str(d):>4}: eğitim {egitim:.3f}  CV {cv:.3f}  (fark {egitim - cv:+.3f})")

# ===================== DATA LEAKAGE: rastgele veride harika skor! =====================
print("\n🕳️ SIZINTI DENEYİ: Tamamen RASTGELE veri (gerçek ilişki YOK, doğru skor ~%50 olmalı)")
X_rastgele = rng.normal(size=(100, 5000))           # 100 örnek, 5000 anlamsız özellik
y_rastgele = rng.integers(0, 2, 100)                 # yazı-tura etiketler

# ❌ YANLIŞ: önce bütün veriye bakarak en "iyi" 20 özelliği seç, sonra CV yap
secici = SelectKBest(f_classif, k=20).fit(X_rastgele, y_rastgele)
X_secili = secici.transform(X_rastgele)
yanlis = cross_val_score(LogisticRegression(max_iter=1000), X_secili, y_rastgele, cv=5).mean()

# ✅ DOĞRU: özellik seçimini Pipeline içine koy, her katta sadece o katın eğitim verisiyle yapılsın
dogru_model = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
dogru = cross_val_score(dogru_model, X_rastgele, y_rastgele, cv=KFold(5, shuffle=True, random_state=0)).mean()

print(f"   ❌ Sızıntılı CV skoru : %{yanlis * 100:.0f}  😱 (yazı-tura verisinde imkânsız bir başarı!)")
print(f"   ✅ Pipeline ile CV    : %{dogru * 100:.0f}  (gerçek: tahmin edilecek bir şey yok)")
print("   → Özellik seçici, test katlarının etiketlerini de görmüştü. Sınav soruları sızmıştı!")
