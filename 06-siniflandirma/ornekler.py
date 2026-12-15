"""🚪 Dünya 06: Kapıdaki Görevli (Sınıflandırma)"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("🚪 YAVUZ BEY'İN GÜVENLİK KAPISI\n")


# --- Sigmoid ---
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


for z in [-6, -2, 0, 2, 6]:
    print(f"σ({z:>2}) = {sigmoid(z):.3f}  {'█' * int(sigmoid(z) * 30)}")

# --- Accuracy yalanı: dengesiz veri ---
y_gercek = np.array([1] * 10 + [0] * 990)            # 1000 kişiden 10'u tehlikeli
herkesi_al = np.zeros(1000, dtype=int)                 # "Herkes masum" diyen tembel model
print(f"\n🪤 Herkesi içeri alan model: accuracy = %{accuracy_score(y_gercek, herkesi_al) * 100:.0f} 🎉  "
      f"recall = %{recall_score(y_gercek, herkesi_al) * 100:.0f} 😱")

# --- Gerçek bir veri: meme kanseri teşhisi (sklearn ile birlikte gelir) ---
veri = load_breast_cancer()
X, y = veri.data, 1 - veri.target            # 1 = kötü huylu (pozitif sınıf = yakalamak istediğimiz)
print(f"\n🏥 Meme kanseri veri seti: {X.shape[0]} hasta, {X.shape[1]} özellik, "
      f"kötü huylu oranı %{y.mean() * 100:.0f}")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
olcek = StandardScaler().fit(X_tr)
model = LogisticRegression(max_iter=1000).fit(olcek.transform(X_tr), y_tr)
p = model.predict_proba(olcek.transform(X_te))[:, 1]
tahmin = (p > 0.5).astype(int)

print("\n🔲 Confusion matrix (eşik 0.5):")
tn, fp, fn, tp = confusion_matrix(y_te, tahmin).ravel()
print(f"                  Gerçek kötü  Gerçek iyi")
print(f"   Model 'kötü'   TP = {tp:>4}     FP = {fp:>4}")
print(f"   Model 'iyi'    FN = {fn:>4}     TN = {tn:>4}")
print("\n📋 classification_report:")
print(classification_report(y_te, tahmin, target_names=["iyi huylu", "kötü huylu"], digits=3))
print(f"📉 AUC: {roc_auc_score(y_te, p):.4f}")

# --- Eşik ayarı ---
print("\n🎚️ Eşik değiştikçe (kanser taramasında FN çok pahalı!):")
print(f"   {'eşik':>5} {'precision':>10} {'recall':>8} {'kaçırılan hasta':>16}")
for esik in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
    k = (p > esik).astype(int)
    kacan = int(((k == 0) & (y_te == 1)).sum())
    print(f"   {esik:>5} {precision_score(y_te, k):>10.3f} {recall_score(y_te, k):>8.3f} {kacan:>16}")

# --- En önemli özellikler ---
print("\n🔍 Kötü huylu olasılığını en çok artıran 3 özellik:")
for i in np.argsort(model.coef_[0])[::-1][:3]:
    print(f"   {veri.feature_names[i]:<25} katsayı {model.coef_[0][i]:+.2f}")

# --- Çok sınıflı + softmax ---
from sklearn.datasets import load_iris

iris = load_iris()
m3 = LogisticRegression(max_iter=1000).fit(iris.data, iris.target)
olas = m3.predict_proba(iris.data[[0, 75, 140]])
print("\n🌸 3 sınıflı (iris) olasılıklar (softmax, her satırın toplamı 1):")
for satir in olas:
    print("  ", "  ".join(f"{ad}: %{o * 100:>4.1f}" for ad, o in zip(iris.target_names, satir)), f"| toplam = {satir.sum():.2f}")
