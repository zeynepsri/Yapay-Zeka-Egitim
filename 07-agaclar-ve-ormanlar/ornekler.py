"""🌳 Dünya 07: 20 Soru Oyunu (Karar ağaçları ve ormanlar)"""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

print("🌳 20 SORU OYUNU\n")

# --- Basit bir 20 soru: hayvan tahmini ---
#           canli  ucar  evde  miyavlar  4bacak
hayvanlar = {
    "kedi":   [1, 0, 1, 1, 1], "köpek": [1, 0, 1, 0, 1], "papağan": [1, 1, 1, 0, 0],
    "kartal": [1, 1, 0, 0, 0], "aslan": [1, 0, 0, 0, 1], "masa": [0, 0, 1, 0, 1],
    "uçak":   [0, 1, 0, 0, 0], "taş":   [0, 0, 0, 0, 0],
}
X = np.array(list(hayvanlar.values()))
y = list(hayvanlar.keys())
oyuncu = DecisionTreeClassifier(random_state=0).fit(X, y)
print("🧠 Ağacın seçtiği sorular:")
print(export_text(oyuncu, feature_names=["canli_mi", "ucar_mi", "evde_mi", "miyavlar_mi", "dort_bacak"]))
print(f"   Derinlik (en fazla soru sayısı): {oyuncu.get_depth()}, yaprak sayısı: {oyuncu.get_n_leaves()}")

# --- Gerçek veri: şarap türleri (sklearn ile gelir) ---
veri = load_wine()
X_tr, X_te, y_tr, y_te = train_test_split(veri.data, veri.target, test_size=0.3, random_state=1, stratify=veri.target)
print(f"\n🍷 Şarap veri seti: {veri.data.shape[0]} örnek, {veri.data.shape[1]} özellik, 3 sınıf")

print("\n📏 Derinlik ve ezberleme:")
print(f"   {'derinlik':>8} {'eğitim':>8} {'test':>8}")
for d in [1, 2, 3, 5, None]:
    agac = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_tr, y_tr)
    print(f"   {str(d):>8} {agac.score(X_tr, y_tr):>8.3f} {agac.score(X_te, y_te):>8.3f}"
          + ("   ← sınırsız: her örneği ayrı ayrı ezberledi" if d is None else ""))

# --- Tek ağaç ne kadar kararsız? ---
print("\n🎲 Verinin farklı yarılarıyla eğitilen 5 ağacın ilk sorusu:")
rng = np.random.default_rng(0)
for i in range(5):
    idx = rng.choice(len(X_tr), len(X_tr) // 2, replace=False)
    a = DecisionTreeClassifier(random_state=0).fit(X_tr[idx], y_tr[idx])
    print(f"   Ağaç {i + 1}: '{veri.feature_names[a.tree_.feature[0]]}' ≤ {a.tree_.threshold[0]:.2f} ?")

# --- Jüri: Random Forest ---
print("\n🌲 Ağaç sayısına göre Random Forest test skoru:")
for n in [1, 5, 25, 100, 300]:
    orman = RandomForestClassifier(n_estimators=n, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
    print(f"   {n:>4} ağaç: {orman.score(X_te, y_te):.3f}")

# --- Boosting ---
boost = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X_tr, y_tr)
print(f"\n🚀 Gradient Boosting test skoru: {boost.score(X_te, y_te):.3f}")

# --- Özellik önemi: hızlı yol vs güvenilir yol ---
print("\n🔍 Anlamsız bir 'kimlik' sütunu ekleyelim (her satırda farklı rastgele sayı):")
X_tr2 = np.column_stack([X_tr, rng.permutation(len(X_tr))])
X_te2 = np.column_stack([X_te, rng.permutation(len(X_te)) + 1000])
adlar = list(veri.feature_names) + ["kimlik_no"]
orman = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(X_tr2, y_tr)
perm = permutation_importance(orman, X_te2, y_te, n_repeats=20, random_state=0)
sira = np.argsort(orman.feature_importances_)[::-1]
print(f"   {'özellik':<30} {'ağaç önemi':>10} {'permütasyon':>12}")
for i in list(sira[:4]) + [len(adlar) - 1]:
    print(f"   {adlar[i]:<30} {orman.feature_importances_[i]:>10.3f} {perm.importances_mean[i]:>12.3f}")
print("   → kimlik_no'nun ağaç önemi sıfır değil ama permütasyon önemi ~0: aslında işe yaramıyor.")
