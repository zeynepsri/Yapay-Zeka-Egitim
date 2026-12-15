"""🧦 Dünya 08: Çorap Çekmecesi (K-Means, DBSCAN, PCA, t-SNE)

Grafikler → ciktilar/ornekler_kumeleme.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_digits, make_blobs, make_moons
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
print("🧦 NURİYE HANIM'IN ÇORAP ÇEKMECESİ\n")

# --- K-Means adım adım (elle) ---
X, gercek = make_blobs(n_samples=300, centers=4, cluster_std=0.9, random_state=7)
rng = np.random.default_rng(1)
merkezler = X[rng.choice(len(X), 4, replace=False)]
for adim in range(10):
    uzaklik = np.linalg.norm(X[:, None, :] - merkezler[None, :, :], axis=2)   # (300, 4)
    atama = uzaklik.argmin(axis=1)                                            # en yakın merkez
    yeni = np.array([X[atama == k].mean(axis=0) for k in range(4)])
    kayma = np.linalg.norm(yeni - merkezler)
    merkezler = yeni
    print(f"   adım {adim + 1}: merkezler {kayma:.4f} kaydı")
    if kayma < 1e-6:
        print("   ✅ Merkezler oturdu!")
        break

# --- sklearn ile ---
print("\n🎯 K seçimi (dirsek + siluet):")
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"   K={k}: inertia={km.inertia_:>8.1f}  siluet={silhouette_score(X, km.labels_):.3f}"
          + ("  ← en iyi" if k == 4 else ""))

# --- Ölçekleme tuzağı ---
yas = rng.uniform(18, 70, 200)
harcama = rng.uniform(0, 100_000, 200)
X_tuzak = np.column_stack([yas, harcama])
olceksiz = KMeans(3, n_init=10, random_state=0).fit_predict(X_tuzak)
olcekli = KMeans(3, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(X_tuzak))
print("\n🪤 Ölçeklemeden kümeleme: gruplar arası yaş ortalamaları:",
      [round(yas[olceksiz == k].mean()) for k in range(3)], "→ yaş neredeyse hiç fark etmiyor!")
print("   Ölçekleyince                                       :",
      [round(yas[olcekli == k].mean()) for k in range(3)])

# --- Hilal: K-Means vs DBSCAN ---
Xm, _ = make_moons(400, noise=0.07, random_state=0)
km_ay = KMeans(2, n_init=10, random_state=0).fit_predict(Xm)
db_ay = DBSCAN(eps=0.2).fit_predict(Xm)
print(f"\n🌙 Hilal verisi: DBSCAN {len(set(db_ay) - {-1})} grup buldu, {int((db_ay == -1).sum())} aykırı nokta")

# --- PCA: 64 boyutlu rakamlar ---
digits = load_digits()
pca = PCA().fit(digits.data)
birikimli = np.cumsum(pca.explained_variance_ratio_)
print(f"\n🔦 El yazısı rakamlar: {digits.data.shape[1]} boyut (8x8 piksel)")
print(f"   2 bileşen bilginin %{birikimli[1] * 100:.0f}'ini, "
      f"%90 bilgi için {np.argmax(birikimli >= 0.9) + 1} bileşen yeterli")
X2 = PCA(2).fit_transform(digits.data)
print("   t-SNE hesaplanıyor (biraz sürebilir)...")
Xt = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(digits.data)

# --- Grafikler ---
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes[0, 0].scatter(X[:, 0], X[:, 1], c=atama, cmap="tab10", s=12)
axes[0, 0].scatter(merkezler[:, 0], merkezler[:, 1], c="black", marker="X", s=200)
axes[0, 0].set_title("Elle yazdığımız K-Means (K=4)")

inertialar = [KMeans(k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 9)]
axes[0, 1].plot(range(1, 9), inertialar, "o-")
axes[0, 1].axvline(4, ls="--", color="gray")
axes[0, 1].set_title("Dirsek yöntemi")
axes[0, 1].set_xlabel("K")
axes[0, 1].set_ylabel("inertia")

axes[0, 2].scatter(Xm[:, 0], Xm[:, 1], c=km_ay, cmap="coolwarm", s=10)
axes[0, 2].set_title("Hilal: K-Means beceremiyor")
axes[1, 0].scatter(Xm[:, 0], Xm[:, 1], c=db_ay, cmap="coolwarm", s=10)
axes[1, 0].set_title("Hilal: DBSCAN başarıyor")

for ax, veri, ad in [(axes[1, 1], X2, "PCA"), (axes[1, 2], Xt, "t-SNE")]:
    sc = ax.scatter(veri[:, 0], veri[:, 1], c=digits.target, cmap="tab10", s=6)
    for r in range(10):
        ax.text(*np.median(veri[digits.target == r], axis=0), str(r), fontsize=16, weight="bold")
    ax.set_title(f"64 boyutlu rakamlar → 2 boyut ({ad})")
fig.tight_layout()
fig.savefig(CIKTI / "ornekler_kumeleme.png", dpi=90)
print(f"\n✅ Grafik: {CIKTI / 'ornekler_kumeleme.png'}")
