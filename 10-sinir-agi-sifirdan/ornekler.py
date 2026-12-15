"""🏭 Dünya 10: Montaj Hattı (Sinir ağını adım adım, elle)"""
import numpy as np

print("🏭 SERKAN BEY'İN MONTAJ HATTI\n")
rng = np.random.default_rng(0)

# ===================== 1) Tek nöron =====================
x = np.array([0.5, -1.2, 3.0])
w = np.array([0.8, 0.1, -0.4])
b = 0.2
z = x @ w + b
print(f"⚙️ Tek nöron: z = x·w + b = {z:.3f}")
print(f"   ReLU(z) = {max(0, z):.3f} | sigmoid(z) = {1 / (1 + np.exp(-z)):.3f}")

# ===================== 2) Aktivasyonsuz katmanlar = tek katman =====================
W1, W2 = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
iki_katman = (x @ W1) @ W2
tek_katman = x @ (W1 @ W2)
print(f"\n🪤 Aktivasyonsuz 2 katman {iki_katman.round(3)} = tek katman {tek_katman.round(3)} → aynı!")

# ===================== 3) Cross-entropy cezaları =====================
print("\n📉 Cross-entropy: doğru sınıfa verilen olasılık → ceza")
for p in [0.99, 0.9, 0.5, 0.1, 0.01]:
    print(f"   %{p * 100:>4.0f} → {-np.log(p):.2f}  {'▇' * int(-np.log(p) * 6)}")

# ===================== 4) XOR: tek nöron yapamaz, küçük ağ yapar =====================
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0])

# Tek nöron (lojistik regresyon) ile XOR
w, b = rng.normal(size=2), 0.0
for _ in range(5000):
    p = 1 / (1 + np.exp(-(X @ w + b)))
    w -= 0.5 * X.T @ (p - y) / 4
    b -= 0.5 * (p - y).mean()
print(f"\n❌ Tek nöron XOR tahminleri: {(1 / (1 + np.exp(-(X @ w + b)))).round(2)}  (hedef [0 1 1 0])")

# ===================== 5) 2 katmanlı ağ: ileri + geri, satır satır =====================
print("\n🏭 2 katmanlı ağ (2 → 4 → 2), backprop elle:")
W1 = rng.normal(0, 1, (2, 4)); b1 = np.zeros(4)
W2 = rng.normal(0, 1, (4, 2)); b2 = np.zeros(2)
lr = 0.5
for epoch in range(1, 3001):
    # --- İLERİ: malzeme hattan akıyor ---
    z1 = X @ W1 + b1                    # (4, 2) @ (2, 4) → (4, 4)
    h1 = np.maximum(0, z1)              # ReLU
    z2 = h1 @ W2 + b2                   # (4, 4) @ (4, 2) → (4, 2)
    e = np.exp(z2 - z2.max(axis=1, keepdims=True))
    olas = e / e.sum(axis=1, keepdims=True)                      # softmax
    loss = -np.log(olas[np.arange(4), y]).mean()                 # cross-entropy

    # --- GERİ: suç sondan başa dağıtılıyor ---
    d2 = olas.copy(); d2[np.arange(4), y] -= 1; d2 /= 4         # "ne kadar yanıldın?"
    dW2 = h1.T @ d2;  db2 = d2.sum(axis=0)                       # 2. istasyonun payı
    d1 = d2 @ W2.T                                               # suçu geri aktar
    d1[z1 <= 0] = 0                                              # kapalı ReLU suç almaz
    dW1 = X.T @ d1;   db1 = d1.sum(axis=0)                       # 1. istasyonun payı

    # --- GÜNCELLE: herkes düğmesini biraz çevirsin ---
    W1 -= lr * dW1; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2

    if epoch in (1, 10, 100, 1000, 3000):
        print(f"   epoch {epoch:>4}: loss {loss:.4f}  tahmin {olas.argmax(axis=1)}")

print(f"✅ XOR çözüldü mü? {np.array_equal(olas.argmax(axis=1), y)}  "
      f"(1 olma olasılıkları: {olas[:, 1].round(3)})")

# ===================== 6) Sıfır başlatma tuzağı =====================
W1z = np.zeros((2, 4)); W2z = np.zeros((4, 2))
z1 = X @ W1z
print(f"\n🪤 Sıfırla başlatınca gizli nöronların çıktıları: {np.maximum(0, z1)[3]} → hepsi aynı, simetri bozulamaz!")
