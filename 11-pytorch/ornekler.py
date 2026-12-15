"""🧱 Dünya 11: Lego Atölyesi (PyTorch temelleri)"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
print("🧱 CAN'IN LEGO ATÖLYESİ\n")

# ===================== Tensörler =====================
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("🔥 Tensör:\n", x, "\n   shape:", x.shape, "| dtype:", x.dtype)
print("   x @ x =", (x @ x).tolist(), "| x.mean(dim=0) =", x.mean(dim=0).tolist())
np_dizi = np.arange(4.0)
print("   NumPy → torch:", torch.from_numpy(np_dizi), "| torch → NumPy:", x.numpy().ravel())
cihaz = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("   Kullanılacak cihaz:", cihaz)

# ===================== Autograd =====================
w = torch.tensor(2.0, requires_grad=True)
y = w * 3.0 ** 2 + 5
y.backward()
print(f"\n🪄 y = w·x² + 5, x=3 → dy/dw = {w.grad.item()} (beklenen x² = 9)")

w = torch.tensor(1.0, requires_grad=True)
(3 * w ** 3 + 2 * w).backward()
print(f"   y = 3w³ + 2w, w=1 → dy/dw = {w.grad.item()} (beklenen 9w² + 2 = 11)")

# Gradient birikme tuzağı
w = torch.tensor(1.0, requires_grad=True)
for i in range(3):
    (w * 5).backward()
    print(f"   🪤 {i + 1}. backward sonrası w.grad = {w.grad.item()} (sıfırlanmazsa birikir!)")

# ===================== Autograd ile gradient descent (Dünya 04'ün PyTorch hali) =====================
xs = torch.linspace(5, 35, 80)
ys = 4.2 * xs + 15 + torch.randn(80) * 12
xs_o = (xs - xs.mean()) / xs.std()
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
opt = torch.optim.SGD([w, b], lr=0.1)
for _ in range(100):
    kayip = ((w * xs_o + b - ys) ** 2).mean()
    opt.zero_grad()
    kayip.backward()                          # türevleri BİZ yazmadık!
    opt.step()
print(f"\n⛰️ Autograd ile çizgi uydurma: loss {kayip.item():.1f}, eğim {(w / xs.std()).item():.2f} (gerçek 4.2)")

# ===================== nn.Module =====================
model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
print(f"\n🧱 Model:\n{model}\n   Toplam parametre: {sum(p.numel() for p in model.parameters()):,}")

# ===================== Spiral'i PyTorch ile çöz (Dünya 10'u hatırla!) =====================
def spiral(n=200, tohum=0):
    rng = np.random.default_rng(tohum)
    X, y = [], []
    for s in range(3):
        r = np.linspace(0.05, 1, n)
        a = np.linspace(s * 4, (s + 1) * 4, n) + rng.normal(0, 0.2, n)
        X.append(np.column_stack([r * np.sin(a), r * np.cos(a)]))
        y.append(np.full(n, s))
    return torch.tensor(np.vstack(X), dtype=torch.float32), torch.tensor(np.concatenate(y), dtype=torch.long)


X, y = spiral()
X_te, y_te = spiral(tohum=1)
yukleyici = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)
kayip_fonk = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

print("\n🌀 Spiral, PyTorch ile:")
for epoch in range(1, 101):
    model.train()
    for Xb, yb in yukleyici:
        cikti = model(Xb)                     # 1️⃣
        kayip = kayip_fonk(cikti, yb)         # 2️⃣
        opt.zero_grad()                       # 3️⃣
        kayip.backward()                      # 4️⃣
        opt.step()                            # 5️⃣
    if epoch % 25 == 0:
        model.eval()
        with torch.no_grad():
            acc = (model(X_te).argmax(dim=1) == y_te).float().mean().item()
        print(f"   epoch {epoch:>3}: son batch loss {kayip.item():.4f}  test %{acc * 100:.1f}")

with torch.no_grad():
    logit = model(X_te[:1])
print(f"\n🎲 Logit (ham skor): {logit.numpy().round(2)} → softmax: {torch.softmax(logit, dim=1).numpy().round(3)}")
