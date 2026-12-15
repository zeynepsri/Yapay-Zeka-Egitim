"""🍞 Dünya 12: Fırıncı Pito (Eğitim sanatı, küçük deneyler)"""
import torch
import torch.nn as nn

torch.manual_seed(0)
print("🍞 RIFAT USTA'NIN FIRINI\n")

# ===================== Dropout: train vs eval =====================
drop = nn.Dropout(p=0.5)
x = torch.ones(1, 10)
drop.train()
print("🕳️ Dropout train() modunda:", drop(x).tolist()[0])
print("   (kapanmayanlar 2 ile çarpıldı ki ortalama değişmesin)")
drop.eval()
print("   Dropout eval() modunda :", drop(x).tolist()[0])

# ===================== BatchNorm =====================
bn = nn.BatchNorm1d(3)
veri = torch.randn(64, 3) * torch.tensor([1.0, 50.0, 0.01]) + torch.tensor([5.0, -100.0, 3.0])
cikti = bn(veri)
print(f"\n📏 BatchNorm öncesi sütun ortalamaları: {veri.mean(0).numpy().round(2)}  sapmalar: {veri.std(0).numpy().round(3)}")
print(f"   BatchNorm sonrası                 : {cikti.mean(0).detach().numpy().round(2)}  sapmalar: {cikti.std(0).detach().numpy().round(3)}")

# ===================== Learning rate: basit bir fonksiyonda =====================
print("\n🌡️ f(w) = (w - 3)² üzerinde 30 adım, farklı lr'ler:")
for lr in [0.001, 0.05, 0.5, 1.05]:
    w = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.SGD([w], lr=lr)
    for _ in range(30):
        kayip = (w - 3) ** 2
        opt.zero_grad()
        kayip.backward()
        opt.step()
    print(f"   lr={lr:<6} → w={w.item():>12.4f}  loss={kayip.item():.4g}")

# ===================== Optimizer'lar: vadiden çıkma =====================
def dar_vadi(p):                            # Bir yönde çok dik, diğer yönde çok yayvan bir vadi
    return 0.05 * p[0] ** 2 + 5 * p[1] ** 2


print("\n🏃 Dar ve uzun bir vadide 100 adım (hedef [0, 0]):")
for ad, kur in [
    ("SGD           ", lambda ps: torch.optim.SGD(ps, lr=0.09)),
    ("SGD + Momentum", lambda ps: torch.optim.SGD(ps, lr=0.09, momentum=0.9)),
    ("Adam          ", lambda ps: torch.optim.Adam(ps, lr=0.3)),
]:
    p = torch.tensor([10.0, 1.0], requires_grad=True)
    opt = kur([p])
    for _ in range(100):
        k = dar_vadi(p)
        opt.zero_grad()
        k.backward()
        opt.step()
    print(f"   {ad}: konum {p.detach().numpy().round(3)}  loss {dar_vadi(p).item():.5f}")

# ===================== Scheduler =====================
model = nn.Linear(2, 1)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
lrler = []
for _ in range(20):
    opt.step()
    sched.step()
    lrler.append(opt.param_groups[0]["lr"])
print("\n📉 Cosine scheduler ile lr:", " ".join(f"{l:.4f}" for l in lrler[::4]))

# ===================== Tek batch'i ezberlet testi =====================
X = torch.randn(32, 20)
y = torch.randint(0, 5, (32,))
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 5))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for adim in range(200):
    kayip = nn.functional.cross_entropy(model(X), y)
    opt.zero_grad()
    kayip.backward()
    opt.step()
print(f"\n🧪 Tek batch ezberleme testi (RASTGELE etiketler!): son loss {kayip.item():.4f} → "
      + ("✅ Kod sağlıklı, model öğrenebiliyor" if kayip.item() < 0.05 else "❌ Bir hata var!"))
