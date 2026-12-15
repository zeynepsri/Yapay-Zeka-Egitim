"""🔦 Dünya 13: Karanlık Oda (Evrişim ve pooling elle ve PyTorch ile)"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

print("🔦 HALİL AMCA'NIN KARANLIK MÜZESİ\n")

# ===================== Evrişim elle =====================
resim = np.array([
    [0, 0, 9, 9, 9],
    [0, 0, 9, 9, 9],
    [0, 0, 9, 9, 9],
    [0, 0, 9, 9, 9],
    [0, 0, 9, 9, 9],
], dtype=np.float32)
dikey_kenar = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)

sonuc = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        bolge = resim[i:i + 3, j:j + 3]               # fenerin aydınlattığı 3x3'lük bölge
        sonuc[i, j] = (bolge * dikey_kenar).sum()      # çarp ve topla
print("🔦 Elle evrişim (dikey kenar filtresi):\n", sonuc)

# Aynısı PyTorch ile
t_resim = torch.tensor(resim)[None, None]              # (batch=1, kanal=1, 5, 5)
t_filtre = torch.tensor(dikey_kenar)[None, None]       # (çıkış=1, giriş=1, 3, 3)
print("🔥 F.conv2d ile aynı sonuç:\n", F.conv2d(t_resim, t_filtre)[0, 0].numpy())

yatay_kenar = dikey_kenar.T
print("↔️ Yatay kenar filtresi aynı resimde:\n", F.conv2d(t_resim, torch.tensor(yatay_kenar)[None, None])[0, 0].numpy(),
      "\n   (yatay kenar yok → hep 0)")

# ===================== Max pooling =====================
x = torch.tensor([[1, 3, 2, 1], [5, 2, 4, 0], [7, 1, 9, 2], [0, 6, 3, 8]], dtype=torch.float32)[None, None]
print("\n🗜️ MaxPool 2x2:\n", nn.MaxPool2d(2)(x)[0, 0].numpy())

# ===================== Boyut takibi =====================
model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(),
)
x = torch.zeros(1, 1, 32, 32)
print("\n📐 Katman katman tensör şekli:")
for katman in model:
    x = katman(x)
    if not isinstance(katman, nn.ReLU):
        print(f"   {katman.__class__.__name__:<10} → {tuple(x.shape)}")

# ===================== Parametre karşılaştırması =====================
conv = nn.Conv2d(3, 64, 3)
linear = nn.Linear(224 * 224 * 3, 64)
print(f"\n🐘 224x224 renkli resim için ilk katman parametre sayısı:")
print(f"   Conv2d(3→64, 3x3): {sum(p.numel() for p in conv.parameters()):>12,}")
print(f"   Linear(150528→64): {sum(p.numel() for p in linear.parameters()):>12,}")

# ===================== Kaymaya dayanıklılık =====================
sol = torch.zeros(1, 1, 8, 8); sol[0, 0, 2:5, 1] = 1        # solda dikey çizgi
sag = torch.zeros(1, 1, 8, 8); sag[0, 0, 2:5, 6] = 1        # sağda aynı çizgi
f = torch.tensor([[-1.0, 2, -1]] * 3)[None, None]           # dikey çizgi dedektörü
print(f"\n↔️ Aynı fener: soldaki çizgiye tepki {F.conv2d(sol, f).max():.0f}, sağdakine {F.conv2d(sag, f).max():.0f} (aynı!)")
