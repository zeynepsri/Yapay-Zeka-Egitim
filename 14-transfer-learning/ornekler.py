"""👨‍🍳 Dünya 14: Usta Şefin Stajyeri (Transfer learning ve veri artırma)

İnternet gerektirmez: ağırlıksız ResNet18'in YAPISINI inceliyoruz.
Veri artırma örnekleri → ciktilar/veri_artirma.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)
print("👨‍🍳 ŞEF EMRE'NİN MUTFAĞI\n")

# ===================== ResNet18'in yapısı =====================
model = torchvision.models.resnet18(weights=None)        # yapı aynı, sadece ağırlıklar rastgele
toplam = sum(p.numel() for p in model.parameters())
print(f"🏗️ ResNet18: {toplam:,} parametre")
print(f"   Son katman (kafa): {model.fc}  → {sum(p.numel() for p in model.fc.parameters()):,} parametre")
print("   Ana bloklar:", [ad for ad, _ in model.named_children()])

# ===================== Ameliyat: kafayı değiştir =====================
model.fc = nn.Linear(model.fc.in_features, 5)
print(f"\n🔪 Yeni kafa: {model.fc}")

# ===================== 🧊 Dondurma =====================
for ad, p in model.named_parameters():
    p.requires_grad = ad.startswith("fc.")
egitilebilir = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"🧊 Gövde donduruldu: {egitilebilir:,} / {toplam:,} parametre eğitilecek (%{egitilebilir / toplam * 100:.3f})")

# ===================== 🔥 İnce ayar: farklı lr grupları =====================
for p in model.parameters():
    p.requires_grad = True
optimizer = torch.optim.Adam([
    {"params": model.fc.parameters(), "lr": 1e-3},
    {"params": [p for ad, p in model.named_parameters() if not ad.startswith("fc.")], "lr": 1e-5},
])
print(f"🔥 İnce ayar: kafa lr={optimizer.param_groups[0]['lr']}, gövde lr={optimizer.param_groups[1]['lr']}")

# ===================== Önceden eğitilmiş özellik çıkarıcı =====================
govde = nn.Sequential(*list(model.children())[:-1])        # fc hariç her şey
x = torch.randn(2, 3, 224, 224)
print(f"\n📦 Gövdenin çıktısı (özellik vektörü): {tuple(govde(x).shape)} → düzleştirince 512 sayı")

# ===================== Veri artırma =====================
# Örnek bir "fotoğraf" üretelim: gökyüzü, güneş, çimen ve bir ev
H, W = 240, 320
img = np.zeros((H, W, 3), dtype=np.uint8)
img[:150] = [120, 180, 240]
img[150:] = [60, 160, 70]
yy, xx = np.mgrid[0:H, 0:W]
img[(yy - 50) ** 2 + (xx - 260) ** 2 < 25 ** 2] = [255, 220, 60]
img[100:170, 80:170] = [200, 70, 60]
for i in range(40):
    img[60 + i, 125 - i:125 + i] = [120, 50, 40]
img[130:170, 110:135] = [90, 60, 40]
foto = Image.fromarray(img)

artirmalar = {
    "Orijinal": transforms.Lambda(lambda x: x),
    "RandomResizedCrop": transforms.RandomResizedCrop((240, 320), scale=(0.5, 1.0)),
    "HorizontalFlip": transforms.RandomHorizontalFlip(p=1.0),
    "Rotation ±25°": transforms.RandomRotation(25),
    "ColorJitter": transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.6, hue=0.1),
    "Perspective": transforms.RandomPerspective(distortion_scale=0.4, p=1.0),
    "GaussianBlur": transforms.GaussianBlur(9, sigma=(2, 3)),
    "Grayscale": transforms.Grayscale(num_output_channels=3),
}
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for ax, (ad, donusum) in zip(axes.ravel(), artirmalar.items()):
    ax.imshow(donusum(foto))
    ax.set_title(ad)
    ax.axis("off")
fig.suptitle("Veri artırma: Aynı fotoğraf, her epoch biraz farklı", fontsize=14)
fig.tight_layout()
fig.savefig(CIKTI / "veri_artirma.png", dpi=90)

# ImageNet normalizasyonu
tensor = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])(foto)
print(f"\n🖼️ Hazırlanmış tensör: {tuple(tensor.shape)}, kanal ortalamaları {tensor.mean(dim=(1, 2)).numpy().round(2)}")
print(f"✅ Veri artırma örnekleri: {CIKTI / 'veri_artirma.png'}")
