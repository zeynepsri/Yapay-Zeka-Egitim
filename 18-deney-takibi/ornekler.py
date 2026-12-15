"""🔬 Dünya 18: Laboratuvar Defteri (tekrarlanabilirlik)"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

print("🔬 LABORATUVAR DEFTERİ\n")
X, y = load_digits(return_X_y=True)
X = X / 16.0


def egit(tohum=None, epok=15):
    """Küçük bir ağ eğitip test doğruluğunu döndürür. tohum=None ise HER ŞEY rastgele."""
    if tohum is not None:
        tohum_sabitle(tohum)
    Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.3, random_state=tohum)
    Xe, Xt = torch.tensor(Xe, dtype=torch.float32), torch.tensor(Xt, dtype=torch.float32)
    ye, yt = torch.tensor(ye), torch.tensor(yt)
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(epok):
        for i in torch.randperm(len(Xe)).split(32):
            kayip = nn.functional.cross_entropy(model(Xe[i]), ye[i])
            opt.zero_grad()
            kayip.backward()
            opt.step()
    model.eval()
    return (model(Xt).argmax(1) == yt).float().mean().item()


def tohum_sabitle(tohum):
    """Rastgeleliğin BÜTÜN kaynaklarını aynı anda sabitle."""
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    # GPU kullanıyorsan şunlar da:
    # torch.cuda.manual_seed_all(tohum)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


# ===================== 1) Tohumsuz: her seferinde farklı =====================
sonuclar = [egit(tohum=None) for _ in range(5)]
print("🎲 Tohum YOK, aynı kod 5 kez:  ", " ".join(f"%{s * 100:.1f}" for s in sonuclar))

# ===================== 2) Tohumlu: her seferinde aynı =====================
sonuclar = [egit(tohum=42) for _ in range(3)]
print("🔒 Tohum 42, aynı kod 3 kez:   ", " ".join(f"%{s * 100:.1f}" for s in sonuclar))

# ===================== 3) Ama dikkat: tek tohum = tek zar atışı =====================
tohumlar = [egit(tohum=t) for t in range(8)]
print(f"🎯 8 farklı tohum:             ortalama %{np.mean(tohumlar) * 100:.1f} ± {np.std(tohumlar) * 100:.1f}"
      f"  (en kötü %{min(tohumlar) * 100:.1f}, en iyi %{max(tohumlar) * 100:.1f})")
print("   → 'Yeni fikrim %1 iyileştirdi!' demeden önce: fark, tohumdan gelen oynamadan büyük mü?\n")

# ===================== 4) Ayarları koda gömme, dosyaya yaz =====================
ayarlar = {"model": {"gizli": 32, "dropout": 0.2}, "egitim": {"lr": 0.1, "epok": 15, "batch": 32}, "tohum": 42}
yol = Path(__file__).parent / "ciktilar"
yol.mkdir(exist_ok=True)
(yol / "ayarlar.json").write_text(json.dumps(ayarlar, indent=2), encoding="utf-8")
okunan = json.loads((yol / "ayarlar.json").read_text(encoding="utf-8"))
print(f"📄 Ayar dosyası yazıldı ve okundu: lr={okunan['egitim']['lr']}, tohum={okunan['tohum']}")

# ===================== 5) Ortam: hangi sürümlerle? =====================
from importlib.metadata import version  # noqa: E402

print(f"🧪 Ortam: numpy {version('numpy')}, torch {version('torch')}, scikit-learn {version('scikit-learn')}")
print("   → Bunları requirements.txt'ye SÜRÜMLERİYLE yaz:  pip freeze > requirements.txt")
