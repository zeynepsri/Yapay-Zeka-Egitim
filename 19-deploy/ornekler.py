"""🏪 Dünya 19: Dükkân Açılışı (kaydetme, yükleme, doğrulama, hız)"""
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, Field, ValidationError
from sklearn.linear_model import LogisticRegression

KLASOR = Path(__file__).parent / "ciktilar"
KLASOR.mkdir(exist_ok=True)
print("🏪 DÜKKÂN AÇILIŞI\n")

# ===================== 1) scikit-learn modelini kaydet / yükle =====================
X = np.random.default_rng(0).normal(size=(500, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
model = LogisticRegression().fit(X, y)
joblib.dump(model, KLASOR / "model.joblib")
yuklenen = joblib.load(KLASOR / "model.joblib")
print(f"📦 joblib: kaydet → yükle → aynı tahmin mi? {(model.predict(X) == yuklenen.predict(X)).all()}")
print(f"   Dosya boyutu: {(KLASOR / 'model.joblib').stat().st_size} bayt")

# ===================== 2) PyTorch: state_dict tercih et =====================
ag = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
torch.save(ag.state_dict(), KLASOR / "ag.pt")                     # ✅ sadece ağırlıklar
yeni = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))  # mimariyi kodla yeniden kur
yeni.load_state_dict(torch.load(KLASOR / "ag.pt", weights_only=True))
yeni.eval()                                                         # 🪤 unutma: dropout/batchnorm!
x = torch.randn(3, 4)
print(f"🔥 PyTorch state_dict: aynı çıktı mı? {torch.allclose(ag(x), yeni(x))}")

# ===================== 3) pickle tehlikesi =====================
class Sinsi:
    def __reduce__(self):
        return (print, ("   😈 Bu satır, dosya YÜKLENİRKEN çalıştı! (print yerine her şey olabilirdi)",))


sinsi_bayt = pickle.dumps(Sinsi())
print("🪤 Güvenmediğin bir pickle/joblib dosyasını yüklersek:")
pickle.loads(sinsi_bayt)
print("   → İnternetten indirdiğin model dosyalarına dikkat: safetensors / weights_only=True tercih et.\n")

# ===================== 4) Girdi doğrulama (pydantic) =====================
class Ev(BaseModel):
    m2: float = Field(gt=15, le=1000)
    oda: int = Field(ge=1, le=10)


for girdi in [{"m2": 95, "oda": 3}, {"m2": "95", "oda": 3}, {"m2": -5, "oda": 3}, {"oda": 3}, {"m2": 95, "oda": "üç"}]:
    try:
        ev = Ev(**girdi)
        print(f"✅ {str(girdi):<26} → kabul: {ev}")
    except ValidationError as e:
        print(f"❌ {str(girdi):<26} → ret: {e.errors()[0]['msg']}")

# ===================== 5) Hız: tek tek mi, toplu mu? =====================
veri = np.random.default_rng(1).normal(size=(2000, 4))
t0 = time.perf_counter()
for satir in veri:
    model.predict(satir.reshape(1, -1))
tek = time.perf_counter() - t0
t0 = time.perf_counter()
model.predict(veri)
toplu = time.perf_counter() - t0
print(f"\n⏱️ 2000 tahmin: tek tek {tek * 1000:.0f} ms | toplu {toplu * 1000:.1f} ms → toplu {tek / toplu:.0f} kat hızlı")
print("   → API'ye toplu tahmin ucu koymak bu yüzden önemli.")
