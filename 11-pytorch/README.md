# 🧱 Dünya 11: Lego Atölyesi
### PyTorch: Tensörler, Autograd ve Eğitim Döngüsü

> 🧠 **Akılda Kalsın:** PyTorch'ta model = **lego parçaları** (`nn.Linear`, `nn.ReLU`...) birleştirerek yapılır. Eğitim ise her seferinde aynı **5 adımlık dans**tır: *tahmin et → hatayı ölç → gradientleri sıfırla → geri yay → adım at.*

---

## 🎬 Sahne

Pito, önceki dünyada backpropagation'ı elle yazdığı için gururlu ama yorgun. Kardeşi Can'ın odasına giriyor; Can yerde bir lego kalesi yapıyor.

> 🤖 **Pito:** Her katmanın türevini elle hesapladım, zincir kuralı, suç payı... Bir katman eklemek istesem her şeyi baştan yazmam lazım. 😩
>
> 👦 **Can:** Abi ben kale yaparken tuğlaları kendim mi döküyorum? Hazır parçalar var, **takıyorum.** Bir kule daha istersem bir parça daha takarım.
>
> 🤖 **Pito:** Peki... parçalar birbirine nasıl uyacak?
>
> 👦 **Can:** Hepsinin altında aynı boyutta çıkıntılar var. Uyumlu olsun diye tasarlanmış.

**PyTorch** derin öğrenmenin lego setidir. Hazır katmanlar (parçalar) verir ve en önemlisi, **gradientleri otomatik hesaplar.** Önceki dünyada yazdığın bütün `geri()` fonksiyonu tek satır olur: `loss.backward()`.

---

## 🔥 Tensör: Süper Güçlü NumPy Dizisi

```python
import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
x.shape          # torch.Size([2, 2])
x @ x            # matris çarpımı
x.mean(dim=0)    # NumPy'deki axis yerine dim
x.numpy()        # → NumPy
torch.from_numpy(np_dizisi)   # NumPy →
```

NumPy'den iki farkı var:

1. 🚀 **GPU'da çalışabilir:** `x.to("cuda")` (NVIDIA) ya da `x.to("mps")` (Apple). Büyük modellerde 10-100 kat hızlanma.
2. 🧮 **Kendi türevini hesaplayabilir** (autograd)

```python
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
```

> 🪤 **Pito'nun Tuzağı:** Model GPU'da, veri CPU'daysa hata alırsın: `Expected all tensors to be on the same device`. Model de, her batch de **aynı cihaza** gitmeli: `model.to(cihaz)`, `X.to(cihaz)`.

---

## 🪄 Autograd: Türevleri Otomatik Hesapla

```python
w = torch.tensor(2.0, requires_grad=True)     # "Bunun türevini takip et"
x = torch.tensor(3.0)

y = w * x ** 2 + 5                              # y = 2·9 + 5 = 23
y.backward()                                    # Geri yayılımı yap

print(w.grad)                                   # dy/dw = x² = 9 ✅
```

PyTorch, sen hesap yaparken arka planda bir **hesap grafı** çizer. `backward()` dediğinde bu grafı sondan başa gezip zincir kuralını uygular. [Dünya 10](../10-sinir-agi-sifirdan/)'da elle yaptığın şeyi, her türlü işlem için otomatik yapar.

> 🪤 **Pito'nun Tuzağı:** Gradientler **birikir!** İkinci kez `backward()` dersen yeni gradient eskinin **üstüne eklenir.** Bu yüzden her adımdan önce sıfırlamak gerekir: `optimizer.zero_grad()`. Unutursan model saçmalar ve neden olduğunu bulmak saatler sürer. 😵

---

## 🧱 Lego Parçaları: `nn.Module`

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(64, 128),      # 64 girdi → 128 çıktı (W ve b'yi kendisi oluşturur ve başlatır)
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10),       # 10 sınıf
)
```

Daha esnek bir yapı istersen kendi sınıfını yazarsın (profesyonel kodda en yaygın yol):

```python
class RakamTanici(nn.Module):
    def __init__(self):
        super().__init__()
        self.katman1 = nn.Linear(64, 128)
        self.katman2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):                     # İleri yayılımı SEN tanımlarsın
        x = self.relu(self.katman1(x))
        return self.katman2(x)                # Softmax YOK! (aşağıda neden)

model = RakamTanici()
cikti = model(x)                              # forward'ı otomatik çağırır
sum(p.numel() for p in model.parameters())   # Kaç ayar düğmesi var?
```

> 🤖 **Pito diyor ki:** Son katmanda softmax uygulamıyoruz çünkü `nn.CrossEntropyLoss` softmax'ı **kendi içinde** yapar (hem de sayısal olarak daha kararlı bir şekilde). Modelin çıkardığı bu ham skorlara **logit** denir. Olasılık istediğinde: `torch.softmax(logitler, dim=1)`.

---

## 📦 Veri: Dataset ve DataLoader

Binlerce örneği modele **küçük paketler** (mini-batch) halinde vermek gerekir:

```python
from torch.utils.data import TensorDataset, DataLoader

veri = TensorDataset(X_tensor, y_tensor)
yukleyici = DataLoader(veri, batch_size=64, shuffle=True)   # Her epoch karıştır

for X_batch, y_batch in yukleyici:
    ...     # Her seferinde 64 örnek
```

Neden mini-batch? Tüm veriyi bir kerede vermek belleğe sığmayabilir, tek tek vermek yavaş ve gürültülü. 32-256 arası paketler iyi bir dengedir.

---

## 💃 5 Adımlık Dans: Eğitim Döngüsü

Bu döngüyü **ezberle.** Bundan sonra yazacağın her derin öğrenme kodunda, GPT eğitiminde bile, bu 5 adım var:

```python
model = RakamTanici()
kayip_fonk = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(20):
    model.train()                              # Eğitim modu
    for X_batch, y_batch in egitim_yukleyici:
        tahmin = model(X_batch)                # 1️⃣ İleri: tahmin et
        kayip = kayip_fonk(tahmin, y_batch)    # 2️⃣ Hatayı ölç
        optimizer.zero_grad()                  # 3️⃣ Eski gradientleri sıfırla
        kayip.backward()                       # 4️⃣ Geri yay (autograd!)
        optimizer.step()                       # 5️⃣ Ağırlıkları güncelle

    model.eval()                               # Değerlendirme modu
    with torch.no_grad():                      # Türev takibini kapat (hızlı + az bellek)
        dogruluk = (model(X_test).argmax(dim=1) == y_test).float().mean()
```

```
     ┌──────────────────────────────────────────────────┐
     │  1️⃣ tahmin = model(X)                              │
     │  2️⃣ kayip = kayip_fonk(tahmin, y)                  │
     │  3️⃣ optimizer.zero_grad()    ← unutma!             │
     │  4️⃣ kayip.backward()                              │
     │  5️⃣ optimizer.step()                              │
     └────────────────── tekrarla ───────────────────────┘
```

> 🪤 **Pito'nun Tuzağı:** `model.eval()` ve `model.train()` arasında geçiş yapmayı unutma. Dropout ve BatchNorm gibi katmanlar ([Dünya 12](../12-egitim-sanati/)) bu iki modda **farklı** davranır. Değerlendirme yaparken `eval()` + `torch.no_grad()` ikilisini kullan.

---

## 💾 Modeli Kaydetmek

```python
torch.save(model.state_dict(), "rakam_tanici.pt")     # Sadece ağırlıklar (önerilen)

model = RakamTanici()                                  # Önce aynı yapıyı kur
model.load_state_dict(torch.load("rakam_tanici.pt"))   # Sonra ağırlıkları yükle
model.eval()
```

---

## 🧭 NumPy → PyTorch Sözlüğü

| NumPy | PyTorch |
|---|---|
| `np.array(...)` | `torch.tensor(...)` |
| `axis=0` | `dim=0` |
| `x.reshape(...)` | `x.reshape(...)` / `x.view(...)` |
| `np.random.default_rng(0)` | `torch.manual_seed(0)` |
| `x.astype(np.float32)` | `x.float()` |
| Türev: elle 😩 | `loss.backward()` 🎉 |

> 🪤 **Pito'nun Tuzağı:** NumPy varsayılan olarak `float64`, PyTorch modelleri `float32` kullanır. NumPy dizisini çevirirken `torch.tensor(x, dtype=torch.float32)` yaz. Etiketler (sınıf numaraları) ise `torch.long` olmalı.

---

## 🎒 Çantana Koy

```python
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

t = torch.tensor(x, dtype=torch.float32);  y = torch.tensor(y, dtype=torch.long)
cihaz = "cuda" if torch.cuda.is_available() else "cpu";  model.to(cihaz)

class Model(nn.Module):
    def __init__(self): super().__init__(); self.l = nn.Linear(a, b)
    def forward(self, x): return self.l(x)          # logit (softmax yok)

dl = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)
loss_fn = nn.CrossEntropyLoss();  opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for X_b, y_b in dl:                   # 💃 5 adım
    out = model(X_b); loss = loss_fn(out, y_b)
    opt.zero_grad(); loss.backward(); opt.step()

model.eval(); with torch.no_grad(): ...           # değerlendirme
torch.save(model.state_dict(), "m.pt");  model.load_state_dict(torch.load("m.pt"))
```

## 🏋️ Sıra Sende

1. ⭐ `w = torch.tensor(1.0, requires_grad=True)` ile `y = 3w³ + 2w` hesapla, `w.grad`'ı kontrol et (beklenen `9w² + 2 = 11`).
2. ⭐ [Dünya 04](../04-matematik/)'teki gradient descent'i PyTorch autograd ile yaz (türevi elle hesaplamadan).
3. ⭐⭐ [Dünya 10](../10-sinir-agi-sifirdan/)'daki spirali PyTorch ile çöz. Kaç satır tuttu? 😄
4. ⭐⭐ Projede `optimizer.zero_grad()` satırını sil. Ne oluyor?
5. ⭐⭐⭐ Projedeki modeli `nn.Sequential` yerine kendi `nn.Module` sınıfınla yaz ve araya bir gizli katman daha ekle.

## 🛠️ Dünyanın Projesi: El Yazısı Rakam Tanıyıcı ✍️

[`proje_rakam_tanici.py`](proje_rakam_tanici.py): scikit-learn ile birlikte gelen **1797 el yazısı rakamı** (8×8 piksel, internet gerektirmez) PyTorch ile tanıyoruz:
1. Veriyi tensöre çevir, DataLoader kur
2. `nn.Module` ile bir sinir ağı tasarla
3. 5 adımlık dansla eğit, her epoch'ta eğitim/test kaybını izle
4. Hangi rakamları karıştırıyor? (Confusion matrix)
5. En emin olduğu ve en çok yanıldığı örnekleri göster
6. Modeli kaydet, tekrar yükle

```bash
python proje_rakam_tanici.py     # → ciktilar/rakam_tanici.png, modeller/rakam_tanici.pt
```

> 🤖 **Pito diyor ki:** Büyük ve meşhur kardeşi **MNIST** (70.000 rakam, 28×28) ile denemek istersen: `torchvision.datasets.MNIST(root="veri", download=True)`. Kod neredeyse aynı kalır!

---

**➡️ Sonraki Dünya:** [🍞 Fırıncı Pito](../12-egitim-sanati/). Modeli eğitmek bir bilim, iyi eğitmek bir sanat.
