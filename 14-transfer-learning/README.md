# 👨‍🍳 Dünya 14: Usta Şefin Stajyeri
### Transfer Learning, Veri Artırma ve Bilgisayarlı Görünün Diğer Görevleri

> 🧠 **Akılda Kalsın:** **Sıfırdan başlama, ustanın bildiğini devral.** Milyonlarca fotoğrafla eğitilmiş bir model zaten kenarı, dokuyu, şekli, gözü, tekerleği tanıyor. Sen sadece **son kararı** kendi problemine göre yeniden öğretirsin.

---

## 🎬 Sahne

Pito, ünlü bir restoranda staja başladı. Şef Emre 30 yıldır mutfakta.

> 🤖 **Pito:** Şef, ben de sizin gibi aşçı olmak istiyorum. Önce bıçak tutmayı mı öğreneyim, soğan doğramayı mı, sos yapmayı mı...?
>
> 👨‍🍳 **Şef Emre:** Bunları ben zaten biliyorum, 30 yılda öğrendim. Sana hepsini aktarırım. Senin öğrenmen gereken tek şey, **bizim restoranın 5 özel tabağı.** Temel teknikler aynı, sadece son dokunuşlar farklı.
>
> 🤖 **Pito:** Yani 30 yılı 3 haftada mı öğreneceğim?!
>
> 👨‍🍳 **Şef Emre:** Temelleri devralacaksın, sadece üstüne ekleyeceksin.

[Dünya 13](../13-cnn/)'te CNN'yi **sıfırdan** eğittik. Ama gerçek fotoğraflar (kediler, bitkiler, röntgenler, ürünler) için iyi bir CNN'yi sıfırdan eğitmek **milyonlarca** etiketli fotoğraf ve günlerce GPU ister. Çoğu zaman elinde birkaç yüz fotoğraf vardır.

Çözüm: **Transfer learning.**

---

## 🧠 Önceden Eğitilmiş Modeller Ne Biliyor?

**ImageNet**: 1000 kategoride 1.2 milyon fotoğraf (köpek ırkları, arabalar, meyveler, aletler...). ResNet gibi modeller bu veriyle eğitilmiştir ve [Dünya 13](../13-cnn/)'teki katman hiyerarşisini öğrenmiştir:

```
   Katman 1-2:  kenarlar, renkler          ← HER fotoğraf için geçerli 🌍
   Katman 3-4:  dokular, desenler          ← çoğu fotoğraf için geçerli
   Katman 5+:   göz, tekerlek, yaprak...   ← ImageNet'e daha özel
   Son katman:  "Golden Retriever %87"     ← tamamen ImageNet'e özel 🎯
```

İlk katmanların öğrendikleri **evrenseldir.** Bir kenar, kedi fotoğrafında da röntgende de kenardır. Sadece son katmanı değiştirip kendi sınıflarımıza uyarlarız.

---

## 🔧 Model Ameliyatı: Kafayı Değiştir

```python
import torchvision

model = torchvision.models.resnet18(weights="DEFAULT")    # ImageNet ağırlıklarıyla indir (~45 MB)
print(model.fc)                                            # Linear(512 → 1000): ImageNet'in 1000 sınıfı

model.fc = nn.Linear(512, 5)                               # 🔪 Kafayı değiştir: 5 sınıfımız var
```

```
   [ ResNet gövdesi: 11 milyon parametre ]  →  [ 512 özellik ]  →  [ YENİ KAFA: 512 → 5 ]
         Şef Emre'nin 30 yılı 👨‍🍳                                      Pito'nun 5 tabağı 🍽️
```

---

## 🧊🔥 İki Strateji

### 1) Özellik Çıkarıcı (Feature Extraction): Gövdeyi Dondur

Önceden eğitilmiş ağırlıklara **dokunma**, sadece yeni kafayı eğit:

```python
for p in model.parameters():
    p.requires_grad = False                       # 🧊 Gövde dondu
model.fc = nn.Linear(512, 5)                      # Yeni kafa (varsayılan olarak eğitilebilir)
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
```

- ✅ Çok hızlı (sadece 2.565 parametre eğitiliyor!)
- ✅ Çok az veriyle bile çalışır (sınıf başına 20-50 fotoğraf)
- ❌ Senin verin ImageNet'ten çok farklıysa (röntgen, uydu görüntüsü) sınırlı kalır

### 2) İnce Ayar (Fine-tuning): Gövdeyi de Hafifçe Eğit

Önce kafayı eğit, sonra gövdeyi **çözüp** çok küçük bir learning rate ile birlikte eğit:

```python
for p in model.parameters():
    p.requires_grad = True                        # 🔥 Hepsi çözüldü
optimizer = torch.optim.Adam([
    {"params": model.fc.parameters(), "lr": 1e-3},       # Yeni kafa: normal hız
    {"params": [p for n, p in model.named_parameters() if not n.startswith("fc")], "lr": 1e-5},  # Gövde: 100 kat yavaş!
])
```

> 🪤 **Pito'nun Tuzağı:** Fine-tuning'de gövdeye **büyük** learning rate verirsen, Şef Emre'nin 30 yıllık bilgisi birkaç adımda silinir! Buna **catastrophic forgetting** (felaket unutma) denir. Gövdeye her zaman çok küçük lr ver.

| Senin verin | ImageNet'e benziyor mu? | Strateji |
|---|---|---|
| Az (< 1000) | Evet (hayvan, eşya) | 🧊 Dondur, sadece kafa |
| Az | Hayır (röntgen) | 🧊 Dondur + son birkaç katmanı çöz |
| Çok (> 10.000) | Evet | 🔥 Fine-tune |
| Çok | Hayır | 🔥 Fine-tune (ya da sıfırdan bile olabilir) |

---

## 🖼️ Önceden Eğitilmiş Modelin Diliyle Konuş

Model ImageNet'te belirli bir **boyut** ve **normalizasyon** ile eğitildi. Ona aynı şekilde hazırlanmış resim vermelisin:

```python
from torchvision import transforms

on_isleme = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),                            # ResNet 224×224 bekler
    transforms.ToTensor(),                                 # (H, W, C) [0-255] → (C, H, W) [0-1]
    transforms.Normalize(mean=[0.485, 0.456, 0.406],       # ImageNet'in renk ortalamaları
                         std=[0.229, 0.224, 0.225]),
])
```

> 🪤 **Pito'nun Tuzağı:** Normalizasyonu unutursan model "bu renkleri hiç görmedim" der ve kötü çalışır. Hata da vermez, sessizce kötüleşir. Kolay yol: `weights.transforms()` sana doğru dönüşümü verir.

---

## 🎨 Veri Artırma (Data Augmentation)

Elinde 100 kedi fotoğrafı var. Her epoch'ta **biraz farklı** göster: biraz döndür, aynala, kırp, parlaklığını değiştir. Model 100 değil, **binlerce farklı** fotoğraf görmüş gibi olur.

```python
egitim_donusum = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),   # rastgele kırp ve büyüt
    transforms.RandomHorizontalFlip(),                     # %50 aynala
    transforms.RandomRotation(15),                         # ±15° döndür
    transforms.ColorJitter(brightness=0.3, contrast=0.3),  # ışık değişsin
    transforms.ToTensor(),
    transforms.Normalize(...),
])
test_donusum = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), ...])   # Testte artırma YOK
```

> 🪤 **Pito'nun Tuzağı:** Artırma **anlamı değiştirmemeli.** Rakam tanımada 180° döndürürsen 6, 9 olur! 🙃 Trafik işaretlerinde aynalama "sağa dönülmez"i "sola dönülmez" yapar. Problemini düşünerek seç.

---

## 📁 Kendi Fotoğraflarınla Veri Seti: ImageFolder

Fotoğraflarını sınıf isimli klasörlere koy, gerisini torchvision halleder:

```
veri/
├── egitim/
│   ├── kedi/      (kedi1.jpg, kedi2.jpg, ...)
│   ├── kopek/
│   └── kus/
└── dogrulama/
    ├── kedi/
    ├── kopek/
    └── kus/
```

```python
from torchvision.datasets import ImageFolder
egitim = ImageFolder("veri/egitim", transform=egitim_donusum)
egitim.classes          # ['kedi', 'kopek', 'kus']  (klasör isimlerinden!)
```

---

## 🔭 Sınıflandırmanın Ötesi: Diğer Görüntü Görevleri

| Görev | Soru | Çıktı | Popüler modeller |
|---|---|---|---|
| 🏷️ **Sınıflandırma** | "Bu fotoğrafta ne var?" | Tek etiket: `kedi` | ResNet, EfficientNet, ViT |
| 📦 **Nesne tespiti** (detection) | "Neler var ve **neredeler?**" | Kutular: `kedi [x, y, w, h] %94` | **YOLO**, Faster R-CNN, DETR |
| 🎨 **Segmentasyon** | "**Her piksel** neye ait?" | Piksel maskesi | U-Net, Mask R-CNN, SAM |
| 🧍 **Poz tahmini** | "İnsanın eklemleri nerede?" | Anahtar noktalar | YOLO-Pose, OpenPose |

```
   Sınıflandırma        Tespit                    Segmentasyon
   ┌─────────────┐      ┌─────────────┐           ┌─────────────┐
   │    🐱  🐶   │      │ ┌──┐  ┌──┐  │           │  ░░   ▓▓    │
   │             │      │ │🐱│  │🐶│  │           │ ░░░░ ▓▓▓▓   │
   │             │      │ └──┘  └──┘  │           │  ░░   ▓▓    │
   └─────────────┘      └─────────────┘           └─────────────┘
   "kedi, köpek"        "kedi burada,             "bu pikseller kedi,
                         köpek şurada"              bunlar köpek"
```

**Nesne tespiti** için en pratik başlangıç **Ultralytics YOLO**'dur. Önceden eğitilmiş bir modeli 3 satırda kullanırsın, kendi verinle de kolayca fine-tune edersin:

```python
# pip install ultralytics
from ultralytics import YOLO
model = YOLO("yolo11n.pt")                         # Önceden eğitilmiş (COCO: 80 sınıf)
sonuc = model("sokak.jpg")                         # Kutular, sınıflar, güven skorları
model.train(data="benim_verim.yaml", epochs=50)    # Kendi sınıflarınla fine-tune
```

Tespit modellerinin başarısı **mAP** (mean Average Precision) ile ölçülür. Kutunun doğru yerde olup olmadığı **IoU** (Intersection over Union: tahmin kutusu ile gerçek kutunun kesişim / birleşim oranı) ile değerlendirilir.

> 🤖 **Pito diyor ki:** Drone görüntülerinde insan tespiti, fabrikada hatalı ürün bulma, tarlada hastalıklı yaprak tespiti... Gerçek hayattaki görüntü projelerinin çoğu **tespit ya da segmentasyon** problemidir ve neredeyse hepsi **transfer learning ile** başlar. Etiketlemek için [Label Studio](https://labelstud.io), [Roboflow](https://roboflow.com) ya da [CVAT](https://www.cvat.ai) gibi araçlar kullanılır.

---

## 🎒 Çantana Koy

```python
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder

w = torchvision.models.ResNet18_Weights.DEFAULT
model = torchvision.models.resnet18(weights=w);  on_isleme = w.transforms()
model.fc = nn.Linear(model.fc.in_features, sinif_sayisi)       # kafa değiştir

🧊 for p in model.parameters(): p.requires_grad = False   → sadece kafayı eğit
🔥 hepsini çöz, gövdeye ÇOK küçük lr (1e-5), kafaya normal (1e-3)

Artırma (sadece eğitimde): RandomResizedCrop, RandomHorizontalFlip, RandomRotation, ColorJitter
Normalize(mean=[.485,.456,.406], std=[.229,.224,.225])          # ImageNet dili
ImageFolder("veri/egitim", transform=...)                        # klasör = sınıf
Tespit → YOLO (ultralytics) | Segmentasyon → U-Net, SAM
```

## 🏋️ Sıra Sende

1. ⭐ `torchvision.models.resnet18()` modelinin katmanlarını yazdır. Toplam kaç parametre var? Son katman (`fc`) kaç parametre?
2. ⭐ `ornekler.py`'deki veri artırma grafiğine bak. Hangi artırmalar hangi problemde **yanlış** olurdu?
3. ⭐⭐ Telefonunla 2-3 sınıftan (mesela kalem, kupa, anahtar) sınıf başına 30'ar fotoğraf çek, `ImageFolder` yapısına koy ve projeyle eğit.
4. ⭐⭐ Projede dondurma (`--strateji dondur`) ve fine-tune (`--strateji ince_ayar`) stratejilerini karşılaştır.
5. ⭐⭐⭐ `pip install ultralytics` yap, önceden eğitilmiş YOLO'yu bir sokak fotoğrafında çalıştır. Kaç nesne buldu? Sonra Roboflow'dan küçük bir tespit veri seti indirip fine-tune et.

## 🛠️ Dünyanın Projesi: Kendi Fotoğraflarınla Sınıflandırıcı 📸

[`proje_kendi_siniflandiricin.py`](proje_kendi_siniflandiricin.py): ImageNet'te eğitilmiş **ResNet18**'i kendi fotoğraflarına uyarlayan, gerçek projelerde kullanabileceğin bir araç:
- `ImageFolder` ile veri yükleme, eğitim/doğrulama artırmaları
- **Dondurma** ya da **ince ayar** stratejisi seçimi
- Eğitim, en iyi modeli kaydetme, sınıf bazında doğruluk
- Tek bir fotoğraf için tahmin

```bash
# 1) Kendi fotoğraflarınla (veri/egitim/<sinif>/*.jpg ve veri/dogrulama/<sinif>/*.jpg)
python proje_kendi_siniflandiricin.py --veri veri --epoch 8

# 2) Fotoğrafın yoksa: kumaş deseni (çizgili / puantiyeli / kareli / düz) demo veri seti üretir
python proje_kendi_siniflandiricin.py --demo

# 3) Tahmin
python proje_kendi_siniflandiricin.py --tahmin fotograf.jpg
```

> ⚠️ İlk çalıştırmada ImageNet ağırlıkları (~45 MB) internetten iner. İnternet yoksa `--agirliksiz` ile önceden eğitilmemiş modelle de çalışır, ama transfer learning'in sihrini görmek için ağırlıklar şart!

---

**➡️ Sonraki Dünya:** [👂 Kulaktan Kulağa](../15-nlp-ve-rnn/). Görüntülerden kelimelere geçiyoruz.
