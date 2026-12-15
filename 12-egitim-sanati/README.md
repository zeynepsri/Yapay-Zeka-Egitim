# 🍞 Dünya 12: Fırıncı Pito
### Eğitim Sanatı: Learning Rate, Optimizer, Batch, Dropout, Erken Durdurma

> 🧠 **Akılda Kalsın:** Model eğitmek ekmek pişirmek gibidir. **Fırın çok sıcaksa** (yüksek learning rate) dışı yanar, içi çiğ kalır. **Çok soğuksa** sabaha kadar pişmez. **Fırında unutursan** (çok epoch) kurur, taş gibi olur (ezber). İyi fırıncı ısıyı ayarlar, ekmeği **göz kulak olarak** izler ve tam kıvamında çıkarır.

---

## 🎬 Sahne

Pito, Karaköy'deki 70 yıllık fırının ustası Rıfat Usta'nın yanında çırak.

> 🤖 **Pito:** Usta, ekmek yapmak kolay: un, su, maya, fırın. Tarifim hazır!
>
> *(Bir saat sonra fırından kömür gibi bir şey çıkıyor.)* 🔥
>
> 👨‍🍳 **Rıfat Usta:** Fırını kaç dereceye açtın?
>
> 🤖 **Pito:** En yüksek! Çabuk pişsin diye. 😅
>
> 👨‍🍳 **Rıfat Usta:** Tarif aynı olsa da **pişirme** ayrı bir sanattır evlat. Isı, süre, hamurun dinlenmesi, ara ara fırının kapağını açıp bakmak...

[Dünya 11](../11-pytorch/)'de model kurmayı (tarifi) öğrendik. Bu dünyada **iyi pişirmeyi** öğreniyoruz. Bunlara **hiperparametre** denir ve doğru ayarlamak, model mimarisi kadar önemlidir.

---

## 🌡️ Learning Rate: Fırının Isısı

En önemli hiperparametre. [Dünya 04](../04-matematik/)'teki dağdan inişte **adım büyüklüğüydü.**

```
  loss
   │╲                                     🔥 lr çok yüksek (0.5):
   │ ╲  ╱╲  ╱╲╱╲╱╲                           zıplıyor, hatta patlıyor (NaN!)
   │  ╲╱  ╲╱
   │   ╲
   │    ╲___                              ✅ lr iyi (0.001):
   │        ╲_______________                 düzgün iniyor
   │ ─────────────────────────────        🧊 lr çok düşük (0.00001):
   │                                         neredeyse kıpırdamıyor
   └──────────────────────────── epoch
```

> 🤖 **Pito diyor ki:** Adam optimizer için `1e-3` (0.001) çoğu zaman iyi bir başlangıçtır. Loss `NaN` olduysa ya da zıplıyorsa **lr'yi 10'a böl.** Loss çok yavaş iniyorsa **3 ile çarp.** Böyle böyle iyi bir değer bulursun.

### 📉 Learning Rate Zamanlayıcı (Scheduler)

Fırıncılar önce yüksek ısıda başlar (kabuk oluşsun), sonra ısıyı düşürür (içi pişsin). Model de başta büyük adımlarla hızlıca yaklaşır, sonra küçük adımlarla ince ayar yapar:

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch_sayisi)
# Her epoch sonunda:
scheduler.step()
```

---

## 🏃 Optimizer: Dağdan Nasıl İnileceği

| Optimizer | Benzetme | Ne zaman? |
|---|---|---|
| **SGD** | Her adımda sadece ayağının altındaki eğime bakar | Basit, iyi ayarlanırsa çok iyi genelleyebilir |
| **SGD + Momentum** | Bayırdan aşağı yuvarlanan **top**: hız kazanır, küçük tümsekleri aşar | Görüntü modellerinde klasik |
| **Adam** ⭐ | Momentum + her parametre için **ayrı ayrı** ayarlanan adım büyüklüğü | Varsayılan tercih, neredeyse her yerde iyi çalışır |
| **AdamW** | Adam + düzgün çalışan weight decay | Transformer'larda standart |

```python
torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
torch.optim.Adam(model.parameters(), lr=1e-3)
torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
```

---

## 🥖 Batch Boyutu: Fırına Kaç Ekmek Birden?

| Batch | Artısı | Eksisi |
|---|---|---|
| Küçük (8-32) | Gürültülü adımlar → bazen daha iyi genelleme, az bellek | Yavaş, kararsız |
| Büyük (256-1024+) | Hızlı (GPU paralel çalışır), kararlı | Çok bellek, bazen daha kötü genelleme |

> 🤖 **Pito diyor ki:** Genelde 32-128 arası iyi bir başlangıçtır. GPU belleğin yetmiyorsa (`CUDA out of memory`) ilk yapacağın şey batch'i küçültmek.

**Terimler:** 1000 örnek, batch 100 ise → 1 **epoch** = 10 **iterasyon** (adım). Epoch = verinin tamamını bir kez görmek.

---

## 🍞 Ezberlemeye Karşı Önlemler (Regülarizasyon)

Derin ağlar milyonlarca parametreye sahip, yani **ezberlemeye çok yatkınlar.** [Dünya 09](../09-model-degerlendirme/)'daki Ezber Emre'yi hatırla!

### 1) 🕳️ Dropout: Rastgele Çırak Tatili

Her eğitim adımında nöronların rastgele bir kısmını (mesela %30) **geçici olarak kapat.**

```
   Eğitim (her adımda farklı nöronlar kapanır)        Test (hepsi açık)
      ●──●──●                                          ●──●──●
      ●  ✕  ●     ✕ = bu adımda tatilde                ●──●──●
      ●──●──✕                                          ●──●──●
```

Neden işe yarıyor? Fırında her gün farklı çıraklar izinliyse, **hiçbir çırak "o işi zaten X yapar" diye tembellik edemez.** Herkes her işi biraz öğrenir. Ağ, tek bir nörona aşırı güvenmeyi bırakır, daha sağlam özellikler öğrenir.

```python
nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 10))
```

> 🪤 **Pito'nun Tuzağı:** Dropout sadece **eğitimde** çalışmalı! `model.eval()` demeyi unutursan test sırasında da nöronlar rastgele kapanır, tahminler her seferinde farklı ve kötü çıkar.

### 2) ⚖️ Weight Decay (L2): Ağırlıkları Küçük Tut

Ağırlıkların aşırı büyümesini cezalandırır. [Dünya 05](../05-regresyon/)'teki Ridge'in sinir ağı versiyonu.

```python
torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
```

### 3) ⏱️ Erken Durdurma: Ekmeği Tam Kıvamında Çıkar

Doğrulama kaybını her epoch izle. **İyileşmeyi bıraktığı an** dur ve en iyi andaki modeli sakla:

```
  loss
   │╲  eğitim
   │ ╲___________________________________
   │  ╲  doğrulama            ╱‾‾‾‾‾‾‾‾  ← burada fırında unuttuk, kurudu (ezber)
   │   ╲____________________╱
   │                 ↑
   │           🍞 TAM KIVAM: burada çıkar!
   └──────────────────────────────────── epoch
```

```python
en_iyi_kayip, sabir = float("inf"), 0
for epoch in range(200):
    ...
    if dogrulama_kaybi < en_iyi_kayip:
        en_iyi_kayip, sabir = dogrulama_kaybi, 0
        torch.save(model.state_dict(), "en_iyi.pt")      # En iyi hali sakla
    else:
        sabir += 1
        if sabir >= 10:                                    # 10 epoch iyileşme yoksa dur
            break
```

### 4) 📏 Batch Normalization: Her İstasyonda Kalite Ayarı

Her katmanın çıktısını, o batch içinde **ortalaması 0, sapması 1** olacak şekilde normalize eder. [Dünya 01](../01-numpy/)'deki standardizasyonun her katmanda yapılanı! Eğitimi hızlandırır ve kararlı hale getirir.

```python
nn.Sequential(nn.Linear(64, 256), nn.BatchNorm1d(256), nn.ReLU(), ...)
```

### 5) 📚 Daha Çok Veri (En İyi İlaç)

Hiçbir regülarizasyon tekniği **daha çok veri** kadar iyi çalışmaz. Veri toplayamıyorsan **veri artırma** (data augmentation) ile var olan veriyi çeşitlendirebilirsin: fotoğrafı döndür, kırp, parlaklığını değiştir ([Dünya 14](../14-transfer-learning/)).

---

## 🔬 Eğitim Sorunları Teşhis Tablosu

| Belirti | Muhtemel sebep | Ne yap? |
|---|---|---|
| Loss `NaN` / patlıyor | lr çok yüksek | lr'yi 10'a böl |
| Loss hiç düşmüyor | lr çok düşük, bug, veri-etiket uyuşmazlığı | lr'yi artır; önce **tek bir batch'i ezberletmeyi** dene |
| Eğitim ↓, doğrulama ↑ | Ezber (overfitting) | Dropout, weight decay, erken durdurma, daha çok veri |
| İkisi de yüksek | Model çok küçük / az eğitim | Daha büyük model, daha uzun eğitim |
| Loss zıplıyor | lr yüksek ya da batch çok küçük | lr'yi düşür, batch'i büyüt |

> 🤖 **Pito diyor ki:** Profesyonellerin altın kuralı: **Yeni bir model kurduğunda önce tek bir küçük batch'i ezberletmeyi dene.** Loss sıfıra yakın inmiyorsa kodunda bir hata var demektir (yanlış etiket, unutulmuş `zero_grad`...). Ezberleyebiliyorsa, sonra genellemeye odaklan.

---

## 🎲 Tekrarlanabilirlik

Rastgele başlatma, rastgele batch sırası, dropout... Her çalıştırmada sonuç biraz farklı çıkar. Deneyleri karşılaştırabilmek için tohumu sabitle:

```python
import random, numpy as np, torch
random.seed(42); np.random.seed(42); torch.manual_seed(42)
```

---

## 🎒 Çantana Koy

```python
lr: Adam için 1e-3'le başla. NaN → /10, yavaş → ×3
optim: Adam / AdamW(weight_decay=0.01) / SGD(momentum=0.9)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E); sched.step()
batch: 32-128;  epoch = verinin tamamı bir kez
nn.Dropout(0.3)        # sadece train() modunda çalışır
nn.BatchNorm1d(n)      # katman çıktısını normalize et
Erken durdurma: doğrulama kötüleşmeye başlayınca dur, en iyiyi sakla
Önce tek batch'i ezberlet → sonra genelle
torch.manual_seed(42)
```

## 🏋️ Sıra Sende

1. ⭐ Projede lr'yi 1.0 yap. Loss'a ne oluyor?
2. ⭐ Dropout oranını 0, 0.3, 0.7, 0.9 yap. Eğitim ve doğrulama doğruluğu nasıl değişiyor?
3. ⭐⭐ "Tek batch'i ezberlet" testini yaz: 32 örnekle 200 adım eğit, loss ~0 oluyor mu?
4. ⭐⭐ Projeye `ReduceLROnPlateau` scheduler'ı ekle: doğrulama kaybı 5 epoch iyileşmezse lr'yi yarıya indirsin.
5. ⭐⭐⭐ Aynı deneyi 5 farklı tohumla çalıştır. Sonuçlar ne kadar değişiyor? İki ayar arasındaki fark, tohumdan kaynaklanan farktan büyük mü? (Bu soru bilimsel ML'in kalbidir!)

## 🛠️ Dünyanın Projesi: Rıfat Usta'nın Deney Laboratuvarı 🧪

[`proje_deney_laboratuvari.py`](proje_deney_laboratuvari.py): Rakam tanıma verisinin **küçük bir parçasıyla** (ezberlemeyi kolaylaştırmak için!) 4 deney yapıyoruz ve sonuçları grafiklerle karşılaştırıyoruz:
1. 🌡️ **Fırın ısısı:** 4 farklı learning rate
2. 🏃 **Optimizer yarışı:** SGD vs SGD+Momentum vs Adam
3. 🍞 **Ezbere karşı:** hiçbir önlem yok vs Dropout vs Weight Decay vs BatchNorm vs hepsi
4. ⏱️ **Erken durdurma:** en iyi epoch'u otomatik bul, en iyi modeli sakla

```bash
python proje_deney_laboratuvari.py     # → ciktilar/deney_laboratuvari.png (CPU'da yarım dakika kadar)
```

---

**➡️ Sonraki Dünya:** [🔦 Karanlık Oda](../13-cnn/). Görüntüler için özel bir mimari: CNN!
