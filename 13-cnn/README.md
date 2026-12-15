# 🔦 Dünya 13: Karanlık Oda
### CNN: Evrişimli Sinir Ağları ile Görüntü Tanıma

> 🧠 **Akılda Kalsın:** Karanlık bir odada bir resmi tanımak için **küçük bir el fenerini** resmin üstünde gezdirirsin. Fener her yerde aynı şeyi arar: bir köşe, bir kenar, bir kıvrım... CNN tam olarak budur: küçük **filtreler** resmin üstünde kayar, önce basit desenleri, sonra bunlardan oluşan karmaşık şekilleri bulur.

---

## 🎬 Sahne

Elektrikler kesildi. Pito, karanlık bir müzede, elinde küçük bir el feneriyle bir tablonun önünde duruyor.

> 🤖 **Pito:** Tablonun tamamını aynı anda göremiyorum. Feneri soldan sağa, yukarıdan aşağı gezdiriyorum...
>
> *(fener tablonun üstünde yavaşça kayıyor)*
>
> 🤖 **Pito:** Burada bir kenar var... şurada bir kıvrım... iki göz gibi yuvarlak şeyler... bir burun... **Bu bir portre!** 🖼️
>
> 🕯️ **Müze bekçisi Halil Amca:** Aferin! Hiç tamamını görmeden anladın. Küçük parçalardan büyük resmi kurdun.

---

## 🤔 Neden Normal Sinir Ağı Yetmiyor?

[Dünya 11](../11-pytorch/)'de rakamları tanırken 8×8'lik resmi **düzleştirip** 64 sayılık bir vektöre çevirdik. Bunun üç büyük sorunu var:

1. 📐 **Komşuluk kayboluyor.** Bir piksel ile hemen yanındaki piksel arasındaki ilişkiyi model bilmiyor. Düzleştirince satırlar birbirinden kopuyor.
2. 🐘 **Parametre patlaması.** 224×224 renkli bir fotoğraf = 150.528 sayı. İlk katmanda 1000 nöron olsa **150 milyon** ağırlık!
3. ↔️ **Kayma sorunu.** Kedi resmin solundaysa öğrendiğini, sağdayken **baştan öğrenmesi** gerekir. Çünkü farklı pikseller, farklı ağırlıklar.

CNN üçünü birden çözer.

---

## 🔦 Evrişim (Convolution): Feneri Gezdirmek

Küçük bir **filtre** (mesela 3×3'lük bir ağırlık matrisi) resmin üstünde kayar. Her konumda altındaki piksellerle çarpıp toplar:

```
       RESİM (5×5)                FİLTRE (3×3)          SONUÇ (3×3)
   ┌───┬───┬───┬───┬───┐         ┌────┬───┬───┐
   │ 0 │ 0 │ 9 │ 9 │ 9 │         │ -1 │ 0 │ 1 │       ┌────┬────┬───┐
   ├───┼───┼───┼───┼───┤         ├────┼───┼───┤       │ 27 │ 27 │ 0 │
   │ 0 │ 0 │ 9 │ 9 │ 9 │    ⊛    │ -1 │ 0 │ 1 │   =   ├────┼────┼───┤
   ├───┼───┼───┼───┼───┤         ├────┼───┼───┤       │ 27 │ 27 │ 0 │
   │ 0 │ 0 │ 9 │ 9 │ 9 │         │ -1 │ 0 │ 1 │       ├────┼────┼───┤
   ├───┼───┼───┼───┼───┤         └────┴───┴───┘       │ 27 │ 27 │ 0 │
   │ 0 │ 0 │ 9 │ 9 │ 9 │         "soldan sağa         └────┴────┴───┘
   ├───┼───┼───┼───┼───┤          aydınlanma"           ↑
   │ 0 │ 0 │ 9 │ 9 │ 9 │          dedektörü          kenar BURADA!
   └───┴───┴───┴───┴───┘
```

Bu filtre bir **dikey kenar dedektörü.** Karanlıktan aydınlığa geçişin olduğu yerde büyük değer verir. [Dünya 01](../01-numpy/)'deki Sobel filtresini hatırladın mı? Tam olarak buydu!

**Büyük fark:** Dünya 01'de filtreyi **biz elle yazdık.** CNN'de filtrelerin sayıları **öğrenilir.** Model hangi desenleri araması gerektiğine kendisi karar verir.

### Üç Süper Güç

| Özellik | Anlamı | Çözdüğü sorun |
|---|---|---|
| 🏠 **Yerellik** | Fener sadece küçük bir bölgeye bakar | Komşuluk korunur |
| 🔁 **Ağırlık paylaşımı** | Aynı fener (aynı 9 sayı) resmin **her yerinde** kullanılır | 150 milyon yerine birkaç bin parametre |
| ↔️ **Kaymaya dayanıklılık** | Kenar nerede olursa olsun aynı fener bulur | Kedi solda da sağda da tanınır |

### Birden Fazla Fener: Kanallar

Bir katmanda tek fener değil, **onlarca** fener olur: biri dikey kenar arar, biri yatay, biri köşe, biri kırmızı leke... Her fener kendi **özellik haritasını** (feature map) üretir.

```python
nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
#            ↑ gri resim      ↑ 16 farklı fener      ↑ 3×3   ↑ kenarlar kaybolmasın
```

Renkli resimde `in_channels=3` (R, G, B).

---

## 🗜️ Pooling: Özetlemek

Her 2×2'lik bölgeden sadece **en büyük** değeri al. Resim yarı boyuta iner:

```
   ┌───┬───┬───┬───┐
   │ 1 │ 3 │ 2 │ 1 │         ┌───┬───┐
   ├───┼───┼───┼───┤  max    │ 5 │ 4 │
   │ 5 │ 2 │ 4 │ 0 │  ───►   ├───┼───┤
   ├───┼───┼───┼───┤  2×2    │ 7 │ 9 │
   │ 7 │ 1 │ 9 │ 2 │         └───┴───┘
   ├───┼───┼───┼───┤
   │ 0 │ 6 │ 3 │ 8 │    "Bu bölgede kenar VAR MI?"
   └───┴───┴───┴───┘    Nerede olduğu tam önemli değil.
```

Faydaları: hesap azalır, küçük kaymalar önemsizleşir, sonraki fenerler **daha geniş bir alanı** görür.

```python
nn.MaxPool2d(2)
```

---

## 🏗️ Katman Katman Soyutlama

CNN'nin büyüsü, katmanlar derinleştikçe fenerlerin **daha karmaşık** şeyler aramaya başlamasıdır:

```
   Katman 1: ── │ ╱ ╲  (kenarlar, renk geçişleri)
        ↓
   Katman 2: ┌ ┐ ○ ∿  (köşeler, kıvrımlar, dokular)
        ↓
   Katman 3: 👁️ 👃 🐾  (göz, burun, pati gibi parçalar)
        ↓
   Katman 4: 🐱 🐶 🚗  (bütün nesneler)
```

Halil Amca'nın dediği gibi: **küçük parçalardan büyük resim.** Ve kimse modele "göz şöyle görünür" demedi. Hepsini kendisi keşfetti.

---

## 🧱 Tipik Bir CNN

```python
class SekilTanici(nn.Module):
    def __init__(self, sinif_sayisi=5):
        super().__init__()
        self.ozellik_cikarici = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 32×32 → 16×16
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16×16 → 8×8
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 8×8   → 4×4
        )
        self.siniflandirici = nn.Sequential(
            nn.Flatten(),                       # 64 × 4 × 4 = 1024
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, sinif_sayisi),
        )

    def forward(self, x):                       # x: (batch, kanal, yükseklik, genişlik)
        return self.siniflandirici(self.ozellik_cikarici(x))
```

İki bölüm: **göz** (conv + pool: özellikleri bulur) ve **beyin** (linear: karar verir).

> 🤖 **Pito diyor ki:** Projede son pooling olarak `nn.AdaptiveMaxPool2d(1)` kullandık. Her fenerin haritasından **tek bir sayı** alır: "Bu desen resmin **herhangi bir yerinde** var mı?" Böylece model, şeklin nerede durduğunu hiç umursamaz ve resim boyutu değişse bile çalışır. Modern mimarilerin (ResNet gibi) çoğu sonda bunu (ya da ortalama alan kardeşi `AdaptiveAvgPool2d`'yi) kullanır.

> 🪤 **Pito'nun Tuzağı:** PyTorch resimleri **(batch, kanal, yükseklik, genişlik)** sırasında bekler: `(32, 1, 28, 28)`. Matplotlib ve NumPy ise genelde **(yükseklik, genişlik, kanal)** kullanır. Tek bir resim verirken batch boyutunu unutma: `x.unsqueeze(0)`. Çevirmek için: `x.permute(0, 3, 1, 2)`.

> 🪤 **Pito'nun Tuzağı 2:** `nn.Linear(?, 128)`'deki `?` sayısını hesaplamak sinir bozucudur. Kolay yol: modele sahte bir resim ver ve şekline bak:
> ```python
> print(model.ozellik_cikarici(torch.zeros(1, 1, 32, 32)).shape)   # torch.Size([1, 64, 4, 4])
> ```

### Boyut Hesabı

`padding=1` ve `kernel_size=3` ise conv boyutu **değiştirmez.** Her `MaxPool2d(2)` **yarıya** indirir.

---

## 🏆 Ünlü CNN Mimarileri

| Model | Yıl | Ne getirdi? |
|---|---|---|
| **LeNet** | 1998 | Çek üzerindeki rakamları okudu. İlk başarılı CNN. |
| **AlexNet** | 2012 | ImageNet'i ezdi, derin öğrenme devrimini başlattı |
| **VGG** | 2014 | "Sadece 3×3 conv kullan, derinleş" |
| **ResNet** ⭐ | 2015 | **Kısayol bağlantıları** ile 150+ katman eğitilebildi |
| **EfficientNet**, **ConvNeXt** | 2019-22 | Daha verimli, daha güçlü |

Bunları sıfırdan eğitmen gerekmez: [Dünya 14](../14-transfer-learning/)'te hazır eğitilmiş halini alıp kendi problemine uyarlayacağız.

---

## 🎒 Çantana Koy

```python
nn.Conv2d(giris_kanal, cikis_kanal, kernel_size=3, padding=1)   # fener: boyut aynı kalır
nn.MaxPool2d(2)                                                 # özetle: boyut yarıya
nn.Flatten()  →  nn.Linear(...)                                 # göz → beyin
Resim tensörü: (batch, kanal, H, W)       tek resim: x.unsqueeze(0)
Boyutu bilmiyorsan: model.goz(torch.zeros(1, C, H, W)).shape
Yerellik + ağırlık paylaşımı + kaymaya dayanıklılık = CNN'nin süper gücü
Katmanlar derinleştikçe: kenar → doku → parça → nesne
```

## 🏋️ Sıra Sende

1. ⭐ 5×5'lik bir NumPy resmine 3×3 yatay kenar filtresini elle uygula (döngüyle). Sonucu `ornekler.py`'deki `F.conv2d` sonucuyla karşılaştır.
2. ⭐ Projedeki modelin her katmanından sonraki tensör şeklini yazdır.
3. ⭐⭐ Projede MLP ile CNN'yi **parametre sayısı ve doğruluk** açısından karşılaştır. Hangisi daha verimli?
4. ⭐⭐ Projede `MaxPool2d` katmanlarını kaldır (Linear'ın giriş boyutunu düzelt!). Kaydırma testinde ne değişti?
5. ⭐⭐⭐ `torchvision.datasets.FashionMNIST` ile (internetten iner) kıyafet tanıyan bir CNN eğit. Hangi kıyafetler en çok karışıyor?

## 🛠️ Dünyanın Projesi: Şekil Tanıyıcı 🔺⭕⬛

[`proje_sekil_tanici.py`](proje_sekil_tanici.py): Kendi veri setimizi kendimiz üretiyoruz ([`sekiller.py`](sekiller.py)): **daire, kare, üçgen, yıldız ve artı**, rastgele boyut, konum, açı ve gürültüyle 32×32 resimler. Sonra:
1. MLP (düzleştirilmiş) vs CNN yarışı
2. **Kaydırma testi:** Şekilleri sadece resmin ortasında eğit, köşelerde test et. Hangisi dayanıklı?
3. Modelin öğrendiği **ilk katman fenerlerini** görselleştir
4. Bir yıldızın her katmandaki **özellik haritalarını** görselleştir: model neye bakıyor?

```bash
python proje_sekil_tanici.py      # → ciktilar/sekil_tanici.png (CPU'da 1-2 dk)
```

---

**➡️ Sonraki Dünya:** [👨‍🍳 Usta Şefin Stajyeri](../14-transfer-learning/). Milyonlarca fotoğrafla eğitilmiş bir modelin bilgisini devralıyoruz.
