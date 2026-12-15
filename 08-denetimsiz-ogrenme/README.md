# 🧦 Dünya 08: Çorap Çekmecesi
### Denetimsiz Öğrenme: K-Means Kümeleme ve PCA

> 🧠 **Akılda Kalsın:** Etiket yoksa, **benzerleri bir araya topla.** Kimse sana "bu çorap şu gruba ait" demez; renklerine, boylarına bakıp kendin gruplarsın. Çok boyutlu veriyi anlamak içinse **gölgesine bak** (PCA).

---

## 🎬 Sahne

Pito çamaşır makinesinden 60 tek çorap çıkardı ve yatağın üstüne döktü.

> 🤖 **Pito:** Bunları eşleştirmem lazım ama hiçbirinin üstünde "ben şu çorabın eşiyim" yazmıyor! 😩
>
> 👵 **Babaannesi Nuriye Hanım** *(örgüsünü bırakır)*: Ne var bunda evladım? Benzerleri yan yana koy. Beyazlar bir yere, siyahlar bir yere, renkliler bir yere. Sonra her grubun içine bak, birbirine en çok benzeyenleri tekrar ayır.
>
> 🤖 **Pito:** Ama kaç grup olacağını bilmiyorum ki?
>
> 👵 **Nuriye Hanım:** Birkaç farklı sayı dene, hangisi en mantıklı duruyorsa o.

Şimdiye kadar hep **denetimli** öğrenme yaptık: her örneğin doğru cevabı (etiketi) vardı. Gerçek hayatta çoğu verinin etiketi **yoktur.** Bir marketin 100.000 müşterisi var ama kimse onları "tutumlu öğrenci", "hafta sonu aile alışverişçisi" diye etiketlememiş. **Denetimsiz öğrenme** bu gizli yapıyı kendisi bulur.

---

## 🎯 K-Means: Merkezler Etrafında Toplanmak

K-Means, verideki noktaları **K tane** gruba ayırır. Algoritma çok basit:

```
  1. 🎲 Rastgele K tane "merkez" seç (K = kaç grup istiyorsun)
  2. 🧲 Her noktayı EN YAKIN merkeze ata
  3. 📍 Her merkezi, kendine atanan noktaların ORTASINA taşı
  4. 🔁 Merkezler artık yer değiştirmeyene kadar 2 ve 3'ü tekrarla
```

```
   Adım 1           Adım 2              Adım 3            Son
   · · ✕   · ·      🔵🔵✕  🔴🔴        🔵🔵    🔴🔴       🔵🔵    🔴🔴
   ·  ·  ·  ✕       🔵 🔵 🔴 ✕         🔵✕🔵  🔴✕🔴      🔵✕🔵  🔴✕🔴
    · ·    · ·      🔵🔵   🔴🔴        🔵🔵    🔴🔴       🔵🔵    🔴🔴
   (✕ = merkez)     (en yakına ata)    (merkezi taşı)   (oturdu)
```

```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=4, random_state=0, n_init=10)
gruplar = kmeans.fit_predict(X)            # Her noktanın grup numarası: [0, 2, 1, 1, 3, ...]
kmeans.cluster_centers_                    # Grup merkezleri
```

> 🪤 **Pito'nun Tuzağı:** K-Means **uzaklık** hesaplar. Bir özellik 0-1 arası (indirim kullanma oranı), diğeri 0-100.000 arası (yıllık harcama) ise, uzaklığı tamamen harcama belirler, diğeri hiç sayılmaz! Kümelemeden önce **mutlaka ölçekle** (`StandardScaler`).

### 🤔 K Kaç Olmalı?

Nuriye Hanım'ın tavsiyesi: farklı K'lar dene.

**1) Dirsek Yöntemi (Elbow):** Her K için "noktalar merkezlerine ne kadar uzak?" (inertia) hesapla. K arttıkça hep düşer (her nokta kendi grubu olursa 0 olur!). Düşüşün **yavaşladığı dirsek noktasını** seç.

```
  inertia
    │█
    │ █
    │  █
    │   ▆  ← dirsek! (K=4)
    │      ▃ ▂ ▂ ▁ ▁
    └──────────────── K
     1 2 3 4 5 6 7 8
```

**2) Siluet Skoru:** "Her nokta kendi grubuna, komşu gruptan ne kadar daha yakın?" -1 ile 1 arası; yüksek = iyi ayrılmış gruplar.

```python
from sklearn.metrics import silhouette_score
silhouette_score(X, gruplar)
```

> 🤖 **Pito diyor ki:** Matematik sana bir aralık söyler, ama son kararı **iş mantığı** verir. Pazarlama ekibi 4 farklı kampanya yönetebiliyorsa, siluet 7 dese bile 4 grup daha kullanışlı olabilir. Ve her grubu **insan diliyle tarif edebilmelisin:** "Grup 2 = gece alışveriş yapan genç çalışanlar."

### Diğer Kümeleme Yöntemleri

| Yöntem | Ne zaman? |
|---|---|
| **K-Means** | Gruplar yuvarlak ve benzer büyüklükteyse. Hızlı, basit. |
| **DBSCAN** | Grupların şekli tuhafsa (hilal, halka) ve **aykırı noktaları** ayırmak istiyorsan. K'yı kendisi bulur. |
| **Hiyerarşik** | Grupların bir **soy ağacını** görmek istiyorsan (dendrogram) |

---

## 🔦 PCA: Gölge Oyunu

> 🤖 **Pito:** Müşterilerin 12 özelliği var. 12 boyutlu bir grafiği nasıl çizeceğim?! 🤯
>
> 👵 **Nuriye Hanım** *(bir el feneri ile duvara gölge oyunu yaparak)*: Elim 3 boyutlu ama duvardaki gölgesi 2 boyutlu. Yine de kuş mu köpek mi anlıyorsun, değil mi? Önemli olan **feneri doğru açıdan tutmak.** Yandan tutarsan sadece bir çizgi görürsün.

**PCA (Temel Bileşen Analizi)**, çok boyutlu veriyi, **en çok bilgiyi koruyacak açıdan** daha az boyuta düşürür. "En çok bilgi" = verinin **en çok yayıldığı** yönler.

```
   3 boyutlu bir kalem:

   Uzunluğuna bakan gölge:  ━━━━━━━━━━━━━━  ← kalem olduğu belli (çok bilgi)
   Ucundan bakan gölge:          •           ← nokta, ne olduğu belli değil (az bilgi)

   PCA, birinci gölgeyi bulur.
```

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_olcekli)          # 12 boyut → 2 boyut
pca.explained_variance_ratio_                 # [0.41, 0.22] → 2 boyut bilginin %63'ünü koruyor
```

PCA ne işe yarar?
1. 🎨 **Görselleştirme:** 64 boyutlu el yazısı rakamları 2 boyutta çizip gruplaşmayı görmek
2. 🗜️ **Sıkıştırma:** 1000 özelliği 50'ye indirip modeli hızlandırmak
3. 🧹 **Gürültü temizleme:** Az bilgi taşıyan yönleri atmak

> 🪤 **Pito'nun Tuzağı:** PCA'nın bulduğu yeni eksenler (PC1, PC2) "yaş" ya da "gelir" gibi anlamlı şeyler değildir; **eski özelliklerin karışımıdır.** Yorumlamak için `pca.components_`'e bakıp her eksende hangi özelliklerin ağır bastığını incelemen gerekir.

> 🤖 **Pito diyor ki:** PCA doğrusal bir gölge oyunudur. Karmaşık, kıvrımlı veriler için **t-SNE** ve **UMAP** gibi daha "esnek" gölge yöntemleri vardır. Sadece görselleştirme için kullanılırlar ama gruplaşmayı çok daha net gösterirler. `ornekler.py`'de t-SNE ile el yazısı rakamlarını göreceksin. 🎨

---

## 🎒 Çantana Koy

```python
from sklearn.preprocessing import StandardScaler     # ÖNCE ÖLÇEKLE!
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

km = KMeans(n_clusters=k, n_init=10, random_state=0)
etiket = km.fit_predict(X_olcekli);  km.cluster_centers_;  km.inertia_
K seçimi: dirsek (inertia) + siluet + İŞ MANTIĞI
Her grubu insan diliyle tarif et: df.groupby(etiket).mean()

pca = PCA(n_components=2);  X2 = pca.fit_transform(X_olcekli)
pca.explained_variance_ratio_   # her bileşen bilginin yüzde kaçı?
```

## 🏋️ Sıra Sende

1. ⭐ `make_blobs(n_samples=300, centers=4)` ile veri üret, K-Means ile grupla ve renkli çiz.
2. ⭐ Aynı veride K'yı 2, 3, 4, 6 yap. Hangisi en anlamlı görünüyor? Siluet skoru ne diyor?
3. ⭐⭐ `make_moons()` ile hilal şeklinde veri üret. K-Means ne yapıyor? `DBSCAN(eps=0.2)` dene. Fark ne?
4. ⭐⭐ `load_digits()` verisinde PCA ile kaç bileşen bilginin %90'ını koruyor? (`np.cumsum(pca.explained_variance_ratio_)`)
5. ⭐⭐⭐ Bir fotoğrafı (NumPy dizisi) piksellerinin renklerine göre K-Means ile 8 renge indir (renk sıkıştırma). [Dünya 01](../01-numpy/)'deki manzarayla dene!

## 🛠️ Dünyanın Projesi: Pito Market Müşteri Segmentasyonu 🛒

[`proje_musteri_segmentasyonu.py`](proje_musteri_segmentasyonu.py): Pito'nun marketinde 3000 müşteri var ama etiket yok. Alışveriş sıklığı, sepet tutarı, indirim kullanımı, online oranı, gece alışverişi, kategori tercihleri gibi 10 özellikten:
1. Ölçekle → dirsek ve siluet grafikleriyle K'yı seç
2. K-Means ile grupla
3. Her grubun **profilini** çıkar ve ona bir **isim** ver ("🎓 Gece kuşu öğrenciler", "👨‍👩‍👧 Hafta sonu aileler"...)
4. PCA ile 2D haritada grupları göster
5. Her gruba özel **kampanya önerisi**

```bash
python proje_musteri_segmentasyonu.py
# → ciktilar/musteri_segmentleri.png
```

---

**➡️ Sonraki Dünya:** [📝 Ezberci Öğrenci](../09-model-degerlendirme/). Bölge 2'nin finali: modelin gerçekten öğrendiğinden nasıl emin olursun?
