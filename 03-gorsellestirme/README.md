# 📺 Dünya 03: Hava Durumu Spikeri
### Veri Görselleştirme: Matplotlib

> 🧠 **Akılda Kalsın:** **Sayıyı anlatma, göster.** İnsan beyni bir tabloyu okurken zorlanır, bir grafiği bir bakışta anlar. Ve ML'de grafik, modelin nerede yanıldığını gösteren en hızlı araçtır.

---

## 🎬 Sahne

Pito yerel bir televizyon kanalında hava durumu spikeri olarak işe başladı. İlk yayın:

> 🤖 **Pito** *(kameraya)*: Sevgili izleyiciler, yarın İstanbul'da saat 06'da 8.2, 07'de 8.5, 08'de 9.1, 09'da 10.4, 10'da 11.8 derece, 11'de...
>
> 🎬 **Yapımcı Gönül Hanım** *(kulaklıktan)*: PİTO! İzleyiciler kanal değiştiriyor! Haritayı göster, okları göster, **resmi göster!**

40 tane sayı okumak yerine tek bir çizgi grafiği: *"Sabah serin, öğleden sonra ısınıyor."* Bitti.

ML'de grafiklere **her adımda** ihtiyacın olacak:
- 🔍 **Veriyi tanırken:** Dağılım nasıl? Aykırı değer var mı? Hangi özellikler ilişkili?
- 🏋️ **Eğitim sırasında:** Hata düşüyor mu? Model ezberlemeye başladı mı?
- 📏 **Değerlendirirken:** Model hangi sınıfları karıştırıyor?

---

## 🎨 İlk Grafiğin

```python
import matplotlib.pyplot as plt

saatler = [6, 9, 12, 15, 18, 21]
sicaklik = [8, 11, 16, 17, 13, 10]

plt.plot(saatler, sicaklik)
plt.title("Yarın İstanbul")
plt.xlabel("Saat")
plt.ylabel("Sıcaklık (°C)")
plt.show()               # Pencerede göster
# plt.savefig("hava.png")  # Ya da dosyaya kaydet
```

### 🏗️ Profesyonel Yol: `fig, ax`

Birden fazla grafik çizeceksen (hep çizeceksin 🙂) bu yazımı kullan:

```python
fig, ax = plt.subplots(figsize=(8, 4))     # fig = tüm tuval, ax = tek bir grafik alanı
ax.plot(saatler, sicaklik, marker="o", color="tomato", label="Bugün")
ax.set_title("Yarın İstanbul")
ax.set_xlabel("Saat")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig("hava.png", dpi=150, bbox_inches="tight")
```

```python
fig, axes = plt.subplots(2, 2, figsize=(10, 8))   # 2x2 = 4 grafik alanı
axes[0, 0].plot(...)
axes[1, 1].bar(...)
```

---

## 📊 Hangi Soruya Hangi Grafik?

Spiker her bilgi için doğru haritayı seçer. Sen de soruya göre grafik seç:

| Soru | Grafik | Kod | Hava durumunda |
|---|---|---|---|
| Zamanla nasıl **değişiyor**? | 📈 Çizgi | `ax.plot(x, y)` | Gün içinde sıcaklık |
| Kategoriler nasıl **karşılaştırılır**? | 📊 Çubuk | `ax.bar(kategoriler, degerler)` | Şehirlere göre yağış |
| Değerler nasıl **dağılmış**? | 📶 Histogram | `ax.hist(veri, bins=30)` | Yılın sıcaklıkları hangi aralıkta yoğun? |
| İki şey **ilişkili** mi? | ⚫ Saçılım | `ax.scatter(x, y)` | Sıcaklık arttıkça nem azalıyor mu? |
| Gruplar arası **dağılım farkı**? | 📦 Kutu | `ax.boxplot([g1, g2])` | Mevsimlerin sıcaklık aralıkları |
| İki boyutlu **yoğunluk / tablo**? | 🟥 Isı haritası | `ax.imshow(matris)` | Ay × saat sıcaklık tablosu |

> 🪤 **Pito'nun Tuzağı:** Pasta grafiği (pie) çizme isteğine diren. 🥧 İnsan gözü açıları karşılaştırmakta çok kötüdür. Neredeyse her zaman bir çubuk grafiği daha anlaşılırdır.

### 📶 Histogram: ML'in En Önemli Grafiği

Bir özelliğin değerleri nasıl dağılmış? Hepsi ortada mı toplanmış, bir tarafa mı yığılmış, iki tepeli mi?

```python
ax.hist(yillik_sicakliklar, bins=30, edgecolor="white")
```

```
 frekans
   │        ▆█▆
   │      ▃█████▃         ← Normal dağılım ("çan eğrisi")
   │    ▂▆███████▆▂          Doğada çok sık görülür
   │ ▁▂▅███████████▅▂▁
   └────────────────────── değer
```

### ⚫ Saçılım Grafiği: İlişkileri Görmek

```python
ax.scatter(sicaklik, dondurma_satisi, alpha=0.5)
```

Noktalar sağa yukarı gidiyorsa **pozitif ilişki** vardır: biri artınca diğeri de artar. [Dünya 05](../05-regresyon/)'te bu noktalardan geçen en iyi çizgiyi bulacağız. İşte regresyon bu!

> 🪤 **Pito'nun Tuzağı: İlişki ≠ Sebep.** Dondurma satışları arttıkça boğulma vakaları da artar. Dondurma boğulmaya sebep olmaz, ikisinin de sebebi **yaz sıcağıdır.** Grafik sana ilişkiyi gösterir, sebebi değil.

### 🟥 Isı Haritası

```python
im = ax.imshow(matris, cmap="coolwarm")
fig.colorbar(im, ax=ax)
```

Değişkenler arası **korelasyon matrisi** çizmek için ML'de çok kullanılır:

```python
korelasyon = df.corr(numeric_only=True)
ax.imshow(korelasyon, cmap="coolwarm", vmin=-1, vmax=1)
```

---

## 🐼 Pandas'tan Doğrudan Çizim

```python
df["sicaklik"].plot(kind="line")
df["sehir"].value_counts().plot(kind="bar")
df["sicaklik"].hist(bins=30)
df.plot.scatter(x="sicaklik", y="nem")
```

Hızlı keşif için harika. Sunum kalitesinde grafik için `fig, ax` ile ince ayar yap.

---

## ✨ İyi Grafiğin 6 Kuralı (Gönül Hanım'dan)

1. **Başlık** grafiğin ne anlattığını söylesin. "Sıcaklık" değil, "Temmuz'da sıcaklık 35°C'yi gördü".
2. **Eksen etiketleri** ve **birimler** olsun. (°C mi °F mi?)
3. Birden fazla çizgi varsa **lejant** (`legend`) olsun.
4. Çubuk grafikte y ekseni **sıfırdan** başlasın. Yoksa küçük farklar devasa görünür.
5. Gereksiz süs yok. 3D efekt, gölge, gökkuşağı renkleri... hepsi dikkat dağıtır.
6. Renk körlerini düşün: sadece kırmızı-yeşil ayrımına güvenme.

---

## 🎒 Çantana Koy

```python
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4))           # ya da (2, 2) ile çoklu
ax.plot(x, y, marker="o", label="..")            # çizgi: zamanla değişim
ax.bar(kat, deger)                               # çubuk: karşılaştırma
ax.hist(veri, bins=30)                           # histogram: dağılım ⭐
ax.scatter(x, y, alpha=0.5)                      # saçılım: ilişki
ax.boxplot([g1, g2])                             # kutu: gruplar
im = ax.imshow(M, cmap="coolwarm"); fig.colorbar(im)   # ısı haritası
ax.set_title() .set_xlabel() .set_ylabel() .legend() .grid(alpha=.3)
fig.tight_layout(); fig.savefig("x.png", dpi=150)
İlişki ≠ sebep 🍦🏊
```

## 🏋️ Sıra Sende

1. ⭐ Son 7 günde kaç saat uyuduğunu çizgi grafikle çiz. Başlık, eksen adı ve birim olsun.
2. ⭐ 1000 zar atışının sonuçlarını histogramla göster. (Her sayının yaklaşık eşit çıkması gerekir.) Sonra **iki zarın toplamını** 1000 kez at, histogramı çiz. Neden şekli değişti?
3. ⭐⭐ [Dünya 02](../02-pandas/)'deki `temiz_defter.csv`'yi oku: sokaklara göre ortalama geliri çubuk grafikle, yaş dağılımını histogramla, yaş ile gelir arasındaki ilişkiyi saçılım grafiğiyle çiz.
4. ⭐⭐ `np.random.default_rng().normal(0, 1, 10000)` verisinin histogramını çiz, üstüne çan eğrisini (`np.exp(-x**2/2) / np.sqrt(2*np.pi)`) çizgi olarak ekle.
5. ⭐⭐⭐ Yanıltıcı bir grafik yap (y ekseni 0'dan başlamayan çubuk grafik). Sonra aynı veriyle dürüst halini yan yana koy. Fark ne kadar büyük?

## 🛠️ Dünyanın Projesi: İstanbul'un Bir Yılı 🌦️

[`proje_veri_hikayesi.py`](proje_veri_hikayesi.py): Pito'nun ilk büyük yayını! İstanbul için **365 günlük gerçekçi bir hava verisi** üretiyoruz (mevsimler, lodos, poyraz, yağmurlu günler) ve tek bir sayfalık **görsel rapora** dönüştürüyoruz: yıllık sıcaklık eğrisi, aylık yağış, sıcaklık dağılımı, sıcaklık-nem ilişkisi, mevsim kutu grafikleri ve ay × saat ısı haritası.

```bash
python proje_veri_hikayesi.py
# → ciktilar/istanbulun_bir_yili.png
```

---

**➡️ Sonraki Dünya:** [⛰️ Sisli Dağdan İniş](../04-matematik/). Korkma, matematik bu kadar eğlenceli olmamıştı. 😄
