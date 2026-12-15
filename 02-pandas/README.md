# 📒 Dünya 02: Muhtarlık Defteri
### Pandas: Tablo Verisiyle Çalışmak

> 🧠 **Akılda Kalsın:** Gerçek veri **kirlidir.** Bir modelin başarısının yarısı, eğitimden önce veriyi ne kadar iyi temizlediğine bağlıdır. *Çöp girerse çöp çıkar.*

---

## 🎬 Sahne

Pito, mahallesinin muhtarı Saadet Hanım'a gönüllü yardım ediyor. Muhtarlık 10 yıldır mahalle sakinlerinin bilgilerini Excel'de tutuyor.

> 👵 **Saadet Hanım:** Pito, belediye bizden bir rapor istiyor. Hangi sokakta kaç kişi yaşıyor, yaş ortalaması ne, kimin aidatı ödenmemiş...
>
> 🤖 **Pito:** *(dosyayı açar)*
> - Bir satırda yaş "35", başkasında "otuz beş", birinde boş 🫠
> - "Atatürk Cad.", "ataturk caddesi", " ATATÜRK CD " hepsi aynı sokak 🙃
> - Aynı kişi üç kere yazılmış 😵
> - Birinin yaşı 250 😳
>
> 👵 **Saadet Hanım:** Herkes kendi bildiği gibi yazdı evladım...

Bu sahne bir şaka değil. Gerçek hayatta bir veri bilimcinin zamanının **%60-80'i** böyle veriyi temizlemekle geçer. Bunun aracı **Pandas.**

---

## 🧱 İki Yapı Taşı

```python
import pandas as pd

# Series: tek sütun (etiketli bir NumPy dizisi)
yaslar = pd.Series([35, 42, 28], name="yas")

# DataFrame: tablo (aynı satır etiketlerini paylaşan Series'ler)
df = pd.DataFrame({
    "ad":    ["Ayşe", "Mehmet", "Zeynep"],
    "yas":   [35, 42, 28],
    "sokak": ["Lale", "Gül", "Lale"],
})
```

```
        ad      yas   sokak      ← sütunlar (columns)
   0    Ayşe     35   Lale
   1    Mehmet   42   Gül
   2    Zeynep   28   Lale
   ↑
   index (satır etiketleri)
```

> 🤖 **Pito diyor ki:** DataFrame'in her sütunu aslında bir NumPy dizisi. [Dünya 01](../01-numpy/)'de öğrendiğin toptan işlemler burada da aynen geçerli!

---

## 📂 Dosya Okumak ve Yazmak

```python
df = pd.read_csv("sakinler.csv")              # CSV
df = pd.read_excel("sakinler.xlsx")           # Excel (pip install openpyxl)
df.to_csv("temiz.csv", index=False)           # Kaydet
```

---

## 👀 İlk Bakış: Veriyi Tanı

Yeni bir veriyle karşılaşınca **her zaman** bu beşliyi çalıştır:

```python
df.head()        # İlk 5 satır
df.shape         # (satır, sütun) sayısı
df.info()        # Sütun türleri ve kaç tane boş değer var ⭐
df.describe()    # Sayısal sütunların istatistikleri (ortalama, min, max...)
df.isna().sum()  # Her sütunda kaç boş değer var
```

```python
df["sokak"].value_counts()     # Hangi değerden kaç tane var
df["sokak"].unique()           # Farklı değerler neler
```

---

## 🎯 Seçmek

```python
df["yas"]                     # Tek sütun → Series
df[["ad", "yas"]]             # Birden fazla sütun → DataFrame (çift köşeli parantez!)

df.loc[0]                     # Etiketi 0 olan satır
df.loc[0, "ad"]               # 0. satırın adı
df.iloc[-1]                   # Konumu son olan satır (i = integer, sıra numarası)

# Şartla seçmek (NumPy maskesi gibi!)
df[df["yas"] > 30]
df[(df["yas"] > 30) & (df["sokak"] == "Lale")]   # VE   → &
df[(df["yas"] < 18) | (df["yas"] > 65)]          # VEYA → |
df[df["sokak"].isin(["Lale", "Gül"])]
```

> 🪤 **Pito'nun Tuzağı:** Pandas'ta `and` / `or` çalışmaz, **`&` / `|`** kullanılır. Ve her şartı **parantez** içine almalısın:
> ```python
> df[df["yas"] > 30 and df["sokak"] == "Lale"]       # ❌ ValueError
> df[(df["yas"] > 30) & (df["sokak"] == "Lale")]     # ✅
> ```

---

## 🧹 Temizlik Kiti

### 1) Boş Değerler (NaN)

```python
df.isna().sum()                              # Nerede kaç tane boş var?
df.dropna(subset=["ad"])                     # Adı boş olan satırları at
df["yas"] = df["yas"].fillna(df["yas"].median())   # Boş yaşları medyan ile doldur
```

> 🤖 **Pito diyor ki:** Boşları **silmek mi doldurmak mı?** Satırların sadece %1'i boşsa silmek çoğu zaman sorun değil. %30'u boşsa silersen verinin üçte birini çöpe atarsın. Doldurmak (ortalama, medyan, en sık değer) genelde daha iyidir. Boş olmanın kendisi de bir bilgi olabilir: `df["gelir_bos_mu"] = df["gelir"].isna()`

### 2) Yanlış Türler

```python
df["yas"] = pd.to_numeric(df["yas"], errors="coerce")   # Sayıya çevrilemeyenler → NaN
df["tarih"] = pd.to_datetime(df["tarih"], errors="coerce", dayfirst=True)
```

### 3) Metin Temizliği: `.str`

```python
df["sokak"] = (
    df["sokak"]
    .str.strip()                         # Kenar boşlukları
    .str.lower()                         # Küçük harf
    .str.replace("cad.", "caddesi")      # Kısaltmaları aç
)
```

### 4) Tekrarlar

```python
df.duplicated().sum()                    # Kaç tekrar var?
df = df.drop_duplicates(subset=["tc_son4", "ad"])
```

### 5) Mantıksız Değerler (Aykırı Değerler)

```python
df = df[df["yas"].between(0, 120)]       # 250 yaşında kimse yok 🙂
```

---

## 🧮 Yeni Sütunlar

```python
df["dogum_yili"] = 2026 - df["yas"]                          # Toptan işlem
df["yas_grubu"] = pd.cut(df["yas"], bins=[0, 18, 35, 65, 120],
                         labels=["çocuk", "genç", "yetişkin", "yaşlı"])
df["ad_uzunluk"] = df["ad"].str.len()
df["kategori"] = df["gelir"].apply(lambda g: "yüksek" if g > 50_000 else "normal")
```

> 🪤 **Pito'nun Tuzağı:** `.apply()` içinde her satır için Python fonksiyonu çalışır, yani yavaştır. Toptan bir yolu varsa (`np.where`, `pd.cut`, `.str`) onu tercih et:
> ```python
> df["kategori"] = np.where(df["gelir"] > 50_000, "yüksek", "normal")   # 🚀
> ```

---

## 📊 Gruplamak: `groupby` ⭐

Pandas'ın süper gücü. "Her sokak için ortalama yaş ne?"

```python
df.groupby("sokak")["yas"].mean()

df.groupby("sokak").agg(
    kisi_sayisi=("ad", "count"),
    ortalama_yas=("yas", "mean"),
    borclu=("aidat_odendi", lambda x: (~x).sum()),
)
```

Okunuşu: **"Tabloyu sokaklara göre gruplara ayır, her grubun yaşlarının ortalamasını al."**

```
   Ayır (split)         Uygula (apply)        Birleştir (combine)
   Lale: 35, 28   ──►   ort = 31.5     ──┐
   Gül:  42, 51   ──►   ort = 46.5     ──┼──►   Lale 31.5
   Nar:  19       ──►   ort = 19       ──┘      Gül  46.5
                                                Nar  19.0
```

### Çapraz Tablo

```python
pd.crosstab(df["sokak"], df["yas_grubu"])      # Hangi sokakta hangi yaş grubundan kaç kişi
df.pivot_table(index="sokak", columns="cinsiyet", values="yas", aggfunc="mean")
```

### Sıralamak

```python
df.sort_values("yas", ascending=False).head(10)     # En yaşlı 10 kişi
```

---

## 🔗 Tabloları Birleştirmek: `merge`

Sakinler bir tabloda, aidat ödemeleri başka bir tabloda:

```python
birlesik = sakinler.merge(odemeler, on="sakin_id", how="left")
```

| `how` | Anlamı |
|---|---|
| `"inner"` | Sadece iki tabloda da olanlar |
| `"left"` | Soldaki herkes kalsın, sağda karşılığı yoksa NaN |
| `"outer"` | Herkes |

---

## 🎒 Çantana Koy

```python
import pandas as pd
df = pd.read_csv(...);  df.to_csv(..., index=False)
df.head() .shape .info() .describe() .isna().sum() ["s"].value_counts()

df["s"]  df[["a", "b"]]  df.loc[etiket, "s"]  df.iloc[sira]
df[(df.a > 1) & (df.b == "x")]       # & | ve parantez!

df.dropna()  .fillna()  pd.to_numeric(errors="coerce")  pd.to_datetime()
df["s"].str.strip().str.lower().str.replace()
df.drop_duplicates()   df[df.s.between(a, b)]
pd.cut()  np.where()  .apply() (yavaş!)

df.groupby("k")["s"].mean()   .agg(ad=("sutun", "fonk"))
pd.crosstab()  .pivot_table()  .sort_values()  .merge(on=, how=)
```

## 🏋️ Sıra Sende

1. ⭐ 5 arkadaşının adı, yaşı ve şehrinden bir DataFrame oluştur. 25 yaşından büyükleri listele.
2. ⭐ `df.describe()` çıktısındaki `25%`, `50%`, `75%` ne demek? Araştır ve kendi cümlenle yaz.
3. ⭐⭐ Bir sütundaki boş değerleri o sütunun **grubunun** ortalamasıyla doldur. (Mesela boş yaşları, kişinin sokağındaki ortalama yaşla.) İpucu: `groupby(...).transform("mean")`
4. ⭐⭐ `pd.cut` ile gelirleri 4 dilime ayır, her dilimde aidat ödeme oranını hesapla.
5. ⭐⭐⭐ [Kaggle](https://www.kaggle.com/datasets)'dan ilgini çeken bir CSV indir (mesela İstanbul'la ilgili bir veri seti). Bu dünyadaki 5 adımlık temizliği uygula ve 3 ilginç bulgu çıkar.

## 🛠️ Dünyanın Projesi: Mahalle Anketi Temizliği 🏘️

[`proje_mahalle_anketi.py`](proje_mahalle_anketi.py): Saadet Hanım'ın **gerçekçi derecede dağınık** 1200 satırlık defterini üretiyoruz (yazım hataları, boşluklar, "otuz beş" yazılmış yaşlar, tekrarlar, 250 yaşındaki dedeler 👴). Sonra adım adım temizliyoruz ve her adımda **ne kadar veri kurtardığımızı** raporluyoruz. Sonunda belediyenin istediği raporu hazırlıyoruz.

```bash
python proje_mahalle_anketi.py
# → veri/kirli_defter.csv, veri/temiz_defter.csv
```

---

**➡️ Sonraki Dünya:** [📺 Hava Durumu Spikeri](../03-gorsellestirme/). Sayılar konuşmaya başlıyor.
