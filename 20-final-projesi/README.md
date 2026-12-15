# 🎓 Dünya 20: Mezuniyet
### Final Projesi: Çizimini Tahmin Eden Yapay Zekâ 🎨

> 🧠 **Akılda Kalsın:** Çıraklığın bitti. Usta, mezuniyet sınavında sana tek bir iş verir: **baştan sona** bir şey yap. Veriyi sen hazırla, modeli sen kur, sen eğit, sen ölç, sen dükkânı aç. Ve en önemlisi: **gerçek insanlar** kullansın.

---

## 🎬 Sahne

Pito'nun mezuniyet günü. Bütün dünyalardan tanıdıklar salonda: Hasan Amca, Hüseyin Bey, Kaan Hoca, Nermin Teyze, Ali Usta, Dr. Selin...

> 👩‍🔬 **Dr. Selin:** Pito, mezuniyet projen ne?
>
> 🤖 **Pito:** Bir tuval açıyorum, siz bir şey çiziyorsunuz, ben ne çizdiğinizi tahmin ediyorum! ⭐❤️🏠
>
> 👴 **Hüseyin Bey:** *(tuvale titrek bir ev çizer)* Bil bakalım...
>
> 🤖 **Pito:** 🏠 ev! %94 eminim.
>
> 👴 **Hüseyin Bey:** Vay be! Peki bunu nasıl öğrendin? Kimse sana binlerce ev çizimi vermedi ki.
>
> 🤖 **Pito:** Kendim çizdim! Titrek bir elle, binlerce kez. Ama asıl sınav sizin çizimleriniz. Yanlış bildiğimde bana doğrusunu söylerseniz, onları da öğreniyorum. 🔄

---

## 🗺️ Bu Proje Hangi Dünyalardan Yapıldı?

| Aşama | Dosya | Ne yapıyor? | Hangi dünyadan? |
|---|---|---|---|
| ✏️ **Veri** | [`cizimler.py`](cizimler.py) | NumPy ile şekil tarifleri, "titrek el" ile veri artırma, ortak ön işleme | [01](../01-numpy/), [02](../02-pandas/), [13](../13-cnn/), [14](../14-transfer-learning/) |
| 🧠 **Model** | [`egitim.py`](egitim.py) | CNN: el fenerleri ve havuzlama, BatchNorm, Dropout | [11](../11-pytorch/), [12](../12-egitim-sanati/), [13](../13-cnn/) |
| 🏋️ **Eğitim** | [`egitim.py`](egitim.py) | AdamW + OneCycle, karışıklık matrisi, deney defteri | [06](../06-siniflandirma/), [09](../09-model-degerlendirme/), [12](../12-egitim-sanati/), [18](../18-deney-takibi/) |
| 🏪 **Dükkân** | [`tahmin_uygulamasi.py`](tahmin_uygulamasi.py) | FastAPI + pydantic, HTML tuval, girdi doğrulama | [19](../19-deploy/) |
| ✅ **Testler** | [`test_tahmin_uygulamasi.py`](test_tahmin_uygulamasi.py) | Ön işleme, API, bozuk girdiler, hiç görülmemiş tarzda çizimler | [19](../19-deploy/) |
| 🔄 **Döngü** | `toplanan/` | Kullanıcılar yanlışları düzeltir → yeniden eğit → gerçek başarıyı ölç | [18](../18-deney-takibi/), [19](../19-deploy/) |

Her parça daha önce bir dünyada öğrendiğin bir şey. Mezuniyet projesi yeni bir şey öğretmiyor; **hepsini birbirine bağlamayı** öğretiyor. Ve bu, işin en zor kısmı. 🧩

---

## ✏️ 1. Veri: İnsan Çizimi Yoksa Ne Yapacağız?

Gerçek bir proje genelde **veri olmadan** başlar. Seçenekler:

| Yol | Artısı | Eksisi |
|---|---|---|
| Hazır veri seti bul (örn. Google'ın "Quick, Draw!" veri seti) | Milyonlarca gerçek çizim | Senin sınıfların olmayabilir, büyük indirme |
| İnsanlara çizdir, etiketle | Gerçek veri | Yavaş, zahmetli, pahalı |
| **Sentetik veri üret** | Hızlı, sınırsız, etiket bedava | Gerçeğe ne kadar benzer? 🤔 |

Biz üçüncüsüyle başlıyoruz ve ikincisini **uygulamanın içine** koyuyoruz. Her şekil bir "tarif" (koordinat listesi), sonra "titrek el" ile bozuluyor:

```python
def ciz(sinif, rng):
    aci = rng.uniform(-0.3, 0.3)                 # biraz eğik
    olcek = rng.uniform(0.55, 0.95)              # büyüklü küçüklü
    kalinlik = rng.integers(3, 12)               # farklı kalemler
    for vurus in sekil_tarifi(sinif, rng):
        v = _titret(vurus, rng, siddet=...)      # el titremesi: düzgün gürültü
        ...
```

```bash
python cizimler.py        # → ciktilar/cizim_ornekleri.png  (9 sınıf × 8 örnek)
```

### 🎯 Ortak Ön İşleme: En Sinsi Hata

> 🪤 **Pito'nun Tuzağı:** Bir modelin canlıda kötü çalışmasının en yaygın sebebi: **eğitimdeki ön işleme ile canlıdaki ön işlemenin farklı olması.** Eğitimde resimleri ortalayıp canlıda ortalamazsan, ya da eğitimde 0-1 arası, canlıda 0-255 arası verirsen, model saçmalar ve sen nedenini günlerce ararsın.

Çözüm: **tek bir fonksiyon**, iki yerde de aynısı.

```python
def on_isle(resim):        # cizimler.py: hem egitim.py hem tahmin_uygulamasi.py bunu kullanır
    # gri ton → gerekirse ters çevir → çizimin etrafını kırp → kareye tamamla → 28×28 → 0-1
```

Böylece tuvalin köşesine minicik çizsen de, ortasına kocaman çizsen de model **aynı** şeyi görür. Uygulamada "Modelin gördüğü (28×28)" kutusu, tam olarak modele giden resmi gösterir: bir şeyler ters giderse ilk bakacağın yer orası! 🔍

---

## 🧠 2. Model: Dünya 13'ün Karanlık Odası

```python
class CizimCNN(nn.Module):
    # 3 blok: [Conv → BatchNorm → ReLU] × 2 → MaxPool       28 → 14 → 7 → 3
    # sonra: Flatten → Dropout → Linear(128) → Dropout → Linear(9)
```

Kaydederken sadece ağırlıkları değil, **kimlik kartını** da yazıyoruz ([Dünya 19](../19-deploy/)):

```python
torch.save({"agirliklar": model.state_dict(), "siniflar": SINIFLAR, "surum": "1.0.0",
            "metrikler": {...}, "karisiklik": [...], "ayarlar": {...}}, "modeller/cizim_cnn.pt")
```

Her eğitim [Dünya 18](../18-deney-takibi/)'in deney defterine de yazılıyor (`deneyler/` klasörü).

---

## 🏋️ 3. Eğitim ve Dürüst Ölçüm

```bash
python egitim.py            # ~1,5 dakika (CPU)
```

```
🖍️ 9000 eğitim, 1800 sentetik test çizimi hazır (12 sn)
   epok  1/6: kayıp 0.618 | sentetik test %100.0
   ...
🪤 Sentetik testte başarı çok yüksek olabilir ama asıl sınav İNSAN çizimleri!
```

%100! Bitti mi? **Hayır.** 🙅

> 🤖 **Pito diyor ki:** Sentetik testte %100 almak, kendi yazdığın sınavdan 100 almak gibi. Soruları da sen yazdın, cevapları da sen biliyordun. Gerçek dünya senin bilgisayarının çizdiği kadar düzgün değil: insanlar kalbi yamuk çizer, yıldızı beş ayrı çizgiyle yapar, evin bacasını da ekler... Modelin gerçek notu, **gerçek insanların** çizimlerinde belli olur.

İşte bu yüzden uygulamada bir **geri bildirim döngüsü** var:

1. 👤 Kullanıcı çizer, 🤖 model tahmin eder
2. ❌ Yanlışsa kullanıcı doğrusunu seçer: 📮 "Doğrusu: kalp"
3. 📁 Çizim `toplanan/kalp/` klasörüne kaydedilir
4. 🏋️ `python egitim.py` bu çizimleri de kullanarak yeniden eğitir
5. 📈 Modelin **gerçek** çizimlerdeki başarısı ölçülür, sonra başa dön 🔁

Toplanan çizimler olduğunda `egitim.py` onları otomatik bulur: **dörtte birini teste** ayırır (gerçek başarıyı ölçmek için), gerisini eğitime katar:

```
🙋 40 gerçek çizim bulundu: 30 tanesi eğitime (6× çoğaltılarak), 10 tanesi teste
   epok  3/3: kayıp 0.299 | sentetik test %100.0 | GERÇEK çizimlerde %100.0
```

Büyük şirketlerdeki **veri çarkı** (data flywheel) tam olarak budur: ürün kullanıldıkça veri toplanır, veri arttıkça model iyileşir, model iyileştikçe ürün daha çok kullanılır. 🎡

---

## 🏪 4. Dükkân: Tuval + API

```bash
uvicorn tahmin_uygulamasi:app --reload           # → http://127.0.0.1:8000
```

| Uç | Ne yapar? |
|---|---|
| `GET /` | Çizim sayfası (tuval, tahmin çubukları, modelin gördüğü resim, geri bildirim) |
| `POST /tahmin` | `{"resim": "data:image/png;base64,..."}` → en olası 3 şekil + 28×28 ön izleme |
| `POST /geri-bildirim` | `{"resim": ..., "dogru_sinif": "kalp"}` → `toplanan/` klasörüne kaydeder |
| `GET /siniflar`, `GET /saglik` | Tanınan şekiller, uygulamanın durumu |

Tarayıcıdaki tuval, çizimi **PNG** olarak kodlayıp (base64) gönderir. Sunucu onu çözer, **aynı** `on_isle` fonksiyonundan geçirir, modele verir.

> 🪤 **Pito'nun Tuzağı:** İnternetten gelen her şey **şüphelidir**. Bizim uygulama bozuk base64'ü, resim olmayan dosyaları, çok büyük dosyaları, boş tuvali ve bilinmeyen sınıf adlarını **reddediyor** (hepsinin testi var). Bir modeli dünyaya açmak, kapıyı açık bırakmak değildir. 🚪🔒

---

## ✅ 5. Testler

```bash
pytest -q                 # 18 test, ~25 sn (test için küçük bir model eğitir)
```

Testlerin en ilginci: `test_tuval_cizimlerini_tanir`. Model, eğitimde **hiç görmediği** tarzda çizimlerle sınanıyor: PIL'in mükemmel geometrik şekilleri, kalın kalemle, tarayıcı tuvali gibi 280×280. Bu, "model sadece kendi üreticimin tarzını mı ezberledi?" sorusunun küçük bir cevabı.

---

## 🎒 Mezuniyet Çantası

```
✏️ Veri yoksa: hazır veri seti → sentetik veri → kullanıcıdan toplama (hepsini birleştir)
🎯 Ön işleme: TEK fonksiyon, eğitimde ve canlıda aynı
📏 Test seti: modelin hiç görmediği, gerçek hayata en yakın veri
🪪 Kaydet: ağırlıklar + sınıflar + sürüm + metrikler
📓 Her eğitimi deftere yaz
🏪 API: doğrula, reddet, kaydet, test et
🔄 Döngü: kullanıcı geri bildirimi → yeniden eğit → gerçek başarıyı ölç
```

## 🏋️ Sıra Sende (Mezuniyet Ödevleri)

1. ⭐ Uygulamayı aç, 9 şeklin hepsini **kendi elinle** çiz. Hangilerini yanlış biliyor? "Modelin gördüğü" kutusuna bak: neden yanılmış olabilir?
2. ⭐ Ailene, arkadaşlarına çizdir. Her yanlışı "Doğrusunu söyle" ile kaydet. 50 çizim toplayınca `python egitim.py` çalıştır: "GERÇEK çizimlerde" başarı ne?
3. ⭐⭐ Yeni bir sınıf ekle: 🌙 **ay**, 🐟 **balık**, ☁️ **bulut**... (`cizimler.py`'de `SINIFLAR`, `EMOJILER` ve `sekil_tarifi`). Yeniden eğit.
4. ⭐⭐ Modelin emin olmadığı durumları ele al: en yüksek olasılık %40'ın altındaysa "Bunu tanıyamadım 🤷" desin.
5. ⭐⭐⭐ Google'ın açık **Quick, Draw!** veri setinden (sınıf başına binlerce gerçek insan çizimi) birkaç sınıf indir, sentetik veriyle karşılaştır: hangisiyle eğitilen model gerçek çizimlerde daha iyi?
6. ⭐⭐⭐ Uygulamayı Docker ile paketleyip bir bulut servisine yükle ([Dünya 19](../19-deploy/)). Linki paylaş, dünyanın her yerinden çizim topla! 🌍

```bash
docker build -t cizim-tahmin .
docker run -p 8000:8000 cizim-tahmin
```

---

## 🧭 Mezuniyetten Sonra: Nereye?

Tebrikler! 🎉 Artık bir AI mühendisinin günlük işinin **tamamına** dokundun: veri, model, eğitim, ölçüm, deney takibi, servis, test, izleme. Buradan sonra yol ayrılıyor:

| Yön | Ne öğrenmeli? | Başlangıç noktası |
|---|---|---|
| 🗣️ **LLM uygulamaları** | Prompt mühendisliği, RAG, vektör veritabanları, ajanlar, değerlendirme | Bir LLM API'si ile kendi belgelerinden cevap veren bir asistan yap |
| 👁️ **Bilgisayarlı görü** | Nesne tespiti (YOLO), segmentasyon, takip | Kendi fotoğraflarınla bir nesne tespit modeli eğit |
| ⚙️ **MLOps** | MLflow, Docker, Kubernetes, CI/CD, izleme | Bu projeye GitHub Actions ile otomatik test ve deploy ekle |
| 🔬 **Araştırma** | Makale okuma, matematik derinliği, yeni mimariler | Bir makaleyi seç ve sıfırdan kodla ("Attention Is All You Need" iyi bir başlangıç) |
| 🏆 **Yarışmalar** | Kaggle: gerçek veri, gerçek rakipler | Bir "Getting Started" yarışmasına katıl, başkalarının çözümlerini oku |

> 🤖 **Pito diyor ki:** Son tavsiyem: **yap ve paylaş.** İş görüşmelerinde "şu kursu bitirdim"den çok daha güçlü olan şey "şunu yaptım, işte linki" demektir. Bu repodaki her proje bir başlangıç noktası. Birini al, büyüt, kendi verinle çalıştır, GitHub'a koy, README'sini güzel yaz. Bir gün birisi senin repondan öğrenecek. 🌱
>
> Yolun açık olsun! 🚀

```
          ___________
         /___________\
        .------+------.
        |  ^       ^  |      Mezuniyetin kutlu olsun!
        |      ^      |      Yolun açık olsun.
        |  '-------'  |      -- Pito
        '------+------'
          .----+----.
        --|  A  I   |--
          '-+-----+-'
            |     |
           _|     |_
```

---

**⬅️ Başa dön:** [🗺️ Ana sayfa](../README.md)
