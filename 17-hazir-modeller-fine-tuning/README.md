# 🧵 Dünya 17: Terzi Dükkânı
### Hazır Modeller, Hugging Face ve Fine-Tuning

> 🧠 **Akılda Kalsın:** Düğüne gideceksin. Sıfırdan takım elbise diktirmek haftalar sürer ve servet tutar. Bunun yerine **hazır bir ceket** alıp terziye götürürsün: biraz kol kısaltma, biraz bel daraltma... İki günde tam sana göre olur. **Fine-tuning** budur: milyonlarca dolarla eğitilmiş hazır bir modeli alıp **senin işine göre** biraz "tadilat" yapmak.

---

## 🎬 Sahne

Pito, Kadıköy'deki terzi Ali Usta'nın dükkânında.

> 🤖 **Pito:** Ali Usta, bir restoran zinciri için yorumları okuyup "memnun mu, değil mi" diyen bir yapay zekâ lazım. [Dünya 15](../15-nlp-ve-rnn/)'te LSTM'i sıfırdan eğittim ama 20 bin etiketli yorumum vardı. Şimdi elimde sadece **200 tane** var. 😟
>
> 🧵 **Ali Usta:** Evladım, sen her müşteri için koyunu kırkıp yünü eğirip kumaşı dokuyup mu ceket dikiyorsun? Hazırı al! Birileri zaten Türkçeyi okumayı **milyarlarca kelimeyle** öğrenmiş bir model yapmış. Sen sadece **yorum okumayı** öğretirsin.
>
> 🤖 **Pito:** Hangi kısmını değiştireceğim peki?
>
> 🧵 **Ali Usta:** Onun üç yolu var. Bir paça kısaltmak var, bir de ceketi söküp baştan dikmek var. Bir de akıllı tadilat var... Anlatayım.

---

## 🏭 Ön Eğitim + İnce Ayar: İki Aşamalı Fabrika

```
   1. ÖN EĞİTİM (pre-training)                         2. İNCE AYAR (fine-tuning)
   ─────────────────────────                           ─────────────────────────
   Kim yapar: Büyük şirketler, üniversiteler           Kim yapar: SEN
   Veri: Milyarlarca kelime, ETİKETSİZ                 Veri: Yüzlerce / binlerce örnek, ETİKETLİ
   Görev: "Boşluğu doldur" (BERT)                      Görev: Senin işin (duygu, spam, kategori...)
          "Sonraki kelime?" (GPT)
   Süre: Haftalar, yüzlerce GPU                        Süre: Dakikalar, tek GPU (hatta CPU)
   Maliyet: Milyonlarca dolar                          Maliyet: Neredeyse bedava
   Çıktı: Dili "anlayan" bir model  ──────────────▶    Çıktı: Senin işini yapan bir model
```

BERT'in ön eğitim oyunu **"boşluğu doldur"**dur:

```
   "Garson çok [MASK] davrandı, bir daha geleceğim."    →   kibar / nazik / ilgili
```

Milyarlarca cümlede bu oyunu oynayan model, "kibar" ile "nazik"in yakın, "bir daha geleceğim"in iyi bir şey olduğunu **kendiliğinden** öğrenir. Biz ona bu yüzden 200 örnekle duygu analizi öğretebiliyoruz: o zaten dili biliyor, sadece **soruyu** öğreniyor.

> 🤖 **Pito diyor ki:** [Dünya 14](../14-transfer-learning/)'te resimler için yaptığımız transfer learning'in metin versiyonu! Orada ImageNet'te eğitilmiş ResNet'i kumaş desenlerine uyarlamıştık. Burada internette eğitilmiş BERT'i restoran yorumlarına uyarlıyoruz. Fikir aynı: **başkasının emeğinin omzuna bas.** 🏔️

---

## 🤗 Hugging Face: Modellerin Kapalıçarşısı

[Hugging Face](https://huggingface.co/models), yüz binlerce hazır modelin paylaşıldığı devasa bir çarşı. `transformers` kütüphanesi ile hepsi aynı üç satırla kullanılır:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")          # Türkçe BERT
model = AutoModelForSequenceClassification.from_pretrained("dbmdz/bert-base-turkish-cased", num_labels=2)
```

`Auto...` sınıfları modelin türünü kendisi anlar. BERT, RoBERTa, DistilBERT... Değiştirmen gereken tek şey **isim**.

### 🚀 En kısa yol: pipeline

Eğer biri zaten senin işin için ince ayar yapmışsa, tek satır yeter:

```python
from transformers import pipeline

duygu = pipeline("sentiment-analysis", model="savasy/bert-base-turkish-sentiment-cased")
duygu("Yemekler harikaydı ama servis çok yavaştı.")
# [{'label': 'positive', 'score': 0.87}]      (örnek çıktı)

ozet = pipeline("summarization")              # özetleme
ceviri = pipeline("translation", model="Helsinki-NLP/opus-mt-tr-en")    # çeviri
soru = pipeline("question-answering")         # metinden cevap bulma
```

> 🪤 **Pito'nun Tuzağı:** Hazır bir duygu modeli **film** yorumlarıyla eğitildiyse, senin **restoran** yorumlarında şaşırabilir ("soğuk" bir film ile "soğuk" bir çorba aynı şey değil!). Önce **kendi verinde test et**, yetmiyorsa ince ayar yap. Ayrıca her modelin **lisansına** bak: bazıları ticari kullanıma kapalı.

---

## ✂️ Tokenizer: Kelimeleri Parçalara Ayırmak

Türkçe **eklemeli** bir dil: ev, evler, evlerimiz, evlerimizden, evlerimizdekiler... Her birini sözlüğe koyamayız. Çözüm: kelimeleri sık geçen **parçalara** bölmek.

```
   "porsiyonlar doyurucuydu evlerimizden"
       ↓  WordPiece (BERT), temsili bir bölme
   ['porsiyonlar', 'doyurucu', '##ydu', 'evlerimiz', '##den']
                                ↑                       ↑
                     "##" = önceki parçaya yapışık
```

Bu sayede model **hiç görmediği** kelimeleri bile tanıdık parçalarla okuyabilir.

```python
tok("Garson kibardı", padding=True, truncation=True, return_tensors="pt")
# input_ids:      [2, 13450, 2384, 1022, 3]          ← [CLS] garson kibar ##dı [SEP]   (sayılar temsili)
# attention_mask: [1,     1,    1,    1, 1]          ← 1 = gerçek token, 0 = dolgu ([PAD])
```

> 🪤 **Pito'nun Tuzağı:** Model ve tokenizer **hep birlikte** gelir. Türkçe BERT'i İngilizce tokenizer'la kullanırsan model anlamsız token numaraları görür. İkisini de **aynı isimle** yükle.

---

## 🪡 Üç Dikiş Tekniği

| Teknik | Ne eğitilir? | Terzi dilinde | Ne zaman? |
|---|---|---|---|
| 🧊 **Sadece kafa** (feature extraction) | Sadece en üstteki küçük sınıflandırıcı | Paça kısaltmak | Çok az veri, çok az zaman |
| 🔥 **Tam ince ayar** (full fine-tuning) | Bütün ağırlıklar | Ceketi söküp yeniden dikmek | Yeterli veri ve GPU varsa en iyi sonuç |
| 🩹 **LoRA** | Attention katmanlarına eklenen küçük "yamalar" | Akıllı tadilat: kumaşa dokunmadan ek parça | Dev modeller (LLM), az GPU belleği |

### 🩹 LoRA: Küçük Yama, Büyük Etki

Bir LLM'de tek bir attention katmanı 4096×4096 = **16 milyon** sayı. Hepsini güncellemek yerine LoRA, yanına iki **ince** matris ekler:

```
   Normal:   y = W · x                          W: 4096 × 4096  (donuk, dokunma!)
   LoRA:     y = W · x  +  B · A · x            A: 8 × 4096,  B: 4096 × 8   (sadece bunlar eğitilir)
                           └──┬──┘
                    16 milyon yerine 65 bin sayı (%0.4)
```

```python
class LoRALinear(nn.Module):
    def __init__(self, katman, r=8, alfa=16):
        super().__init__()
        self.katman = katman                                    # orijinal, donuk
        self.A = nn.Parameter(torch.randn(r, katman.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(katman.out_features, r))   # sıfırla başlar
        self.olcek = alfa / r

    def forward(self, x):
        return self.katman(x) + (x @ self.A.T @ self.B.T) * self.olcek
```

`B` sıfırla başladığı için eğitimin başında model **hiç değişmemiş** olur; yama yavaş yavaş "dikilir". Gerçek projelerde bunu elle yazmak yerine [`peft`](https://huggingface.co/docs/peft) kütüphanesini kullanırsın:

```python
from peft import LoraConfig, get_peft_model
model = get_peft_model(model, LoraConfig(r=8, target_modules=["query", "value"]))
```

> 🤖 **Pito diyor ki:** LoRA sayesinde 7 milyar parametreli bir dil modelini tek bir oyuncu ekran kartında ince ayar yapabiliyorsun. Bir de güzel bir bonusu var: her iş için sadece **küçük yamayı** saklarsın (birkaç MB). Aynı ana modele "hukuk yaması", "tıp yaması", "müşteri hizmetleri yaması" takıp çıkarabilirsin. 🧥🔄

---

## 🦙 Peki ya Büyük Dil Modelleri (LLM)?

Büyük dil modelleriyle (LLM) çalışmanın üç yolu var. **Ucuzdan pahalıya** sırayla dene:

| Yol | Ne yaparsın? | Ne zaman yeter? |
|---|---|---|
| 1️⃣ **Prompt mühendisliği** | Modele iyi bir talimat ve birkaç örnek yazarsın | Çoğu iş için! Önce hep bunu dene |
| 2️⃣ **RAG** (Retrieval-Augmented Generation) | Soruyla ilgili belgeleri bulup modele "şuna bakarak cevapla" dersin | Model senin şirketinin belgelerini / güncel bilgiyi bilmiyorsa |
| 3️⃣ **İnce ayar** (genelde LoRA ile) | Kendi örneklerinle modeli eğitirsin | Belli bir **üslup**, **format** ya da çok özel bir görev gerekiyorsa |

> 🪤 **Pito'nun Tuzağı:** Yeni başlayanların en sık hatası: "Modele bilgi öğretmek için ince ayar yapayım." Bilgi eklemek için genelde **RAG** daha iyidir (güncellemesi kolay, kaynağını gösterebilir, uydurmayı azaltır). İnce ayar daha çok **davranış** öğretir: nasıl cevap vereceğini, hangi formatta yazacağını.

---

## 🎒 Çantana Koy

```python
# Hazır model + tokenizer (her zaman ikisi birlikte)
tok = AutoTokenizer.from_pretrained(isim)
model = AutoModelForSequenceClassification.from_pretrained(isim, num_labels=2)

# Kodla → modele ver
girdi = tok(metinler, padding=True, truncation=True, max_length=128, return_tensors="pt")
cikti = model(**girdi, labels=etiketler)       # cikti.loss, cikti.logits

# Kaydet / yükle
model.save_pretrained("modeller/benim-modelim"); tok.save_pretrained("modeller/benim-modelim")

# Dondurmak
for p in model.base_model.parameters(): p.requires_grad = False

# İnce ayar öğrenme oranı: ÇOK küçük (2e-5 ile 5e-5 arası). Büyük lr = ön eğitimi silip atar!
# Önce: hazır pipeline → prompt → RAG → ince ayar
```

## 🏋️ Sıra Sende

1. ⭐ `ornekler.py`'de tokenizer'ın sözlük boyutunu değiştir. Kendi adını ve memleketini nasıl parçalıyor?
2. ⭐ Projeyi `--etiket 50` ve `--etiket 1000` ile çalıştır. Hazır model az veriyle ne kadar iyi?
3. ⭐⭐ Projede `tam` stratejisinin öğrenme oranını `3e-5`'ten `1e-3`'e çıkar. Ne oluyor? (İpucu: "felaket unutma", *catastrophic forgetting*)
4. ⭐⭐ [Dünya 15](../15-nlp-ve-rnn/)'teki LSTM'i bu projedeki 200 yorumla eğit. Hazır BERT'le karşılaştır.
5. ⭐⭐⭐ Hugging Face'te Türkçe bir **haber kategorisi** veri seti bul ve projeyi üç sınıflı (veya daha fazla) bir probleme uyarla.

## 🛠️ Dünyanın Projesi: Üç Dikiş Yarışması 🏆

[`proje_terzi.py`](proje_terzi.py): Türkçe BERT'i ([dbmdz/bert-base-turkish-cased](https://huggingface.co/dbmdz/bert-base-turkish-cased)) sadece **200 etiketli** restoran yorumuyla ([`yorumlar.py`](yorumlar.py) üretir) duygu analizine uyarlıyor ve üç tekniği yarıştırıyor:
- 🧊 Sadece kafa, 🩹 LoRA (kütüphanesiz, elle yazılmış), 🔥 Tam ince ayar
- Her biri için: eğitilen parametre sayısı, süre, epok epok test doğruluğu
- Grafik + kaydedilen model + yeni yorumlara tahmin

```bash
python proje_terzi.py                     # ilk çalıştırmada modeli indirir (~450 MB), CPU'da 5-10 dakika
python proje_terzi.py --strateji lora
python proje_terzi.py --tahmin "çorba soğuktu ama tatlılar nefisti"
python proje_terzi.py --cevrimdisi        # internet yoksa: minik RASTGELE modelle kodun çalıştığını test eder
```

> 🤖 **Pito diyor ki:** Sonuçlara bakarken şunu düşün: hangi teknik **en yüksek doğruluğu** verdi, hangisi **en ucuza** geldi? Gerçek hayatta en iyi model her zaman en doğru olan değil, **işi yeterince iyi yapan en ucuz** olandır. 💰

---

**➡️ Sonraki Dünya:** [🔬 Laboratuvar Defteri](../18-deney-takibi/). Onlarca deney yaptın; hangisinde ne denediğini hatırlıyor musun? 😅
