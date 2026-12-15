# 💃 Dünya 16: Düğün Salonu
### Attention ve Transformer: Modern Yapay Zekânın Kalbi

> 🧠 **Akılda Kalsın:** Kalabalık bir düğün salonunda herkes aynı anda konuşuyor. Sen her an **kime kulak vereceğini** seçersin: adın geçince dönersin, konuyla ilgili olanı dinlersin, alakasız sohbetleri duymazdan gelirsin. **Attention** tam olarak budur: her kelime, cümledeki **diğer bütün kelimelere** bakar ve hangilerinin kendisi için önemli olduğuna karar verir.

---

## 🎬 Sahne

Pito, kuzeninin düğününde. 300 kişi, müzik, kahkahalar... Masada teyzesi bir şey anlatıyor:

> 👵 **Teyze:** ...ve Ayşe'nin oğlu, hani Almanya'dan gelen, geçen yaz bizim köydeki düğünde tanıştığı kızla nişanlanmış. **O** da öğretmenmiş.
>
> 🤖 **Pito:** "O" kim? Ayşe mi, oğlu mu, kız mı? 🤔
>
> *(Pito'nun beyni bir anda cümleye geri dönüp her kelimeye bakıyor: "Ayşe"... "oğlu"... "kız"... "nişanlanmış"... "öğretmen" bir meslek, "o" en son bahsedilen kişiye, yani **kıza** ait olmalı.)*
>
> 🤖 **Pito:** Ha, kız öğretmenmiş! 💡

[Dünya 15](../15-nlp-ve-rnn/)'teki LSTM bu cümleyi **kulaktan kulağa** okuyordu: "Ayşe" bilgisi 15 kelime boyunca fısıldana fısıldana "o"ya ulaşana kadar bozuluyordu. Attention ise "o" kelimesine geldiğinde **doğrudan geri dönüp** bütün kelimelere bakar. Mesafe önemli değil!

---

## 🔍 Attention: Kime Kulak Vereceğim?

Her kelime üç rol oynar. Düğün salonu dilinde:

| Rol | Sembol | Düğündeki karşılığı |
|---|---|---|
| **Sorgu** (Query) | Q | "Ben şu an **ne arıyorum?**" (Pito: "o" kim?) |
| **Anahtar** (Key) | K | "Ben **neyim**, kimim?" (her misafirin yaka kartı) |
| **Değer** (Value) | V | "Bana kulak verirsen **sana ne söylerim?**" (misafirin anlattığı) |

```
   1. Benim sorgum, herkesin anahtarıyla ne kadar uyumlu?   →  skor = Q · K   (nokta çarpımı = benzerlik!)
   2. Skorları olasılığa çevir                                →  ağırlık = softmax(skor)
   3. Herkesin söylediğini, ağırlığına göre karıştır           →  çıktı = Σ ağırlık × V
```

```
   "o" kelimesinin attention'ı:

    Ayşe'nin   oğlu   ...   kızla   nişanlanmış   o    da   öğretmenmiş
      ▂          ▃            █▇        ▃          ▂    ▁       ▅
     %5        %10           %55       %10        %5   %2     %13
                              ↑
                  "o" en çok "kız"a kulak verdi
```

Formülün tamamı (ünlü **"Attention Is All You Need"** makalesinden, 2017):

```
   Attention(Q, K, V) = softmax( Q·Kᵀ / √d ) · V
```

`√d`'ye bölmek sadece sayıların çok büyüyüp softmax'ı "tek kişiye kilitlenmekten" korumak için.

```python
def attention(Q, K, V):
    skor = Q @ K.transpose(-2, -1) / Q.shape[-1] ** 0.5     # herkes herkese ne kadar uyumlu?
    agirlik = torch.softmax(skor, dim=-1)                    # her satır toplamı 1
    return agirlik @ V                                       # dinlediklerinin karışımı
```

Q, K ve V nereden geliyor? Her kelimenin embedding'ini üç farklı **öğrenilen** matrisle çarparak:

```python
Q = x @ W_q;   K = x @ W_k;   V = x @ W_v
```

Model neyi sorgulayacağını, kendini nasıl tanıtacağını ve ne aktaracağını **kendisi öğrenir.**

> 🤖 **Pito diyor ki:** Attention'ın en güzel tarafı **paralel** olması. LSTM kelimeleri sırayla okumak zorundaydı (bir öncekini bitirmeden sonrakine geçemez). Attention'da bütün kelimeler **aynı anda** birbirine bakar, yani bir dev matris çarpımı. GPU'lar tam olarak bunda çok iyi. Transformer'ın kısa sürede her şeyi ele geçirmesinin sırrı bu! 🚀

---

## 🎭 Çok Başlı Attention: Farklı Kulaklar

Düğünde aynı anda birkaç şeye dikkat edebilirsin: bir kulağın kim kiminle konuşuyor, bir kulağın müzikte, bir gözün çocuklarda...

**Multi-head attention** = birden fazla attention'ı **paralel** çalıştırmak. Her "kafa" farklı bir ilişki türüne odaklanmayı öğrenir:
- 🗣️ Kafa 1: "Bu zamir kimi işaret ediyor?"
- 📐 Kafa 2: "Bu sıfat hangi ismi niteliyor?"
- ⏪ Kafa 3: "Bir önceki kelime neydi?"

```python
nn.MultiheadAttention(embed_dim=128, num_heads=4)      # 4 kafa, her biri 32 boyutlu
```

---

## 📍 Konum Bilgisi

Attention'da herkes herkese aynı anda baktığı için **sıra bilgisi kayboldu!** "Köpek adamı ısırdı" ile "adam köpeği ısırdı" aynı görünür. 🐕

Çözüm: Her kelimenin embedding'ine bir **konum embedding'i** eklemek:

```python
x = kelime_gommesi(tokenlar) + konum_gommesi(torch.arange(uzunluk))
```

Masadaki yaka kartına bir de **koltuk numarası** yazmak gibi.

---

## 🧱 Transformer Bloğu

Transformer, aynı bloğun üst üste dizilmesinden oluşur:

```
          ┌──────────────────────────────┐
          │      Girdi (embedding + konum)│
          └──────────────┬───────────────┘
                         │
       ┌─────────────────┼─────────────────┐
       │        ┌────────▼────────┐        │
       │        │   LayerNorm     │        │
       │        │ Multi-Head Attn │  "kime kulak vereyim?" (kelimeler arası iletişim)
       │        └────────┬────────┘        │
       │   ┌─────────────⊕ ← kısayol (residual)
       │   │    ┌────────▼────────┐        │
       │   │    │   LayerNorm     │        │
       │   │    │  Feed-Forward   │  "duyduklarımı düşüneyim" (her kelime kendi içinde)
       │   │    └────────┬────────┘        │
       │   └─────────────⊕ ← kısayol       │
       │        × N blok (GPT-3'te 96!)    │
       └─────────────────┼─────────────────┘
                         ▼
                 Sonraki kelime olasılıkları
```

- **Attention:** Kelimeler birbiriyle konuşur (iletişim)
- **Feed-forward:** Her kelime duyduklarını kendi içinde işler (düşünme)
- **Residual (kısayol):** Girdiyi çıktıya ekler: bilgi kaybolmaz, derin ağlar eğitilebilir ([Dünya 13](../13-cnn/)'teki ResNet'in fikri!)
- **LayerNorm:** Değerleri dengede tutar ([Dünya 12](../12-egitim-sanati/)'deki BatchNorm'un kuzeni)

---

## ✍️ GPT: Sonraki Kelimeyi Tahmin Et

GPT'nin (**G**enerative **P**re-trained **T**ransformer) bütün eğitimi tek bir oyundur: **"Sıradaki token ne?"**

```
   Girdi:   "Pito sabah erkenden"
   Hedef:   "ito sabah erkenden k"     ← her pozisyonda bir sonraki karakter
```

Milyarlarca cümlede bu oyunu oynayan bir model, sonunda dilbilgisini, gerçekleri, hatta akıl yürütmeyi öğrenir. Çünkü sonraki kelimeyi iyi tahmin etmek için **anlamak** gerekir.

### 🙈 Maske: Geleceğe Bakmak Yasak!

Eğitimde bütün cümle aynı anda verilir. Ama "erkenden"den sonraki kelimeyi tahmin ederken model "kalktı"yı **göremez** olmalı. Yoksa kopya çeker!

```
                  Pito  sabah  erkenden  kalktı
   Pito         [  ✅    🚫      🚫       🚫  ]
   sabah        [  ✅    ✅      🚫       🚫  ]     🚫 = attention skoru -∞
   erkenden     [  ✅    ✅      ✅       🚫  ]        (softmax'tan sonra 0)
   kalktı       [  ✅    ✅      ✅       ✅  ]
```

```python
maske = torch.tril(torch.ones(T, T))                     # alt üçgen
skor = skor.masked_fill(maske == 0, float("-inf"))
```

### 🎲 Metin Üretmek

Eğitilen model bir olasılık dağılımı verir. Sonraki tokenı bu dağılımdan **seçeriz**, ekleriz, tekrarlarız:

```python
for _ in range(100):
    olasiliklar = softmax(model(metin)[-1] / sicaklik)
    sonraki = torch.multinomial(olasiliklar, 1)          # olasılığa göre zar at
    metin = torch.cat([metin, sonraki])
```

**Sıcaklık (temperature):**
- 🧊 Düşük (0.3): Hep en olası tokenı seçer → tutarlı ama sıkıcı, tekrarlayan
- 🔥 Yüksek (1.5): Az olası tokenlara da şans verir → yaratıcı ama saçmalayabilir

> 🤖 **Pito diyor ki:** Bugün her gün konuştuğumuz dev sohbet botlarının hepsinin temelinde bu dünyada yazacağımız şey var: maskeli, çok başlı attention'lı, üst üste dizilmiş Transformer blokları, "sonraki token ne?" oyunuyla eğitilmiş. Farkları: **milyarlarca** parametre, **trilyonlarca** token veri ve sonradan yapılan **talimat eğitimi** (insan geri bildirimiyle). Ama mimari özünde aynı. Bu dünyayı bitirdiğinde dev dil modellerinin nasıl çalıştığını **gerçekten** anlamış olacaksın. 🎉

---

## 🗺️ Transformer Ailesi

| Model | Mimari | İyi olduğu iş |
|---|---|---|
| **BERT** | Sadece encoder (iki yöne bakar) | Anlamak: sınıflandırma, soru-cevap, arama |
| **GPT** | Sadece decoder (maskeli, sadece geçmişe bakar) | Üretmek: metin yazma, sohbet |
| **T5, BART** | Encoder + decoder | Dönüştürmek: çeviri, özetleme |
| **ViT** | Resmi yamalara bölüp kelime gibi işler | Görüntü sınıflandırma |
| **Whisper** | Encoder-decoder | Konuşmayı yazıya çevirme |

---

## 🎒 Çantana Koy

```python
Attention(Q, K, V) = softmax(Q @ K.T / √d) @ V
Q = "ne arıyorum"  K = "neyim"  V = "ne söylerim"   (hepsi x @ W ile öğrenilir)
Multi-head = farklı ilişkilere bakan paralel kulaklar
Konum embedding'i şart (attention sırayı bilmez)
Blok: x + Attn(LN(x)) → x + FFN(LN(x))     × N
GPT: sonraki token tahmini + nedensel maske (torch.tril → -inf)
Üretim: softmax(logit / sıcaklık) → multinomial → ekle → tekrarla
Paralel = hızlı. Uzak kelimeler doğrudan bağlanır = uzun hafıza.
```

## 🏋️ Sıra Sende

1. ⭐ `ornekler.py`'deki küçük attention örneğinde sorgu vektörünü değiştir. Ağırlıklar hangi kelimeye kayıyor?
2. ⭐ Projede `sicaklik` değerini 0.2, 0.8, 1.5 yap. Üretilen metinler nasıl değişiyor?
3. ⭐⭐ Projede nedensel maskeyi kaldır. Eğitim kaybı ne oluyor? Üretilen metin? Neden? (İpucu: kopya!)
4. ⭐⭐ Konum embedding'ini kaldır. Model ne kadar kötüleşiyor?
5. ⭐⭐⭐ Projedeki derlem yerine kendi metnini kullan (public domain bir Türkçe kitap, kendi yazıların, sevdiğin bir yazarın eserinden **izin verilen** bir metin...). Ne kadar büyük olursa model o kadar iyi öğrenir.

## 🛠️ Dünyanın Projesi: Sıfırdan Mini GPT 🤖✍️

[`proje_mini_gpt.py`](proje_mini_gpt.py): Hiçbir hazır Transformer kütüphanesi kullanmadan, **her parçasını kendimiz yazarak** karakter seviyesinde küçük bir GPT kuruyoruz:
- 🔤 Karakter tokenizer'ı
- 🎭 Nedensel maskeli çok başlı attention (sıfırdan)
- 🧱 Transformer blokları (LayerNorm, residual, feed-forward)
- 🏋️ "Sonraki karakter" oyunuyla eğitim
- ✍️ Farklı sıcaklıklarla metin üretme
- 👀 **Attention haritası:** model bir sonraki harfi tahmin ederken hangi harflere bakıyor?
- 🔎 **Ezber dedektörü:** Üretilen metin derlemden kopya mı, yoksa model kendi cümlelerini mi kuruyor?

> 🪤 **Pito'nun Tuzağı:** Küçük bir metinle büyük bir model eğitirsen model **ezberler**. Eğitim kaybı 0'a iner, doğrulama kaybı ise yükselir ([Dünya 9](../09-model-degerlendirme/)'daki ezberci öğrenci!). Bu projede ikisini yan yana göreceksin: erken durdurulmuş model derlemde hiç geçmeyen (hatalı ama özgün) cümleler kurar, `--ezberci` modeli ise derlemi neredeyse **kelimesi kelimesine** geri okur. Hangisi "daha iyi yazıyor" gibi görünüyor? Hangisi gerçekten öğrenmiş?

Eğitim metni, Pito'nun maceralarını anlatan [`derlem.txt`](derlem.txt) (bu repo için yazılmış özgün bir metin).

```bash
python proje_mini_gpt.py              # → ciktilar/mini_gpt.png, ciktilar/mini_gpt.pt  (CPU'da ~1,5 dakika)
python proje_mini_gpt.py --ezberci    # erken durdurma yok: ezberleyen modelin metinlerini gör
```

---

**➡️ Sonraki Dünya:** [🧵 Terzi Dükkânı](../17-hazir-modeller-fine-tuning/). Milyarlarca token ile eğitilmiş hazır modelleri kendi işimize uyarlıyoruz.
