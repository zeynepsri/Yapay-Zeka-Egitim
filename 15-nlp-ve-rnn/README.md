# 👂 Dünya 15: Kulaktan Kulağa
### Doğal Dil İşleme: Tokenizasyon, Kelime Vektörleri (Embedding) ve RNN/LSTM

> 🧠 **Akılda Kalsın:** Kelimeler bir **haritadaki şehirler** gibidir: anlamca yakın kelimeler haritada komşudur. Ve bir cümleyi anlamak için kelimeleri **sırayla**, akılda tutarak okursun, tıpkı kulaktan kulağa oyununda mesajın elden ele aktarılması gibi.

---

## 🎬 Sahne

Pito, Kadıköy'de bir restoranın sosyal medya hesabını yönetiyor. Her gün yüzlerce yorum geliyor.

> 🤖 **Pito:** [Dünya 06](../06-siniflandirma/)'daki kelime torbası modelimle yorumları "olumlu" ve "olumsuz" diye ayırıyorum! 😎
>
> 📱 Yorum: *"Yemekler hiç güzel değildi."*
> 🤖 **Model:** "güzel" kelimesi var → **OLUMLU** ✅
>
> 📱 Yorum: *"Servis yavaştı ama yemekler harikaydı."*
> 🤖 **Model:** "yavaş" var, "harika" var → 50/50 🤷
>
> 👩‍🍳 **Restoran sahibi Melek Hanım:** Pito, senin model kelimeleri bir torbaya atıp karıştırıyor. "Güzel değil" ile "değil güzel" arasındaki farkı bilmiyor. **Sıra** önemli!

---

## ✂️ Adım 1: Metni Parçalara Ayır (Tokenizasyon)

Bilgisayar metni okuyamaz, sayılara çevirmeliyiz. Önce metni **token**'lara (parçalara) böleriz:

| Yöntem | "Yemekler güzeldi" | Artısı | Eksisi |
|---|---|---|---|
| **Kelime** | `[yemekler, güzeldi]` | Basit, anlamlı | Sözlük devasa olur; "güzel", "güzeldi", "güzelmiş" hepsi ayrı kelime |
| **Karakter** | `[y, e, m, e, k, l, e, r, _, g, ...]` | Sözlük küçük (~80) | Diziler çok uzar, anlamı öğrenmek zor |
| **Alt-kelime** ⭐ | `[yemek, ##ler, güzel, ##di]` | İkisinin dengesi | Biraz karmaşık |

> 🤖 **Pito diyor ki:** Türkçe **eklemeli** bir dil: `ev-ler-imiz-den`, `güzel-leş-tir-emedik-lerimiz-den` 😅 Bu yüzden kelime bazlı yöntem Türkçede çok zorlanır; aynı kökten yüzlerce kelime türer. Modern modeller (BERT, GPT) **alt-kelime** tokenizasyonu kullanır (BPE, WordPiece). [Dünya 17](../17-hazir-modeller-fine-tuning/)'de göreceğiz.

### Sözlük ve Sayılar

Her farklı tokena bir numara veririz:

```python
sozluk = {"<PAD>": 0, "<BİLİNMEYEN>": 1, "yemekler": 2, "güzeldi": 3, "servis": 4, ...}
"yemekler güzeldi"  →  [2, 3]
```

- `<BİLİNMEYEN>` (UNK): Eğitimde hiç görülmemiş kelimeler için
- `<PAD>`: Cümleler farklı uzunlukta. Bir batch'teki hepsini **aynı uzunluğa** getirmek için sona boş dolgu eklenir: `[2, 3, 0, 0, 0]`

---

## 🗺️ Adım 2: Kelime Haritası (Embedding)

Kelimeye sadece bir numara vermek yetmez. Numara 2 ile numara 3 arasında bir anlam ilişkisi yok. Bunun yerine her kelimeye bir **koordinat** (vektör) veririz:

```
         ↑ "yemekle ilgili mi?"
         │
         │    🍕 pizza   🍝 makarna
         │       🍔 hamburger
         │
         │                          😊 harika
         │                       😊 güzel   😊 lezzetli
         │
  ───────┼───────────────────────────────────────→ "olumlu mu?"
         │   😞 kötü
         │ 😞 berbat      🐢 yavaş
         │
```

Haritada **anlamca yakın kelimeler komşu** olur. "harika" ile "güzel" yakın, "harika" ile "berbat" uzak.

```python
gomme = nn.Embedding(num_embeddings=sozluk_boyutu, embedding_dim=64)
gomme(torch.tensor([2, 3]))       # (2, 64): her kelime için 64 sayılık bir koordinat
```

`nn.Embedding` aslında büyük bir **tablodur**: her satır bir kelimenin vektörü. Ve bu tablo da **eğitimle öğrenilir!** Model, işine yarayan koordinatları kendisi bulur.

### Ünlü Örnek: Kelime Aritmetiği

İyi eğitilmiş kelime vektörlerinde şaşırtıcı ilişkiler çıkar:

```
   kral - erkek + kadın ≈ kraliçe   👑
   Paris - Fransa + Türkiye ≈ Ankara 🇹🇷
```

Çünkü harita, **"başkent olma"** ya da **"cinsiyet"** gibi kavramları **yönler** olarak öğrenir. Benzerlik ise [Dünya 04](../04-matematik/)'teki **kosinüs benzerliği** ile ölçülür!

> 🤖 **Pito diyor ki:** Bir sohbet botuna soru sorduğunda, onun yaptığı ilk iş kelimelerini (tokenlarını) böyle vektörlere çevirmektir. Bütün modern dil modellerinin kapısı **embedding** katmanıdır.

---

## 👂 Adım 3: Sırayı Hatırla: RNN

Kulaktan kulağa oyunu: Her oyuncu, bir öncekinden duyduğu mesajı **kendi duyduğu yeni kelimeyle birleştirip** sonrakine fısıldar.

```
   "Yemekler"     "hiç"        "güzel"       "değildi"
       ↓            ↓             ↓              ↓
   ┌───────┐    ┌───────┐    ┌───────┐     ┌───────┐
   │  RNN  │ →  │  RNN  │ →  │  RNN  │  →  │  RNN  │ → 😞 olumsuz
   └───────┘ h1 └───────┘ h2 └───────┘ h3  └───────┘ h4
             ↑            ↑            ↑
       "şimdiye kadar duyduklarımın özeti" (gizli durum)
```

Her adımda: `yeni_durum = f(önceki_durum, yeni_kelime)`. Son durum, bütün cümlenin özeti olur. Aynı `f` her adımda kullanılır (CNN'deki ağırlık paylaşımı gibi, ama zamanda).

```python
h = torch.zeros(gizli_boyut)
for kelime_vektoru in cumle:
    h = torch.tanh(W_x @ kelime_vektoru + W_h @ h + b)    # Hepsi bu!
```

### 😵 RNN'in Unutkanlık Sorunu

Kulaktan kulağa oyununda 20 kişi sonra mesaj ne olur? **Tamamen bozulur!** Basit RNN'ler de uzun cümlelerde baştaki bilgiyi unutur (gradientler her adımda çarpılarak küçülür: **vanishing gradient**).

### 🧠 LSTM: Not Defteri Olan Oyuncu

**LSTM** (Long Short-Term Memory), her oyuncuya bir **not defteri** (hücre durumu) ve üç **kapı** verir:

| Kapı | Soru | Örnek |
|---|---|---|
| 🗑️ **Unutma kapısı** | "Defterden neyi sileyim?" | "ama" kelimesini görünce önceki yargıyı sil |
| ✍️ **Giriş kapısı** | "Deftere neyi yazayım?" | "harika" → olumlu bir şey yaz |
| 📢 **Çıkış kapısı** | "Defterden neyi söyleyeyim?" | Şu an önemli olanı aktar |

Kapılar da öğrenilir. Böylece LSTM, önemli bilgiyi uzun süre taşıyabilir, önemsizi atabilir.

```python
lstm = nn.LSTM(input_size=64, hidden_size=128, batch_first=True)
ciktilar, (h_son, c_son) = lstm(gommeler)      # gommeler: (batch, cümle_uzunluğu, 64)
# h_son: cümlenin özeti → sınıflandırıcıya ver
```

**GRU**, LSTM'nin daha sade bir kardeşidir (2 kapı), genelde benzer performans verir.

> 🤖 **Pito diyor ki:** RNN/LSTM'ler 2017'ye kadar dil işlemenin kralıydı. Sonra **Transformer** geldi ve tahtı aldı ([Dünya 16](../16-attention-transformer/)). Ama LSTM'yi anlamak, Transformer'ın **neden** bu kadar devrim yarattığını anlamanın en iyi yolu. Ve küçük problemlerde, zaman serilerinde ve cihaz üstü (mobil) uygulamalarda hâlâ çok kullanılıyor.

---

## 🧱 Tam Bir Metin Sınıflandırıcı

```python
class DuyguModeli(nn.Module):
    def __init__(self, sozluk_boyutu, gomme_boyutu=64, gizli=128):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyutu, gomme_boyutu, padding_idx=0)
        self.lstm = nn.LSTM(gomme_boyutu, gizli, batch_first=True, bidirectional=True)
        self.cikis = nn.Linear(gizli * 2, 2)          # çift yönlü → 2 kat

    def forward(self, x):                              # x: (batch, uzunluk) kelime numaraları
        g = self.gomme(x)                              # (batch, uzunluk, 64)
        _, (h, _) = self.lstm(g)                       # h: (2, batch, 128) ileri ve geri yön
        ozet = torch.cat([h[0], h[1]], dim=1)          # (batch, 256)
        return self.cikis(ozet)
```

**Çift yönlü (bidirectional)** LSTM cümleyi hem baştan sona hem sondan başa okur. "Yemekler güzel **değildi**" gibi, anlamı sondaki kelimenin değiştirdiği cümlelerde çok işe yarar.

> 🪤 **Pito'nun Tuzağı:** `<PAD>` dolgularını unutma! Model "0, 0, 0, 0" dolgusunu da bir şey sanabilir. `padding_idx=0` embedding'de bunu sıfırlar. Daha temiz çözüm `pack_padded_sequence` ile LSTM'e gerçek uzunlukları söylemektir (projede kullanıyoruz).

---

## 🎒 Çantana Koy

```python
Tokenizasyon: kelime | karakter | alt-kelime (Türkçe için ⭐)
Sözlük: {"<PAD>": 0, "<UNK>": 1, ...}  →  cümle → [2, 7, 13, 0, 0]
nn.Embedding(sozluk, boyut, padding_idx=0)       # kelime → koordinat (öğrenilir)
Benzerlik = kosinüs.   kral - erkek + kadın ≈ kraliçe

RNN:  h = tanh(W_x·x + W_h·h)    → unutkan (vanishing gradient)
LSTM: + not defteri + 3 kapı     → uzun hafıza
nn.LSTM(girdi, gizli, batch_first=True, bidirectional=True)
pack_padded_sequence(g, uzunluklar, batch_first=True, enforce_sorted=False)
```

## 🏋️ Sıra Sende

1. ⭐ Kendi cümlelerinden bir sözlük kur ve her cümleyi sayı dizisine çevir. Hiç görülmemiş bir kelime gelince ne oluyor?
2. ⭐ `ornekler.py`'deki küçük kelime haritasında "kahve"ye en yakın 3 kelime hangileri?
3. ⭐⭐ Projede LSTM yerine `nn.GRU` kullan. Doğruluk ve hız değişiyor mu?
4. ⭐⭐ Projede `bidirectional=False` yap. Olumsuzluk ("değildi") içeren cümlelerde ne değişti?
5. ⭐⭐⭐ Karakter seviyesinde bir LSTM ile **isim üretici** yaz: Türk isimleri listesiyle eğit, her adımda bir sonraki harfi tahmin etsin, sonra yeni isimler üretsin. (Bir sonraki dünyanın habercisi! 😉)

## 🛠️ Dünyanın Projesi: Türkçe Yorum Duygu Analizi 🍽️

[`proje_duygu_analizi.py`](proje_duygu_analizi.py): Melek Hanım'ın restoranı için 8000 Türkçe yorum üretiyoruz. Ama zor yorumlar: **olumsuzluk** ("hiç güzel değildi"), **zıtlık** ("servis yavaştı ama yemekler harikaydı": son yargı kazanır), **pekiştirme** ("çok", "biraz").

1. Kendi tokenizer'ımız ve sözlüğümüz
2. 🥊 Kelime torbası (TF-IDF + Lojistik Regresyon) vs 🧠 Embedding + çift yönlü LSTM
3. **Zor yorumlar sınavı:** Olumsuzluk ve "ama" içeren cümlelerde kim kazanıyor?
4. Öğrenilen kelime haritasında "harika"ya en yakın kelimeler
5. Kendi yorumunu yaz, model tahmin etsin!

```bash
python proje_duygu_analizi.py      # → ciktilar/duygu_analizi.png (CPU'da 1-2 dk)
```

---

**➡️ Sonraki Dünya:** [💃 Düğün Salonu](../16-attention-transformer/). Modern yapay zekânın kalbi: **Attention.**
