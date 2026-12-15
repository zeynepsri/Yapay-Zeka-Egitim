# 🏪 Dünya 19: Dükkân Açılışı
### Modeli Kaydetmek, API Yapmak, Docker ve Canlıda İzlemek

> 🧠 **Akılda Kalsın:** Dünyanın en güzel baklavasını yaptın ama mutfağında saklıyorsun. Kimse tadamıyorsa ne işe yarar? **Dükkânı açman** lazım: vitrin, tezgâh, kasa, açılış saatleri... **Deploy** (canlıya alma) budur: laboratuvardaki modelini, başkalarının **her an, her yerden** kullanabileceği bir servise dönüştürmek.

---

## 🎬 Sahne

[Dünya 5](../05-regresyon/)'teki Emlakçı Hüseyin Bey yine kapıda:

> 👴 **Hüseyin Bey:** Pito evladım, o yaptığın fiyat tahmin eden programı çok sevdim. Bizim çocuklar da kullansın, web sitemize de koyalım, telefondan da bakabileyim.
>
> 🤖 **Pito:** Tabii! Ben size `proje_ev_fiyati.py` dosyasını göndereyim, Python kurun, pandas'ı kurun, scikit-learn'ü kurun, terminali açın...
>
> 👴 **Hüseyin Bey:** Terminal ne evladım? 😐
>
> 🤖 **Pito:** ...Tamam. Size bir **dükkân** açayım. Siz sadece bir adrese ev bilgilerini gönderin, ben fiyatı söyleyeyim. 🏪

---

## 🗺️ Laboratuvardan Dükkâna

```
   🔬 LABORATUVAR                    📦 PAKETLEME                 🏪 DÜKKÂN                     👀 İZLEME
   ─────────────                     ───────────                  ─────────                     ─────────
   Jupyter, deneyler      ──▶       Modeli kaydet       ──▶     API (FastAPI)       ──▶      Kayıt tut
   "Bende çalışıyor"                 + kimlik kartı               Girdi doğrulama               Veri kayması?
                                     (sürüm, metrik)              Docker konteyneri             Yeniden eğit
```

---

## 📦 1. Modeli Kaydetmek

Eğittiğin model bellekte yaşar; program kapanınca **uçar gider**. Diske kaydetmen lazım:

```python
# scikit-learn → joblib
import joblib
joblib.dump(model, "model.joblib")
model = joblib.load("model.joblib")

# PyTorch → sadece ağırlıkları (state_dict) kaydet
torch.save(model.state_dict(), "model.pt")
model = BenimAgim()                                         # mimariyi kodla yeniden kur
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()                                                # 🪤 bunu unutma!

# Hugging Face → klasör olarak
model.save_pretrained("modelim/"); tokenizer.save_pretrained("modelim/")
```

### 🪪 Modelin Kimlik Kartı

Sadece modeli değil, **hakkındaki her şeyi** birlikte kaydet. Altı ay sonra "bu dosya ne?" diye sormayasın:

```python
paket = {
    "model": model,
    "surum": "1.0.0",
    "egitim_tarihi": "2026-12-14T10:30:00",
    "ozellikler": ["ilce", "m2", "oda", ...],             # hangi sütunlar, HANGİ SIRAYLA
    "metrikler": {"r2": 0.93, "ortalama_yuzde_hata": 0.11},
    "egitim_araliklari": {"m2": [40, 260], ...},           # model neyi gördü, neyi görmedi
}
joblib.dump(paket, "ev_fiyati.joblib")
```

> 🪤 **Pito'nun Tuzağı:** `pickle` ve `joblib` dosyaları yüklenirken **içlerindeki kodu çalıştırabilir**! `ornekler.py`'de bunu canlı göreceksin. Kendi modellerin için sorun değil, ama **internetten indirdiğin** bir pickle dosyasını asla körü körüne yükleme. PyTorch'ta `weights_only=True`, Hugging Face'te `safetensors` formatı bu yüzden var.

> 🤖 **Pito diyor ki:** Modeli farklı dillerde (C++, JavaScript, mobil) ya da çok hızlı çalıştırmak istersen **ONNX** formatına çevirebilirsin. ONNX, modeller için ortak bir dil gibidir: PyTorch'ta eğit, ONNX'e çevir, telefonda ya da tarayıcıda çalıştır. 📱

---

## 🍽️ 2. API: Restoranın Garsonu

**API** (Application Programming Interface), programların birbiriyle konuşma kapısıdır. Restoran benzetmesi:

```
   👤 Müşteri               🧑‍🍳 Garson (API)                  👨‍🍳 Mutfak (model)
   (web sitesi, telefon,     "Ne alırsınız?"                    Asıl işi yapan
    başka bir program)       Siparişi kontrol eder              Müşteri mutfağı görmez!
         │                   (menüde var mı? eksik mi?)
         │   POST /tahmin         │                                  │
         │   {"ilce": "Kadıköy",  │                                  │
         │    "m2": 95, ...}      │                                  │
         ├──────────────────────▶ │ ── doğrulanmış sipariş ────────▶ │
         │                        │ ◀──────── tabak (tahmin) ─────── │
         │ ◀──────────────────────┤                                  │
         │   {"fiyat_tl": 8450000, ...}
```

İstekler **HTTP** ile gider, veriler **JSON** ile taşınır (Python sözlüğüne çok benzer):

| Metot | Anlamı | Örnek |
|---|---|---|
| `GET` | Bilgi iste | `GET /saglik` → "Dükkân açık mı?" |
| `POST` | Veri gönder, işlem yap | `POST /tahmin` + ev bilgileri → fiyat |

Cevap **durum kodlarıyla** gelir: `200` her şey yolunda, `404` böyle bir şey yok, `422` gönderdiğin veri hatalı, `500` dükkânda bir şey patladı.

---

## ⚡ 3. FastAPI: Dükkânı Kurmak

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Emlak Dükkânı")

class Ev(BaseModel):                                     # 📋 menü: sipariş böyle olmalı
    ilce: Literal["Beşiktaş", "Kadıköy", ...]
    m2: float = Field(gt=15, le=1000)                    # 15'ten büyük, 1000'den küçük
    oda: int = Field(ge=1, le=10)

@app.post("/tahmin")
def tahmin(ev: Ev):                                      # FastAPI JSON'u otomatik Ev'e çevirir
    fiyat = model.predict(pd.DataFrame([ev.model_dump()]))[0]
    return {"fiyat_tl": round(fiyat, -4)}
```

```bash
uvicorn uygulama:app --reload        # dükkânı aç
```

Sonra tarayıcıda `http://127.0.0.1:8000/docs` adresine git: FastAPI senin için **otomatik, denenebilir bir belge** hazırlamış! 🎁

### 🛡️ Girdi Doğrulama: Kapıdaki Güvenlik

Pydantic sayesinde bozuk siparişler **mutfağa hiç ulaşmaz**:

```
✅ {'m2': 95, 'oda': 3}       → kabul
✅ {'m2': '95', 'oda': 3}     → kabul ("95" yazısını sayıya çevirdi)
❌ {'m2': -5, 'oda': 3}       → ret: Input should be greater than 15
❌ {'oda': 3}                 → ret: Field required
❌ {'m2': 95, 'oda': 'üç'}    → ret: Input should be a valid integer
```

> 🪤 **Pito'nun Tuzağı:** Model, eğitimde **hiç görmediği** girdilere de tahmin üretir ve hiç utanmadan çok emin görünür! 40-260 m² evlerle eğitilmiş bir model 600 m²'lik bir villa için de bir sayı söyler, ama o sayı muhtemelen saçmadır. Bizim dükkân bu durumda bir **uyarı** ekliyor: *"m2=600 eğitim verisindeki aralığın dışında; tahmin güvenilmez olabilir."*

---

## 🐳 4. Docker: Taşınabilir Dükkân

"Bende çalışıyordu ama sunucuda çalışmıyor!" Sebebi hep aynı: farklı Python sürümü, eksik kütüphane, farklı işletim sistemi...

**Docker**, dükkânını bütün eşyalarıyla birlikte bir **konteynere** koyar. Bu konteyner, Docker kurulu her bilgisayarda (senin laptopun, Hüseyin Bey'in sunucusu, bulut) **birebir aynı** çalışır. 🚢

```dockerfile
FROM python:3.12-slim                        # temel: içinde Python olan küçük bir Linux
WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt      # kütüphaneleri kur
COPY veri.py egit.py uygulama.py ./
RUN python egit.py                           # modeli eğit
CMD ["uvicorn", "uygulama:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t emlak-dukkani .              # konteyneri hazırla
docker run -p 8000:8000 emlak-dukkani        # çalıştır → http://localhost:8000
```

Bu konteyneri sonra bir bulut servisine (Render, Railway, Google Cloud Run, AWS, Azure...) yükleyip dünyaya açabilirsin. Küçük demolar için **Hugging Face Spaces** + **Gradio** / **Streamlit** da çok pratik bir yol.

---

## 👀 5. Açıldı, Bitti mi? Hayır: İzleme!

Dükkân açıldıktan sonra dünya değişir. 2026'da eğittiğin ev fiyatı modeli, 2028'de enflasyon yüzünden her şeyi ucuz tahmin eder. Ya da müşterilerin hep villaları sorar ama model hep daireleri görmüştür.

Buna **veri kayması** (data drift) denir. Bizim dükkân her tahmini bir deftere yazıyor ve `/istatistik` ucunda kontrol ediyor:

```json
"veri_kaymasi": {
  "m2":        {"egitimde": 104.0, "gelenlerde": 120.0, "fark_yuzde": 15.4,  "alarm": false},
  "bina_yasi": {"egitimde": 24.7,  "gelenlerde": 5.0,   "fark_yuzde": -79.7, "alarm": true}
}
```

`bina_yasi` alarm veriyor: gelen evler eğitimdekilerden çok daha yeni. Ya müşteri profili değişti ya da modeli yeni verilerle **yeniden eğitme** zamanı geldi.

> 🤖 **Pito diyor ki:** Gerçek şirketlerde buna **MLOps** denir: modeli eğitmek, paketlemek, canlıya almak, izlemek, gerektiğinde yeniden eğitmek... bir döngü olarak. Bir AI mühendisinin işinin yarısı model yazmak, diğer yarısı bu döngüyü kurmaktır. Bu dünya o yarının ilk adımı. 🔄

---

## 🎒 Çantana Koy

```python
joblib.dump(paket, yol);  joblib.load(yol)                     # scikit-learn
torch.save(m.state_dict(), yol);  m.load_state_dict(torch.load(yol, weights_only=True));  m.eval()

app = FastAPI()
class Girdi(BaseModel): x: float = Field(gt=0)                # doğrulama
@app.post("/tahmin")
def tahmin(g: Girdi): return {"sonuc": ...}
# uvicorn dosya:app --reload     →  /docs
# TestClient(app).post("/tahmin", json={...})                  # test

# Dockerfile → docker build → docker run -p 8000:8000
# Her tahmini kaydet, veri kaymasını izle, gerekirse yeniden eğit
```

## 🏋️ Sıra Sende

1. ⭐ Dükkânı aç (`uvicorn uygulama:app --reload`), `/docs` sayfasından "Try it out" ile birkaç tahmin yap. Bozuk bir girdi gönder.
2. ⭐ Form sayfasında (`http://127.0.0.1:8000`) 600 m²'lik bir ev sor. Uyarıyı görüyor musun?
3. ⭐⭐ API'ye `GET /ilceler` ucunu ekle (bilinen ilçeleri ve ortalama m² fiyatlarını döndürsün) ve testini yaz.
4. ⭐⭐ `egit.py`'de modeli `RandomForestRegressor` ile değiştir, sürümü `1.1.0` yap. Testler hâlâ geçiyor mu? `/model` ne diyor?
5. ⭐⭐⭐ Docker kur, imajı oluştur ve çalıştır. Sonra bir bulut servisine (örneğin Render veya Hugging Face Spaces) yükleyip linkini bir arkadaşına gönder. 🌍

## 🛠️ Dünyanın Projesi: Hüseyin Bey'in Dijital Emlak Dükkânı 🏪

| Dosya | Ne yapar? |
|---|---|
| [`veri.py`](veri.py) | Dünya 5'teki ev ilanı üreticisi |
| [`egit.py`](egit.py) | Modeli eğitir, **kimlik kartıyla** birlikte `modeller/` klasörüne kaydeder |
| [`uygulama.py`](uygulama.py) | FastAPI dükkânı: form sayfası, `/tahmin`, `/toplu-tahmin`, `/model`, `/saglik`, `/istatistik` |
| [`test_uygulama.py`](test_uygulama.py) | 13 test: mantıklı tahminler, bozuk girdiler, uyarılar, kayma |
| [`Dockerfile`](Dockerfile) | Taşınabilir dükkân |

```bash
python egit.py                       # modeli eğit (yoksa uygulama açılırken kendisi eğitir)
uvicorn uygulama:app --reload        # → http://127.0.0.1:8000  ve  /docs
pytest -q                            # 13 test
```

Başka bir terminalden (Windows PowerShell'de `curl` yerine `curl.exe` yaz):

```bash
curl -X POST http://127.0.0.1:8000/tahmin -H "Content-Type: application/json" \
     -d '{"ilce":"Beşiktaş","m2":120,"oda":3,"bina_yasi":5,"kat":6,"metro_mesafe_m":400,"deniz_manzarasi":true}'
# {"fiyat_tl":18520000,"alt_sinir_tl":16500000,"ust_sinir_tl":20530000,"model_surumu":"1.0.0","uyarilar":[]}
```

Python'dan:

```python
import httpx
r = httpx.post("http://127.0.0.1:8000/tahmin", json={"ilce": "Kadıköy", "m2": 95, "oda": 3,
               "bina_yasi": 10, "kat": 4, "metro_mesafe_m": 600})
print(r.json()["fiyat_tl"])
```

---

**➡️ Son Dünya:** [🎓 Mezuniyet](../20-final-projesi/). Öğrendiğin her şeyi tek bir projede birleştirme zamanı! 🎨
