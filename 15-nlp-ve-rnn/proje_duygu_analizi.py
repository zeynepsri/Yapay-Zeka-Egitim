"""
🛠️ Dünya 15 Projesi: Türkçe Yorum Duygu Analizi 🍽️

8000 Türkçe restoran yorumu üretiyoruz (tamamen uydurma). Zorluklar:
  - Olumsuzluk:  "yemekler hiç güzel değildi"
  - Zıtlık:      "servis yavaştı ama yemekler harikaydı"  (son yargı kazanır)
  - Pekiştirme:  "çok", "biraz", "gerçekten"

Yarış:
  🥊 Kelime torbası (TF-IDF + Lojistik Regresyon): sırayı bilmez
  🧠 Embedding + çift yönlü LSTM: sırayı okur

Çıktı: ciktilar/duygu_analizi.png  (CPU'da 1-2 dakika)
"""
import re
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.nn.utils.rnn import pack_padded_sequence

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(15)
torch.manual_seed(15)

KONULAR = {
    "yemekler": ("lezzetli", "lezzetsiz"), "servis": ("hızlı", "yavaş"), "garson": ("kibar", "kaba"),
    "fiyatlar": ("uygun", "pahalı"), "porsiyonlar": ("doyurucu", "küçük"), "mekan": ("temiz", "kirli"),
    "tatlılar": ("taze", "bayat"), "atmosfer": ("huzurlu", "gürültülü"), "kahve": ("sıcak", "soğuk"),
}
GENEL_OLUMLU = ["harika", "güzel", "mükemmel", "başarılı", "muhteşem"]
GENEL_OLUMSUZ = ["kötü", "berbat", "vasat", "rezalet", "felaket"]
PEKISTIRME = ["çok", "gerçekten", "oldukça", "aşırı", "biraz", ""]
GECMIS = ["dı", "di", "du", "dü", "tı", "ti", "tu", "tü"]


def gecmis_zaman(sifat):
    """Basit Türkçe ünlü uyumu ve ünsüz benzeşmesiyle 'güzel' → 'güzeldi', 'yavaş' → 'yavaştı'."""
    son_unlu = [h for h in sifat if h in "aeıioöuü"][-1]
    unlu = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[son_unlu]
    unsuz = "t" if sifat[-1] in "fstkçşhp" else "d"
    if sifat[-1] in "aeıioöuü":
        return sifat + "yd" + unlu                        # harika → harikaydı
    return sifat + unsuz + unlu                           # güzel → güzeldi, yavaş → yavaştı


def degildi(sifat_kok):
    return f"{sifat_kok} değildi"


def yargi_uret():
    """(metin, duygu) döndürür. duygu: 1 olumlu, 0 olumsuz."""
    konu = rng.choice(list(KONULAR))
    olumlu_mu = rng.random() < 0.5
    if rng.random() < 0.35:                                         # genel sıfat
        sifat = rng.choice(GENEL_OLUMLU if olumlu_mu else GENEL_OLUMSUZ)
    else:
        sifat = KONULAR[konu][0 if olumlu_mu else 1]
    pek = rng.choice(PEKISTIRME)
    if rng.random() < 0.3:                                          # olumsuzluk → anlam ters döner
        metin = f"{konu} {'hiç ' if rng.random() < 0.5 else ''}{degildi(sifat)}"
        return metin, int(not olumlu_mu)
    sifat_hali = gecmis_zaman(sifat) if rng.random() < 0.6 else sifat      # "güzeldi" ya da "güzel"
    return f"{konu} {pek + ' ' if pek else ''}{sifat_hali}", int(olumlu_mu)


def yorum_uret():
    r = rng.random()
    if r < 0.45:
        metin, duygu = yargi_uret()
        tur = "tek" if "değil" not in metin else "olumsuzluk"
    elif r < 0.75:                                                  # "X ama Y" → Y kazanır
        m1, d1 = yargi_uret()
        m2, d2 = yargi_uret()
        while d2 == d1:
            m2, d2 = yargi_uret()
        metin, duygu, tur = f"{m1} ama {m2}", d2, "zıtlık"
    else:                                                           # "X ve Y", ikisi aynı yönde
        m1, d1 = yargi_uret()
        m2, d2 = yargi_uret()
        while d2 != d1:
            m2, d2 = yargi_uret()
        metin, duygu, tur = f"{m1} ve {m2}", d1, "ve"
    if rng.random() < 0.3:                                          # yoruma uygun bir kapanış
        metin += rng.choice([" bir daha gelirim", " tavsiye ederim"] if duygu else [" bir daha gelmem", " tavsiye etmem"])
    if rng.random() < 0.02:                                         # gerçek hayattaki gibi biraz etiket hatası
        duygu = 1 - duygu
    return metin, duygu, tur


# ---------------- Tokenizer ----------------
def tokenlara_ayir(metin):
    return re.findall(r"\w+", metin.lower())


class Sozluk:
    def __init__(self, metinler, en_az=2):
        sayac = Counter(t for m in metinler for t in tokenlara_ayir(m))
        self.t2i = {"<PAD>": 0, "<UNK>": 1}
        for t, n in sayac.most_common():
            if n >= en_az:
                self.t2i[t] = len(self.t2i)
        self.i2t = {i: t for t, i in self.t2i.items()}

    def __len__(self):
        return len(self.t2i)

    def kodla(self, metin, maks=30):
        ids = [self.t2i.get(t, 1) for t in tokenlara_ayir(metin)][:maks]
        return ids, len(ids)

    def toplu(self, metinler, maks=30):
        kodlar = [self.kodla(m, maks) for m in metinler]
        uz = max(n for _, n in kodlar)
        X = torch.zeros(len(metinler), uz, dtype=torch.long)
        for i, (ids, n) in enumerate(kodlar):
            X[i, :n] = torch.tensor(ids)
        return X, torch.tensor([max(n, 1) for _, n in kodlar])


class DuyguLSTM(nn.Module):
    def __init__(self, sozluk_boyutu, gomme=48, gizli=64):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyutu, gomme, padding_idx=0)
        self.lstm = nn.LSTM(gomme, gizli, batch_first=True, bidirectional=True)
        self.cikis = nn.Sequential(nn.Dropout(0.3), nn.Linear(gizli * 2, 2))

    def forward(self, x, uzunluklar):
        g = self.gomme(x)
        paket = pack_padded_sequence(g, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(paket)                       # dolgular atlandı ✅
        return self.cikis(torch.cat([h[0], h[1]], dim=1))


def main():
    veriler = [yorum_uret() for _ in range(10000)]
    metin = [v[0] for v in veriler]
    y = np.array([v[1] for v in veriler])
    tur = np.array([v[2] for v in veriler])
    n_tr, n_dog = 7000, 1000
    print("🍽️ Örnek yorumlar:")
    for m, d, t in veriler[:6]:
        print(f"   {'😊' if d else '😞'} [{t:<10}] {m}")

    # ---------- 🥊 Kelime torbası ----------
    vek = TfidfVectorizer(ngram_range=(1, 1))
    lr = LogisticRegression(max_iter=2000).fit(vek.fit_transform(metin[:n_tr]), y[:n_tr])
    p_bow = lr.predict(vek.transform(metin[n_tr + n_dog:]))

    # ---------- 🧠 LSTM ----------
    soz = Sozluk(metin[:n_tr])
    print(f"\n📖 Sözlük: {len(soz)} token")
    X, L = soz.toplu(metin)
    Y = torch.tensor(y)
    model = DuyguLSTM(len(soz))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    print(f"🧠 LSTM: {sum(p.numel() for p in model.parameters()):,} parametre\n")
    t0 = time.perf_counter()
    for epoch in range(1, 9):
        model.train()
        sira = torch.randperm(n_tr)
        for i in range(0, n_tr, 64):
            idx = sira[i:i + 64]
            kayip = nn.functional.cross_entropy(model(X[idx], L[idx]), Y[idx])
            opt.zero_grad()
            kayip.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(X[n_tr:n_tr + n_dog], L[n_tr:n_tr + n_dog]).argmax(1) == Y[n_tr:n_tr + n_dog]).float().mean()
        print(f"   epoch {epoch}: doğrulama %{acc * 100:.1f}  ({time.perf_counter() - t0:.0f} sn)")

    model.eval()
    with torch.no_grad():
        p_lstm = model(X[n_tr + n_dog:], L[n_tr + n_dog:]).argmax(1).numpy()

    # ---------- 🎯 Zor yorumlar sınavı ----------
    y_te, tur_te = y[n_tr + n_dog:], tur[n_tr + n_dog:]
    print("\n🎯 TEST SONUÇLARI (türe göre doğruluk)")
    print(f"   {'tür':<12} {'adet':>5} {'Kelime torbası':>15} {'LSTM':>8}")
    tablo = {}
    for t in ["tek", "ve", "olumsuzluk", "zıtlık"]:
        m = tur_te == t
        tablo[t] = ((p_bow[m] == y_te[m]).mean(), (p_lstm[m] == y_te[m]).mean())
        print(f"   {t:<12} {m.sum():>5} {tablo[t][0] * 100:>14.1f}% {tablo[t][1] * 100:>7.1f}%")
    print(f"   {'TOPLAM':<12} {len(y_te):>5} {(p_bow == y_te).mean() * 100:>14.1f}% {(p_lstm == y_te).mean() * 100:>7.1f}%")

    # ---------- 🗺️ Öğrenilen kelime haritası ----------
    G = model.gomme.weight.detach().numpy()
    Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)

    def yakinlar(kelime, n=5):
        i = soz.t2i.get(kelime)
        if i is None:
            return []
        b = Gn @ Gn[i]
        return [soz.i2t[j] for j in np.argsort(-b)[1:n + 1]]

    print("\n🗺️ Öğrenilen kelime haritasında komşular:")
    for k in ["harikaydı", "berbattı", "değildi", "ama"]:
        print(f"   {k:<10} → {yakinlar(k)}")
    print("   💡 Harita biraz gürültülü: 80 kelimelik küçük bir sözlük ve sadece birkaç dakikalık eğitim.\n"
          "      Üstelik bu modelde anlamın bir kısmını LSTM taşıyor, sadece embedding değil. Milyonlarca\n"
          "      cümleyle eğitilmiş embedding'lerde (word2vec, BERT) komşuluklar çok daha nettir.")

    # ---------- 🧪 Elle test ----------
    ozel = [
        "yemekler hiç güzel değildi",
        "yemekler güzel değildi ama tatlılar harikaydı",
        "servis çok hızlıydı ama garson kabaydı",
        "fiyatlar pahalı değildi",
        "mekan temizdi ve kahve sıcaktı",
    ]
    print("\n🧪 Elle yazılmış yorumlar:")
    print(f"   {'yorum':<48} {'Kelime torbası':>15} {'LSTM':>10}")
    for m in ozel:
        bow = lr.predict_proba(vek.transform([m]))[0, 1]
        x, l = soz.toplu([m])
        with torch.no_grad():
            ls = torch.softmax(model(x, l), 1)[0, 1].item()
        f = lambda p: f"{'😊' if p > 0.5 else '😞'} %{p * 100:3.0f}"
        print(f"   {m:<48} {f(bow):>15} {f(ls):>10}")

    # ---------- Grafik ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    turler = list(tablo)
    xs = np.arange(len(turler))
    axes[0].bar(xs - 0.2, [tablo[t][0] * 100 for t in turler], 0.4, label="Kelime torbası", color="#bbb")
    axes[0].bar(xs + 0.2, [tablo[t][1] * 100 for t in turler], 0.4, label="LSTM", color="teal")
    axes[0].set_xticks(xs, turler)
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Yorum türüne göre doğruluk")
    axes[0].legend()

    from sklearn.decomposition import PCA
    secili = [k for k in GENEL_OLUMLU + GENEL_OLUMSUZ + [gecmis_zaman(s) for p in KONULAR.values() for s in p]
              if k in soz.t2i] + [gecmis_zaman(k) for k in GENEL_OLUMLU + GENEL_OLUMSUZ if gecmis_zaman(k) in soz.t2i]
    secili = list(dict.fromkeys(secili))
    if len(secili) > 3:
        P = PCA(2).fit_transform(G[[soz.t2i[k] for k in secili]])
        olumlu_set = {gecmis_zaman(s) for s in GENEL_OLUMLU + [p[0] for p in KONULAR.values()]} | set(GENEL_OLUMLU)
        for (a, b), k in zip(P, secili):
            renk = "green" if k in olumlu_set else "crimson"
            axes[1].scatter(a, b, color=renk)
            axes[1].annotate(k, (a, b), fontsize=8, color=renk)
    axes[1].set_title("Öğrenilen kelime haritası (PCA): yeşil olumlu, kırmızı olumsuz")
    fig.tight_layout()
    fig.savefig(CIKTI / "duygu_analizi.png", dpi=95)
    print(f"\n✅ Grafik: {CIKTI / 'duygu_analizi.png'}")

    if sys.stdin.isatty():
        print("\n✍️ Kendi yorumunu yaz (boş bırakıp Enter = çıkış):")
        while m := input("> ").strip():
            x, l = soz.toplu([m])
            with torch.no_grad():
                p = torch.softmax(model(x, l), 1)[0, 1].item()
            print(f"   {'😊 OLUMLU' if p > 0.5 else '😞 OLUMSUZ'} (%{max(p, 1 - p) * 100:.0f} emin)")


if __name__ == "__main__":
    main()
