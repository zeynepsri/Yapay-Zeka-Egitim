"""
🛠️ Dünya 06 Projesi: Türkçe Spam Filtresi 📧

1) 4000 Türkçe SMS üret (yaklaşık %25'i spam). Mesajlar tamamen uydurmadır.
2) TF-IDF ile metni sayıya çevir
3) Lojistik regresyon eğit
4) Confusion matrix, precision/recall, ROC
5) Eşik ayarı: "Önemli mesajların en fazla %1'i spam'e düşsün"
6) En spam / en masum kelimeler
7) Etkileşimli test: kendi mesajını yaz!

Çıktı: ciktilar/spam_filtresi.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

# ---------------- Mesaj üretici ----------------
SPAM_SABLONLAR = [
    "Tebrikler! {tutar} TL {odul} kazandınız. Hemen {link} adresine tıklayın",
    "SON GÜN! {urun} %{oran} indirimle sadece bugün. Kaçırmayın {link}",
    "Sayın müşterimiz hesabınız askıya alındı. Doğrulamak için {link} tıklayın",
    "{tutar} TL kredi onaylandı! Faizsiz başvuru için {link}",
    "BEDAVA {urun} fırsatı! Mesajı 5 kişiye gönder {odul} kazan",
    "Kargonuz teslim edilemedi. Adres güncellemek için {link}",
    "Kampanya: {urun} alana {odul} hediye! Stoklar sınırlı {link}",
    "Tebrikler çekilişi kazandınız {odul} için hemen arayın {telefon}",
    "Evden çalışarak günde {tutar} TL kazanın detaylar {link}",
    "Şanslı numaranız seçildi! {odul} kazanmak için kodu gönderin",
    # Samimi görünen sinsi spam'ler
    "selam bu linke bak çok iyi para kazanıyorsun {link}",
    "abi şu siteden {urun} %{oran} indirimli aldım sen de bak {link}",
    "Siparişiniz kargoya verildi takip için {link}",
    "Kartınızdan {tutar} TL harcama yapıldı itiraz için {link}",
]
NORMAL_SABLONLAR = [
    "Akşam {yer} buluşalım mı saat {saat} gibi",
    "Toplantı {saat}'e ertelendi haberin olsun",
    "Annen aradı seni sordu bir ara ara",
    "Eve gelirken {urun2} alır mısın",
    "{yer} çok güzelmiş fotoğrafları gördün mü",
    "Yarınki sınav saat {saat} da unutma",
    "Doğum günün kutlu olsun nice mutlu yıllara 🎂",
    "Kargo bugün geldi mi bakabildin mi",
    "Hocam ödevi yarın teslim etsem olur mu",
    "Maç kaçta başlıyor {yer}de izleyelim",
    "Toplantı notlarını mail attım kontrol eder misin",
    "Bugün {yer} kapalıymış başka yere gidelim",
    "Kredi kartı ekstresi geldi mi baktın mı",
    "Tebrikler terfi haberini duydum çok sevindim",
    "Hediye için ne alalım bir fikrin var mı",
    # Spam'e benzeyen ama gerçek mesajlar
    "Kartınızdan {tutar} TL harcama yapıldı bilginize",
    "Siparişiniz kargoya verildi yarın teslim edilecek",
    "{urun} siparişin yarın geliyor kapıda kimse olacak mı",
    "Randevunuz yarın saat {saat} da onaylandı",
    "Mağazada {urun} %{oran} indirim var alalım mı",
    "Kazandık! Maçı izledin mi inanılmazdı",
]
DOLGU = {
    "tutar": ["500", "1000", "5000", "10.000", "250"], "odul": ["iPhone", "hediye çeki", "tatil", "araba", "ödül"],
    "link": ["bit.ly/x7k2", "www.firsat-kazan.xyz", "kisa.link/abc", "tinyurl.com/kzn"],
    "urun": ["telefon", "tablet", "kulaklık", "akıllı saat", "laptop"], "oran": ["70", "80", "90", "50"],
    "telefon": ["0850 xxx xx xx", "444 xx xx"], "yer": ["Kadıköy", "Moda", "sahil", "kafe", "Beşiktaş"],
    "saat": ["7", "8", "3", "10", "5"], "urun2": ["ekmek", "süt", "domates", "yumurta"],
}


def mesaj_uret(sablonlar):
    sablon = rng.choice(sablonlar)
    mesaj = sablon.format(**{k: rng.choice(v) for k, v in DOLGU.items()})
    if rng.random() < 0.3:
        mesaj = mesaj.upper() if rng.random() < 0.5 else mesaj.lower()
    if rng.random() < 0.2:                                            # biraz gürültü
        kelimeler = mesaj.split()
        kelimeler.insert(rng.integers(0, len(kelimeler)), rng.choice(["ya", "lütfen", "acil", "bak", "hemen"]))
        mesaj = " ".join(kelimeler)
    return mesaj


def veri_uret(n=4000, spam_orani=0.25, etiket_hatasi=0.02):
    etiket = (rng.random(n) < spam_orani).astype(int)
    metin = [mesaj_uret(SPAM_SABLONLAR if e else NORMAL_SABLONLAR) for e in etiket]
    # Gerçek hayatta etiketler de hatalıdır: kullanıcılar bazen yanlış "spam" işaretler
    hatali = rng.random(n) < etiket_hatasi
    etiket[hatali] = 1 - etiket[hatali]
    return metin, etiket


def main():
    metin, y = veri_uret()
    print(f"📱 {len(metin)} mesaj üretildi, spam oranı %{y.mean() * 100:.0f}")
    for m, e in list(zip(metin, y))[:5]:
        print(f"   {'🚫 SPAM ' if e else '✅ NORMAL'} | {m}")

    X_tr, X_te, y_tr, y_te = train_test_split(metin, y, test_size=0.25, random_state=0, stratify=y)
    vek = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)   # tek kelimeler + ikili kelime grupları
    Xtr = vek.fit_transform(X_tr)          # sözlüğü SADECE eğitimden öğren
    Xte = vek.transform(X_te)
    print(f"\n📝 TF-IDF: {Xtr.shape[1]} farklı kelime/ikili, matris şekli {Xtr.shape}")

    model = LogisticRegression(max_iter=2000, C=5).fit(Xtr, y_tr)
    p = model.predict_proba(Xte)[:, 1]

    print("\n📋 Eşik 0.5 ile:")
    print(classification_report(y_te, (p > 0.5).astype(int), target_names=["normal", "spam"], digits=3))
    print(f"📉 AUC = {roc_auc_score(y_te, p):.4f}")

    # --- Eşik ayarı: normal mesajların en fazla %1'i spam'e düşsün ---
    print("\n🎚️ Eşik ayarı: 'Hiçbir önemli mesaj kaybolmasın' kuralı (FP oranı ≤ %1)")
    esikler = np.linspace(0.05, 0.99, 95)
    secilen = 0.5
    for esik in esikler:
        k = (p > esik).astype(int)
        fp_orani = ((k == 1) & (y_te == 0)).sum() / (y_te == 0).sum()
        if fp_orani <= 0.01:
            secilen = esik
            break
    k = (p > secilen).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, k).ravel()
    print(f"   Seçilen eşik: {secilen:.2f} → spam'lerin %{tp / (tp + fn) * 100:.1f}'i yakalandı, "
          f"{fp} normal mesaj spam'e düştü, {fn} spam kaçtı")

    # --- En spam ve en masum kelimeler ---
    kelimeler = np.array(vek.get_feature_names_out())
    sirali = np.argsort(model.coef_[0])
    print("\n🚫 En 'spam' kelimeler :", ", ".join(kelimeler[sirali[-10:]][::-1]))
    print("✅ En 'masum' kelimeler:", ", ".join(kelimeler[sirali[:10]]))

    # --- Zor örnekler: 'tebrikler', 'kredi', 'hediye' normal mesajlarda da geçiyor ---
    print("\n🧪 Zor mesajlar:")
    zorlar = [
        "Tebrikler terfi haberini duydum çok sevindim",
        "Kredi kartı ekstresi geldi mi baktın mı",
        "Tebrikler! 5000 TL hediye çeki kazandınız hemen tıklayın",
        "Hediye için ne alalım bir fikrin var mı",
        "Kargonuz teslim edilemedi adres güncellemek için tıklayın",
        "Kartınızdan 250 TL harcama yapıldı bilginize",
        "Kartınızdan 250 TL harcama yapıldı itiraz için bit.ly/x7k2",
    ]
    for m in zorlar:
        olas = model.predict_proba(vek.transform([m]))[0, 1]
        print(f"   {'🚫' if olas > secilen else '✅'} %{olas * 100:5.1f} spam | {m}")

    # --- Grafikler ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_te, k), display_labels=["normal", "spam"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title(f"Confusion matrix (eşik {secilen:.2f})")

    fpr, tpr, _ = roc_curve(y_te, p)
    axes[1].plot(fpr, tpr, lw=2, label=f"Model (AUC={roc_auc_score(y_te, p):.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", label="Yazı tura (AUC=0.5)")
    axes[1].set_xlabel("Yanlışlıkla spam denen normal oranı (FPR)")
    axes[1].set_ylabel("Yakalanan spam oranı (TPR = recall)")
    axes[1].set_title("ROC eğrisi")
    axes[1].legend()

    axes[2].hist(p[y_te == 0], bins=40, alpha=0.7, label="Normal mesajlar", color="seagreen")
    axes[2].hist(p[y_te == 1], bins=40, alpha=0.7, label="Spam mesajlar", color="crimson")
    axes[2].axvline(secilen, color="black", ls="--", label=f"Eşik {secilen:.2f}")
    axes[2].set_yscale("log")
    axes[2].set_title("Modelin verdiği spam olasılıkları")
    axes[2].set_xlabel("Spam olasılığı")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "spam_filtresi.png", dpi=100)
    print(f"\n✅ Grafik: {CIKTI / 'spam_filtresi.png'}")

    # --- Etkileşimli test ---
    if sys.stdin.isatty():
        print("\n📱 Kendi mesajını test et (çıkmak için boş bırak):")
        while mesaj := input("> ").strip():
            olas = model.predict_proba(vek.transform([mesaj]))[0, 1]
            print(f"   {'🚫 SPAM' if olas > secilen else '✅ NORMAL'} (spam olasılığı %{olas * 100:.1f})")


if __name__ == "__main__":
    main()
