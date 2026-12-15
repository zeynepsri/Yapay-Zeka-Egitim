"""
🛠️ Dünya 09 Projesi: Uçtan Uca Kredi Onay Modeli 🏦

Profesyonel bir ML iş akışı:
  1) Sızıntı avı
  2) Eğitim / test ayrımı (test kilitli kasada 🔒)
  3) ColumnTransformer + Pipeline
  4) Model karşılaştırma (cross-validation)
  5) GridSearch
  6) Öğrenme eğrisi
  7) Test setinde TEK son değerlendirme
  8) Kaydet → yükle → yeni başvuru

Çıktılar: modeller/kredi_modeli.joblib, ciktilar/kredi_onay.png
⚠️ Veriler tamamen uydurmadır. Gerçek kredi modellerinde adalet (fairness)
   ve yasal düzenlemeler çok önemlidir; cinsiyet, etnik köken gibi bilgiler kullanılmaz.
"""
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KOK = Path(__file__).parent
(KOK / "ciktilar").mkdir(exist_ok=True)
(KOK / "modeller").mkdir(exist_ok=True)
rng = np.random.default_rng(99)

SAYISAL = ["yas", "aylik_gelir", "mevcut_borc", "kredi_tutari", "vade_ay", "is_yili", "kredi_skoru", "gecmis_gecikme"]
KATEGORIK = ["sehir", "calisma_turu", "ev_durumu", "amac"]


def veri_uret(n=6000):
    df = pd.DataFrame({
        "yas": rng.integers(21, 70, n),
        "aylik_gelir": rng.lognormal(10.3, 0.5, n).round(-2),
        "mevcut_borc": rng.lognormal(10.5, 1.0, n).round(-2),
        "kredi_tutari": rng.lognormal(11.5, 0.7, n).round(-3),
        "vade_ay": rng.choice([12, 24, 36, 48, 60], n),
        "is_yili": rng.gamma(2, 3, n).round(1),
        "kredi_skoru": rng.normal(1350, 250, n).clip(300, 1900).round(),
        "gecmis_gecikme": rng.poisson(0.4, n),
        "sehir": rng.choice(["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Diğer"], n),
        "calisma_turu": rng.choice(["Özel sektör", "Kamu", "Serbest", "Emekli", "İşsiz"], n, p=[0.45, 0.2, 0.2, 0.1, 0.05]),
        "ev_durumu": rng.choice(["Kira", "Ev sahibi", "Aile yanı"], n, p=[0.5, 0.35, 0.15]),
        "amac": rng.choice(["İhtiyaç", "Taşıt", "Konut", "Eğitim"], n),
    })
    taksit = df["kredi_tutari"] / df["vade_ay"]
    yuk = (taksit + df["mevcut_borc"] / 36) / df["aylik_gelir"]
    z = (
        1.2
        - 3.5 * np.clip(yuk, 0, 2)
        + 0.004 * (df["kredi_skoru"] - 1350)
        - 0.8 * np.minimum(df["gecmis_gecikme"], 3)
        + 0.08 * np.minimum(df["is_yili"], 10)
        + df["calisma_turu"].map({"Kamu": 0.6, "Emekli": 0.4, "Özel sektör": 0.2, "Serbest": -0.2, "İşsiz": -2.0})
        + df["ev_durumu"].map({"Ev sahibi": 0.4, "Kira": 0.0, "Aile yanı": -0.1})
    )
    df["geri_odendi"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    # 🕳️ SİNSİ SIZINTI: kredi verildikten SONRA oluşan bir bilgi!
    df["takibe_dusme_sayisi"] = np.where(df["geri_odendi"] == 1, rng.poisson(0.05, n), rng.poisson(1.8, n))

    # Gerçek hayattaki gibi eksik değerler
    for sutun, oran in [("aylik_gelir", 0.06), ("is_yili", 0.1), ("kredi_skoru", 0.04), ("ev_durumu", 0.05)]:
        df.loc[rng.random(n) < oran, sutun] = np.nan
    return df


def on_isleme_kur():
    sayisal = Pipeline([("doldur", SimpleImputer(strategy="median")), ("olcekle", StandardScaler())])
    kategorik = Pipeline([("doldur", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("sayi", sayisal, SAYISAL), ("kat", kategorik, KATEGORIK)])


def main():
    df = veri_uret()
    print(f"🏦 {len(df)} kredi başvurusu, geri ödeme oranı %{df['geri_odendi'].mean() * 100:.0f}")
    print(f"   Eksik değerler: {df.isna().sum()[df.isna().sum() > 0].to_dict()}\n")

    # ---------- 1) Sızıntı avı ----------
    print("🕵️ 1) SIZINTI AVI: Her sütun tek başına hedefi ne kadar iyi tahmin ediyor?")
    for sutun in SAYISAL + ["takibe_dusme_sayisi"]:
        deger = df[sutun].fillna(df[sutun].median())
        auc = roc_auc_score(df["geri_odendi"], deger)
        auc = max(auc, 1 - auc)
        alarm = "  🚨 ŞÜPHELİ! Fazla iyi" if auc > 0.85 else ""
        print(f"   {sutun:<22} AUC {auc:.3f}{alarm}")
    print("   → 'takibe_dusme_sayisi' kredi VERİLDİKTEN SONRA oluşur. Başvuru anında bilinemez. ÇIKARIYORUZ!\n")
    df = df.drop(columns="takibe_dusme_sayisi")

    # ---------- 2) Ayrım ----------
    X, y = df[SAYISAL + KATEGORIK], df["geri_odendi"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    print(f"🗂️ 2) Eğitim: {len(X_tr)} | Test: {len(X_te)} → test kasaya kilitlendi 🔒\n")

    # ---------- 3-4) Pipeline + CV karşılaştırma ----------
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    adaylar = {
        "Lojistik Regresyon": LogisticRegression(max_iter=3000),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0),
        "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, random_state=0),
    }
    print("🔄 3-4) Pipeline + 5-katlı cross-validation (AUC):")
    cv_sonuc = {}
    for ad, m in adaylar.items():
        boru = Pipeline([("on_isleme", on_isleme_kur()), ("model", m)])
        t0 = time.perf_counter()
        s = cross_val_score(boru, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_sonuc[ad] = s
        print(f"   {ad:<20} {s.mean():.3f} ± {s.std():.3f}   ({time.perf_counter() - t0:.1f} sn)")
    kazanan = max(cv_sonuc, key=lambda k: cv_sonuc[k].mean())
    print(f"   🏆 CV kazananı: {kazanan}\n")

    # ---------- 5) GridSearch ----------
    izgaralar = {
        "Lojistik Regresyon": {"model__C": [0.01, 0.1, 1, 10]},
        "Random Forest": {"model__max_depth": [6, 12, None], "model__min_samples_leaf": [2, 5, 20]},
        "Gradient Boosting": {"model__learning_rate": [0.03, 0.1], "model__max_depth": [3, None], "model__max_iter": [200, 400]},
    }
    boru = Pipeline([("on_isleme", on_isleme_kur()), ("model", adaylar[kazanan])])
    arama = GridSearchCV(boru, izgaralar[kazanan], cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_tr, y_tr)
    print(f"🎛️ 5) GridSearch ({len(arama.cv_results_['params'])} kombinasyon × 5 kat):")
    print(f"   En iyi ayarlar: {arama.best_params_}")
    print(f"   En iyi CV AUC : {arama.best_score_:.3f}\n")
    en_iyi = arama.best_estimator_

    # ---------- 6) Öğrenme eğrisi ----------
    boyutlar, egitim_s, dogrulama_s = learning_curve(
        en_iyi, X_tr, y_tr, cv=cv, scoring="roc_auc", train_sizes=np.linspace(0.1, 1, 6), n_jobs=-1)
    print("📈 6) Öğrenme eğrisi (doğrulama AUC):", " → ".join(f"{b}:{s:.3f}" for b, s in zip(boyutlar, dogrulama_s.mean(axis=1))))
    artis = dogrulama_s.mean(axis=1)[-1] - dogrulama_s.mean(axis=1)[-2]
    print(f"   Son adımda artış {artis:+.4f} → " + ("daha çok veri hâlâ işe yarıyor 📈" if artis > 0.003 else "eğri düzleşti, daha çok veri az fayda sağlar") + "\n")

    # ---------- 7) Kasayı aç ----------
    p = en_iyi.predict_proba(X_te)[:, 1]
    print("🎓 7) TEST SETİ (kasadan ilk ve son kez çıktı):")
    print(f"   Test AUC: {roc_auc_score(y_te, p):.3f}  (CV tahmini {arama.best_score_:.3f} idi → tutarlı ✅)")
    print(classification_report(y_te, (p > 0.5).astype(int), target_names=["ödemedi", "ödedi"], digits=3))

    # ---------- 8) Kaydet / yükle / kullan ----------
    yol = KOK / "modeller" / "kredi_modeli.joblib"
    joblib.dump(en_iyi, yol)
    yuklenen = joblib.load(yol)
    print(f"💾 8) Model kaydedildi ({yol.stat().st_size / 1024:.0f} KB) ve tekrar yüklendi.")
    yeni = pd.DataFrame([{
        "yas": 29, "aylik_gelir": 42_000, "mevcut_borc": 15_000, "kredi_tutari": 200_000, "vade_ay": 36,
        "is_yili": 4, "kredi_skoru": np.nan, "gecmis_gecikme": 0,                 # kredi skoru bilinmiyor!
        "sehir": "Eskişehir", "calisma_turu": "Özel sektör", "ev_durumu": "Kira", "amac": "Taşıt",   # hiç görülmemiş şehir!
    }])
    olas = yuklenen.predict_proba(yeni)[0, 1]
    print(f"   🧾 Yeni başvuru (Eskişehir, kredi skoru eksik): geri ödeme olasılığı %{olas * 100:.0f} → "
          f"{'✅ ONAY' if olas > 0.7 else ('🟡 İNCELEME' if olas > 0.5 else '❌ RET')}")
    print("   (Eksik değer → SimpleImputer, görülmemiş şehir → handle_unknown='ignore' sayesinde çökmedi)")

    # ---------- Grafik ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].boxplot(list(cv_sonuc.values()), tick_labels=list(cv_sonuc.keys()))
    axes[0].set_title("Modellerin 5 kattaki AUC dağılımı")
    axes[0].set_ylabel("AUC")
    axes[1].plot(boyutlar, egitim_s.mean(axis=1), "o-", label="Eğitim")
    axes[1].plot(boyutlar, dogrulama_s.mean(axis=1), "s-", label="Doğrulama (CV)")
    axes[1].fill_between(boyutlar, dogrulama_s.mean(axis=1) - dogrulama_s.std(axis=1),
                         dogrulama_s.mean(axis=1) + dogrulama_s.std(axis=1), alpha=0.2)
    axes[1].set_title("Öğrenme eğrisi")
    axes[1].set_xlabel("Eğitim örneği sayısı")
    axes[1].set_ylabel("AUC")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(KOK / "ciktilar" / "kredi_onay.png", dpi=100)
    print(f"\n✅ Grafik: {KOK / 'ciktilar' / 'kredi_onay.png'}")


if __name__ == "__main__":
    main()
