"""
🛠️ Dünya 05 Projesi: İstanbul Ev Fiyatı Tahmincisi 🏙️

1) 3000 evlik gerçekçi bir ilan verisi üret (ilçe, m², oda, yaş, kat, metro, manzara...)
2) Sadece m² ile basit model
3) Tüm özelliklerle model (one-hot + ölçekleme)
4) Katsayılardan "Hüseyin Bey'in kafasındaki hesap"
5) Artık analizi: model nerede yanılıyor?
6) Pito'nun hayalindeki ev

Çıktı: ciktilar/ev_fiyati.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(34)

ILCE_M2_FIYATI = {   # Hayali ama gerçekçi oranlar (TL/m²)
    "Beşiktaş": 115_000, "Sarıyer": 105_000, "Kadıköy": 95_000, "Üsküdar": 78_000,
    "Ataşehir": 70_000, "Bakırköy": 88_000, "Maltepe": 60_000, "Pendik": 42_000,
    "Beylikdüzü": 38_000, "Esenyurt": 28_000,
}


def veri_uret(n=3000):
    ilce = rng.choice(list(ILCE_M2_FIYATI), n)
    m2 = np.clip(rng.normal(105, 30, n), 40, 260).round()
    oda = np.clip((m2 / 32 + rng.normal(0, 0.6, n)).round(), 1, 6).astype(int)
    bina_yasi = rng.integers(0, 50, n)
    kat = rng.integers(-1, 15, n)
    metro_m = rng.gamma(2, 600, n).round(-1)
    deniz = (rng.random(n) < np.where(np.isin(ilce, ["Beşiktaş", "Sarıyer", "Kadıköy", "Üsküdar", "Maltepe"]), 0.25, 0.05)).astype(int)
    site = (rng.random(n) < 0.3).astype(int)

    birim = np.array([ILCE_M2_FIYATI[i] for i in ilce])
    fiyat = (
        m2 * birim
        * (1 - 0.009 * bina_yasi)              # eskidikçe değer kaybı
        * (1 + 0.35 * deniz)                    # deniz manzarası %35
        * (1 + 0.12 * site)                     # site içi %12
        * (1 - 0.00004 * metro_m)               # metrodan uzaklaştıkça
        * np.where(kat <= 0, 0.88, 1.0)         # bodrum / zemin indirimi
        * rng.lognormal(0, 0.12, n)             # pazarlık, ev sahibinin keyfi...
    )
    return pd.DataFrame({
        "ilce": ilce, "m2": m2, "oda": oda, "bina_yasi": bina_yasi, "kat": kat,
        "metro_mesafe_m": metro_m, "deniz_manzarasi": deniz, "site_ici": site,
        "fiyat": fiyat.round(-4),
    })


def main():
    df = veri_uret()
    print(f"🏙️ {len(df)} ilan üretildi. Örnek:")
    print(df.head(5).to_string(index=False))
    print(f"\n   Fiyat aralığı: {df['fiyat'].min() / 1e6:.1f}M – {df['fiyat'].max() / 1e6:.1f}M TL, "
          f"medyan {df['fiyat'].median() / 1e6:.1f}M TL")

    y = df["fiyat"] / 1e6                                  # milyon TL cinsinden çalışalım
    X_hepsi = pd.get_dummies(df.drop(columns="fiyat"), columns=["ilce"], drop_first=True, dtype=int)
    X_tr, X_te, y_tr, y_te = train_test_split(X_hepsi, y, test_size=0.2, random_state=0)

    # --- Model 1: sadece m² ---
    m1 = LinearRegression().fit(X_tr[["m2"]], y_tr)
    t1 = m1.predict(X_te[["m2"]])

    # --- Model 2: her şey ---
    olcek = StandardScaler().fit(X_tr)                     # sadece eğitimden!
    m2_model = LinearRegression().fit(olcek.transform(X_tr), y_tr)
    t2 = m2_model.predict(olcek.transform(X_te))

    # --- Model 3: log(fiyat). Fiyatlar çarpımsal büyüdüğü için log daha uygun ---
    m3 = LinearRegression().fit(olcek.transform(X_tr), np.log(y_tr))
    t3 = np.exp(m3.predict(olcek.transform(X_te)))

    print("\n📊 SONUÇLAR (test verisi, hiç görülmemiş 600 ev)")
    print(f"   {'Model':<32} {'MAE':>10} {'R²':>7}")
    for ad, t in [("1) Sadece m²", t1), ("2) Tüm özellikler", t2), ("3) Tüm özellikler + log(fiyat)", t3)]:
        print(f"   {ad:<32} {mean_absolute_error(y_te, t):>7.2f} M TL {r2_score(y_te, t):>7.3f}")

    # --- Hüseyin Bey'in hesabı: ölçeklenmemiş modelle, yorumlanabilir katsayılar ---
    yorum = LinearRegression().fit(X_tr, np.log(y_tr))
    print("\n🧔 Hüseyin Bey'in kafasındaki hesap (diğer her şey aynıyken):")
    aciklamalar = {
        "m2": "her +10 m²", "oda": "her +1 oda", "bina_yasi": "bina her +10 yaş",
        "kat": "her +1 kat", "metro_mesafe_m": "metroya +500 m uzak",
        "deniz_manzarasi": "deniz manzarası", "site_ici": "site içi",
    }
    carpan = {"m2": 10, "bina_yasi": 10, "metro_mesafe_m": 500}
    for ad, k in zip(X_tr.columns, yorum.coef_):
        if ad in aciklamalar:
            etki = (np.exp(k * carpan.get(ad, 1)) - 1) * 100
            print(f"   {aciklamalar[ad]:<22} → fiyat %{etki:+.1f}")
    ilce_etkileri = sorted(((ad.replace("ilce_", ""), (np.exp(k) - 1) * 100)
                           for ad, k in zip(X_tr.columns, yorum.coef_) if ad.startswith("ilce_")), key=lambda x: -x[1])
    print("   💡 Oda sayısının etkisi neden bu kadar küçük? Çünkü oda sayısı m² ile zaten çok ilişkili.\n"
          "      m² sabitken bir oda fazlası, odaların küçülmesi demek. Model bunu yakaladı!")
    referans = sorted(ILCE_M2_FIYATI)[0]
    print(f"   İlçe farkı ({referans}'e göre): " + ", ".join(f"{i} %{e:+.0f}" for i, e in ilce_etkileri[:4]) + " ...")

    # --- Pito'nun hayalindeki ev ---
    hayal = pd.DataFrame([dict.fromkeys(X_tr.columns, 0)])
    hayal.loc[0, ["m2", "oda", "bina_yasi", "kat", "metro_mesafe_m", "deniz_manzarasi", "site_ici", "ilce_Kadıköy"]] = \
        [95, 3, 10, 4, 400, 1, 0, 1]
    fiyat = np.exp(m3.predict(olcek.transform(hayal)))[0]
    print(f"\n🏡 Pito'nun hayali: Kadıköy, 95 m², 3+1, 10 yaşında, 4. kat, metroya 400 m, deniz manzaralı")
    print(f"   Tahmin: {fiyat:.2f} milyon TL  (MAE'ye göre ±{mean_absolute_error(y_te, t3):.2f} M sapabilir)")

    # --- Grafikler ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    ax.scatter(df["m2"], df["fiyat"] / 1e6, c=df["ilce"].map(ILCE_M2_FIYATI), cmap="viridis", s=8, alpha=0.6)
    xs = np.linspace(40, 260, 10)
    ax.plot(xs, m1.predict(pd.DataFrame({"m2": xs})), color="red", lw=2, label="Model 1: sadece m²")
    ax.set_title("m² ile fiyat (renk = ilçenin m² fiyatı)")
    ax.set_xlabel("m²")
    ax.set_ylabel("Fiyat (M TL)")
    ax.legend()

    ax = axes[0, 1]
    ax.scatter(y_te, t1, s=8, alpha=0.4, label=f"Model 1 (R²={r2_score(y_te, t1):.2f})")
    ax.scatter(y_te, t3, s=8, alpha=0.5, label=f"Model 3 (R²={r2_score(y_te, t3):.2f})")
    sinir = [0, y_te.max()]
    ax.plot(sinir, sinir, "k--", label="Mükemmel tahmin")
    ax.set_title("Gerçek vs Tahmin (çizgiye ne kadar yakın o kadar iyi)")
    ax.set_xlabel("Gerçek fiyat (M TL)")
    ax.set_ylabel("Tahmin (M TL)")
    ax.legend()

    ax = axes[1, 0]
    ax.scatter(t2, y_te - t2, s=8, alpha=0.5, color="orange", label="Model 2 (düz fiyat)")
    ax.scatter(t3, y_te - t3, s=8, alpha=0.5, color="teal", label="Model 3 (log fiyat)")
    ax.axhline(0, color="black")
    ax.set_title("Artıklar: Model 2 pahalı evlerde sistematik hata yapıyor (huni şekli)")
    ax.set_xlabel("Tahmin (M TL)")
    ax.set_ylabel("Gerçek - Tahmin")
    ax.legend()

    ax = axes[1, 1]
    katsayilar = pd.Series(m3.coef_, index=X_tr.columns).sort_values()
    renk = ["crimson" if k < 0 else "seagreen" for k in katsayilar]
    ax.barh(katsayilar.index, katsayilar.values, color=renk)
    ax.set_title("Ölçekli katsayılar: hangi özellik ne kadar etkili?")
    fig.tight_layout()
    hedef = CIKTI / "ev_fiyati.png"
    fig.savefig(hedef, dpi=100)
    print(f"\n✅ Grafik: {hedef}")


if __name__ == "__main__":
    main()
