"""
🛠️ Dünya 02 Projesi: Mahalle Anketi Temizliği 🏘️

1) Saadet Hanım'ın dağınık defterini üretiyoruz (1200 satır, gerçekçi hatalarla)
2) Adım adım temizliyoruz, her adımda bir "temizlik raporu" basıyoruz
3) Belediyenin istediği raporu hazırlıyoruz
4) Ham ve temiz veriyi veri/ klasörüne kaydediyoruz

Bu dünyada öğrendiklerin: read_csv/to_csv, info, isna, to_numeric, .str,
drop_duplicates, fillna, transform, pd.cut, groupby/agg, crosstab
"""
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 120)
VERI = Path(__file__).parent / "veri"
VERI.mkdir(exist_ok=True)
rng = np.random.default_rng(7)

SOKAKLAR = ["Lale Sokak", "Gül Sokak", "Nar Sokak", "Atatürk Caddesi", "Çınar Sokak"]
ADLAR = ["Ayşe", "Mehmet", "Zeynep", "Ali", "Fatma", "Mustafa", "Elif", "Hüseyin", "Emine",
         "Can", "Deniz", "Burak", "Selin", "Emre", "Hatice", "Kemal", "Merve", "Oğuz"]
SOYADLAR = ["Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Yıldız", "Aydın", "Öztürk", "Arslan", "Doğan"]
YAZI_ILE = {25: "yirmi beş", 30: "otuz", 35: "otuz beş", 40: "kırk", 50: "elli"}


# ======================= 1) KİRLİ DEFTERİ ÜRET =======================
def sokagi_boz(sokak):
    """Herkes sokağı kendi bildiği gibi yazmış."""
    secim = rng.integers(0, 6)
    if secim == 0:
        return sokak.upper() + " "
    if secim == 1:
        return " " + sokak.lower()
    if secim == 2:
        return sokak.replace("Sokak", "Sk.").replace("Caddesi", "Cad.")
    if secim == 3:
        return sokak.replace("ü", "u").replace("ç", "c").replace("Ç", "C").replace("ı", "i")
    return sokak


def kirli_defter_uret(n=1150):
    yas = rng.normal(42, 17, n).clip(1, 95).round().astype(int)
    sokak = rng.choice(SOKAKLAR, n, p=[0.25, 0.2, 0.15, 0.3, 0.1])
    gelir = (rng.lognormal(10.4, 0.45, n) * (1 + (yas > 25) * 0.4)).round(-2)
    odeme_olasiligi = 0.55 + 0.3 * (gelir > 35_000)
    df = pd.DataFrame({
        "sakin_id": np.arange(1001, 1001 + n),
        "ad_soyad": [f"{rng.choice(ADLAR)} {rng.choice(SOYADLAR)}" for _ in range(n)],
        "yas": yas.astype(object),
        "sokak": [sokagi_boz(s) for s in sokak],
        "hane_kisi": rng.integers(1, 7, n),
        "aylik_gelir": gelir,
        "aidat_odendi": np.where(rng.random(n) < odeme_olasiligi, "evet", "hayır"),
        "kayit_tarihi": pd.to_datetime("2016-01-01") + pd.to_timedelta(rng.integers(0, 3650, n), unit="D"),
    })
    df["kayit_tarihi"] = df["kayit_tarihi"].dt.strftime("%d.%m.%Y")

    # --- Kirlilik ekle ---
    for i in rng.choice(n, 25, replace=False):                     # Yazıyla yaş
        df.at[i, "yas"] = YAZI_ILE[rng.choice(list(YAZI_ILE))]
    for i in rng.choice(n, 40, replace=False):                     # Boş yaş
        df.at[i, "yas"] = None
    for i in rng.choice(n, 6, replace=False):                      # Saçma yaş
        df.at[i, "yas"] = int(rng.choice([250, 0, -3, 999]))
    df.loc[rng.choice(n, 110, replace=False), "aylik_gelir"] = np.nan        # Söylemek istemeyenler
    df.loc[rng.choice(n, 15, replace=False), "aidat_odendi"] = "Evet "       # Tutarsız yazım
    df.loc[rng.choice(n, 10, replace=False), "aidat_odendi"] = "E"
    tekrarlar = df.sample(50, random_state=1)                      # Aynı kişi iki kez yazılmış
    return pd.concat([df, tekrarlar]).sample(frac=1, random_state=2).reset_index(drop=True)


# ======================= 2) TEMİZLİK =======================
def adim(baslik, df_once, df_sonra, not_=""):
    print(f"  {'✅':<2} {baslik:<38} {len(df_once):>5} → {len(df_sonra):>5} satır  {not_}")


def temizle(ham):
    df = ham.copy()
    print("🧹 TEMİZLİK RAPORU")

    once = df
    df = df.drop_duplicates(subset=["sakin_id"])
    adim("Tekrar eden kayıtlar silindi", once, df)

    yazili = df["yas"].map(lambda v: isinstance(v, str) and not v.strip().lstrip("-").isdigit())
    tersi = {v: k for k, v in YAZI_ILE.items()}
    df["yas"] = df["yas"].replace(tersi)
    df["yas"] = pd.to_numeric(df["yas"], errors="coerce")
    adim("Yazıyla yazılmış yaşlar sayıya çevrildi", df, df, f"({int(yazili.sum())} kurtarıldı)")

    sacma = ~df["yas"].between(1, 110) & df["yas"].notna()
    df.loc[sacma, "yas"] = np.nan
    adim("Mantıksız yaşlar boşaltıldı", df, df, f"({int(sacma.sum())} tane: 250, 999, -3...)")

    bos_yas = df["yas"].isna().sum()
    df["yas"] = df["yas"].fillna(df["yas"].median()).astype(int)
    adim("Boş yaşlar medyan ile dolduruldu", df, df, f"({int(bos_yas)} tane)")

    farkli_once = df["sokak"].nunique()
    # 🪤 Türkçe "I" tuzağı: "ÇINAR".lower() → "çinar" olur (ı değil i!). Onu da düzeltiyoruz.
    duzeltme = {"çinar": "çınar", "cinar": "çınar", "gul": "gül", "ataturk": "atatürk",
                " sk.": " sokak", " cad.": " caddesi"}
    s = df["sokak"].str.strip().str.lower()
    for eski, yeni in duzeltme.items():
        s = s.str.replace(eski, yeni, regex=False)
    df["sokak"] = s.str.title()
    adim("Sokak adları birleştirildi", df, df, f"({farkli_once} farklı yazım → {df['sokak'].nunique()})")

    df["aidat_odendi"] = df["aidat_odendi"].str.strip().str.lower().isin(["evet", "e"])
    adim("Aidat bilgisi True/False yapıldı", df, df)

    df["gelir_bilinmiyor"] = df["aylik_gelir"].isna()
    bos_gelir = int(df["gelir_bilinmiyor"].sum())
    df["aylik_gelir"] = df["aylik_gelir"].fillna(df.groupby("sokak")["aylik_gelir"].transform("median"))
    adim("Boş gelirler sokak medyanıyla dolduruldu", df, df, f"({bos_gelir} tane)")

    df["kayit_tarihi"] = pd.to_datetime(df["kayit_tarihi"], format="%d.%m.%Y")
    adim("Tarihler gerçek tarih türüne çevrildi", df, df)

    df["yas_grubu"] = pd.cut(df["yas"], [0, 17, 35, 65, 120], labels=["çocuk", "genç", "yetişkin", "yaşlı"])
    df["kisi_basi_gelir"] = (df["aylik_gelir"] / df["hane_kisi"]).round()
    return df


# ======================= 3) BELEDİYE RAPORU =======================
def rapor(df):
    print("\n📋 BELEDİYE RAPORU")
    print("═" * 70)
    ozet = df.groupby("sokak").agg(
        sakin=("sakin_id", "count"),
        ort_yas=("yas", "mean"),
        medyan_gelir=("aylik_gelir", "median"),
        aidat_orani=("aidat_odendi", "mean"),
    ).sort_values("sakin", ascending=False)
    ozet["ort_yas"] = ozet["ort_yas"].round(1)
    ozet["aidat_orani"] = (ozet["aidat_orani"] * 100).round(0).astype(int).astype(str) + "%"
    print(ozet.to_string())

    print("\n👥 Yaş gruplarının sokaklara dağılımı:")
    print(pd.crosstab(df["sokak"], df["yas_grubu"], margins=True, margins_name="TOPLAM").to_string())

    gelir_dilimi = pd.qcut(df["aylik_gelir"], 4, labels=["En düşük %25", "Alt-orta", "Üst-orta", "En yüksek %25"])
    print("\n💰 Gelir dilimine göre aidat ödeme oranı:")
    for dilim, oran in df.groupby(gelir_dilimi, observed=True)["aidat_odendi"].mean().items():
        print(f"  {dilim:<15} {'█' * int(oran * 30):<30} %{oran * 100:.0f}")

    yillik = df.groupby(df["kayit_tarihi"].dt.year)["sakin_id"].count()
    print("\n📅 Yıllara göre yeni kayıt:", {int(k): int(v) for k, v in yillik.items()})

    print("\n🔍 Muhtar için 3 bulgu:")
    en_borclu = df.groupby("sokak")["aidat_odendi"].mean().idxmin()
    print(f"  1. Aidat ödeme oranı en düşük sokak: {en_borclu}")
    print(f"  2. Mahallede {int((df['yas_grubu'] == 'yaşlı').sum())} yaşlı sakin var "
          f"(%{(df['yas_grubu'] == 'yaşlı').mean() * 100:.0f}). Sağlık ziyaretleri için liste hazır.")
    print(f"  3. Gelirini söylemeyenlerin aidat ödeme oranı: "
          f"%{df[df['gelir_bilinmiyor']]['aidat_odendi'].mean() * 100:.0f} "
          f"(söyleyenlerde %{df[~df['gelir_bilinmiyor']]['aidat_odendi'].mean() * 100:.0f})")


def main():
    ham = kirli_defter_uret()
    ham.to_csv(VERI / "kirli_defter.csv", index=False)
    print(f"🫠 Kirli defter üretildi: {ham.shape[0]} satır, {ham.shape[1]} sütun\n")
    print(ham.head(6).to_string(), "\n")

    # Gerçek hayattaki gibi CSV'den okuyarak başlayalım
    ham = pd.read_csv(VERI / "kirli_defter.csv")
    print("🕳️ Sütun başına boş değer:", ham.isna().sum()[ham.isna().sum() > 0].to_dict())
    print("🏷️ Sokak yazımları (ilk 8):", list(ham["sokak"].unique()[:8]), "\n")

    temiz = temizle(ham)
    temiz.to_csv(VERI / "temiz_defter.csv", index=False)
    print(f"\n✨ Temiz defter: {temiz.shape[0]} satır, kalan boş değer: {int(temiz.isna().sum().sum())}")
    rapor(temiz)
    print(f"\n💾 Kaydedildi: {VERI / 'kirli_defter.csv'} ve {VERI / 'temiz_defter.csv'}")


if __name__ == "__main__":
    main()
