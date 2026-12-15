"""📒 Dünya 02: Muhtarlık Defteri (Pandas)"""
import numpy as np
import pandas as pd

pd.set_option("display.width", 120)
print("📒 SAADET HANIM'IN MUHTARLIK DEFTERİ\n")

# --- DataFrame oluşturma ---
df = pd.DataFrame({
    "ad": ["Ayşe", "Mehmet", "Zeynep", "Ali", "Fatma", "Can", "Elif", "Mehmet"],
    "yas": ["35", "42", "otuz", "51", None, "19", "67", "42"],
    "sokak": ["Lale Sk.", " lale sokak", "Gül Sk.", "GÜL SOKAK ", "Nar Sk.", "Lale Sk.", "Gül Sk.", " lale sokak"],
    "aidat_odendi": [True, False, True, True, False, True, False, False],
    "gelir": [32000, 54000, np.nan, 41000, 28000, np.nan, 18000, 54000],
})
print("🫠 Ham veri:\n", df, "\n")

# --- İlk bakış ---
print("📐 shape:", df.shape)
print("🕳️ Boş değerler:\n", df.isna().sum().to_string(), "\n")
df.info()

# --- Temizlik ---
print("\n🧹 TEMİZLİK")
df["yas"] = pd.to_numeric(df["yas"], errors="coerce")          # "otuz" → NaN
print("  Yaş sayıya çevrildi, çevrilemeyen:", df["yas"].isna().sum())

df["sokak"] = (
    df["sokak"].str.strip().str.lower()
    .str.replace(" sk.", " sokak", regex=False)
    .str.title()
)
print("  Sokaklar:", df["sokak"].unique())

once = len(df)
df = df.drop_duplicates()
print(f"  Tekrarlar silindi: {once} → {len(df)}")

df["yas"] = df["yas"].fillna(df["yas"].median())
df["gelir"] = df["gelir"].fillna(df.groupby("sokak")["gelir"].transform("mean"))
print("  Boşlar dolduruldu. Kalan boş:", int(df.isna().sum().sum()))

# --- Seçmek ---
print("\n🎯 30 yaş üstü ve Lale Sokak'ta oturanlar:")
print(df[(df["yas"] > 30) & (df["sokak"] == "Lale Sokak")][["ad", "yas"]])
print("\n🎯 loc / iloc:", df.loc[0, "ad"], "|", df.iloc[-1]["ad"])

# --- Yeni sütunlar ---
df["dogum_yili"] = 2026 - df["yas"].astype(int)
df["yas_grubu"] = pd.cut(df["yas"], bins=[0, 18, 35, 65, 120], labels=["çocuk", "genç", "yetişkin", "yaşlı"])
df["gelir_sinifi"] = np.where(df["gelir"] > 40_000, "yüksek", "normal")
print("\n🧮 Yeni sütunlar:\n", df[["ad", "yas", "dogum_yili", "yas_grubu", "gelir_sinifi"]])

# --- groupby ---
print("\n📊 Sokak raporu:")
rapor = df.groupby("sokak").agg(
    kisi=("ad", "count"),
    ort_yas=("yas", "mean"),
    ort_gelir=("gelir", "mean"),
    borclu=("aidat_odendi", lambda x: int((~x).sum())),
).round(1)
print(rapor)

print("\n🔀 Çapraz tablo (sokak x yaş grubu):")
print(pd.crosstab(df["sokak"], df["yas_grubu"]))

# --- merge ---
odemeler = pd.DataFrame({"ad": ["Ayşe", "Ali", "Can"], "son_odeme": ["2026-11-03", "2026-10-15", "2026-11-28"]})
birlesik = df[["ad", "sokak"]].merge(odemeler, on="ad", how="left")
print("\n🔗 Ödeme kayıtlarıyla birleşim (left):\n", birlesik)

# --- Sıralama ---
print("\n🔝 En yüksek gelirli 3 kişi:")
print(df.sort_values("gelir", ascending=False).head(3)[["ad", "gelir"]])
