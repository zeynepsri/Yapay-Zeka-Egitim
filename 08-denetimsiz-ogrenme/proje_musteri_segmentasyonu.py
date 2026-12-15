"""
🛠️ Dünya 08 Projesi: Pito Market Müşteri Segmentasyonu 🛒

1) 3000 müşterilik etiketsiz veri üret (arka planda 5 gizli müşteri tipi var, ama model bilmiyor)
2) Ölçekle → dirsek + siluet ile K seç
3) K-Means ile grupla
4) Her grubun profilini çıkar, otomatik isim ve kampanya öner
5) PCA ile 2D harita

Çıktı: ciktilar/musteri_segmentleri.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(8)
pd.set_option("display.width", 160)

# Gizli müşteri tipleri: (oran, {özellik: (ortalama, sapma)})
TIPLER = {
    "öğrenci":   (0.22, dict(yas=(22, 2.5), aylik_ziyaret=(14, 4), sepet_tl=(140, 50), indirim_orani=(0.65, 0.12),
                             online_orani=(0.55, 0.15), gece_orani=(0.45, 0.12), hafta_sonu_orani=(0.25, 0.1),
                             taze_urun=(0.15, 0.08), atistirmalik=(0.45, 0.1), bebek_urunu=(0.0, 0.01))),
    "aile":      (0.25, dict(yas=(38, 6), aylik_ziyaret=(6, 2), sepet_tl=(1400, 350), indirim_orani=(0.35, 0.12),
                             online_orani=(0.25, 0.12), gece_orani=(0.05, 0.04), hafta_sonu_orani=(0.70, 0.12),
                             taze_urun=(0.40, 0.08), atistirmalik=(0.20, 0.07), bebek_urunu=(0.18, 0.08))),
    "beyaz_yaka": (0.23, dict(yas=(31, 5), aylik_ziyaret=(10, 3), sepet_tl=(420, 120), indirim_orani=(0.15, 0.08),
                              online_orani=(0.80, 0.1), gece_orani=(0.30, 0.1), hafta_sonu_orani=(0.30, 0.1),
                              taze_urun=(0.25, 0.08), atistirmalik=(0.25, 0.08), bebek_urunu=(0.01, 0.02))),
    "emekli":    (0.18, dict(yas=(68, 6), aylik_ziyaret=(18, 5), sepet_tl=(260, 80), indirim_orani=(0.55, 0.12),
                             online_orani=(0.05, 0.05), gece_orani=(0.02, 0.02), hafta_sonu_orani=(0.20, 0.1),
                             taze_urun=(0.55, 0.1), atistirmalik=(0.08, 0.05), bebek_urunu=(0.02, 0.03))),
    "kayip":     (0.12, dict(yas=(40, 12), aylik_ziyaret=(1.2, 0.8), sepet_tl=(300, 150), indirim_orani=(0.4, 0.2),
                             online_orani=(0.4, 0.25), gece_orani=(0.15, 0.1), hafta_sonu_orani=(0.4, 0.2),
                             taze_urun=(0.25, 0.1), atistirmalik=(0.25, 0.1), bebek_urunu=(0.03, 0.05))),
}


def veri_uret(n=3000):
    parcalar, gizli = [], []
    for ad, (oran, ozellikler) in TIPLER.items():
        m = int(n * oran)
        parcalar.append(pd.DataFrame({k: rng.normal(o, s, m) for k, (o, s) in ozellikler.items()}))
        gizli += [ad] * m
    df = pd.concat(parcalar, ignore_index=True)
    oran_sutunlari = [c for c in df.columns if c.endswith("orani") or c in ("taze_urun", "atistirmalik", "bebek_urunu")]
    df[oran_sutunlari] = df[oran_sutunlari].clip(0, 1)
    df["yas"] = df["yas"].clip(16, 90).round()
    df["aylik_ziyaret"] = df["aylik_ziyaret"].clip(0.2, 40).round(1)
    df["sepet_tl"] = df["sepet_tl"].clip(20).round()
    karisik = rng.permutation(len(df))
    return df.iloc[karisik].reset_index(drop=True), np.array(gizli)[karisik]


def grup_ismi(p, genel):
    """Profil ortalamalarına bakarak insan diliyle isim ve kampanya önerir."""
    if p["aylik_ziyaret"] < genel["aylik_ziyaret"] * 0.3:
        return "💤 Kaybolmaya Yüz Tutanlar", "Geri dönüş kuponu: 'Seni özledik, %20 indirim'"
    if p["bebek_urunu"] > 0.08 or p["sepet_tl"] > genel["sepet_tl"] * 2:
        return "👨‍👩‍👧 Hafta Sonu Aileleri", "Cumartesi büyük paket indirimi + ücretsiz otopark"
    if p["yas"] > 55:
        return "👵 Sabahçı Emekliler", "Salı günü taze sebze-meyve indirimi + emekli kartı"
    if p["yas"] < 26:
        return "🎓 Gece Kuşu Öğrenciler", "Gece 22-02 atıştırmalık kampanyası + öğrenci indirimi"
    if p["online_orani"] > 0.6:
        return "💻 Acelesi Olan Beyaz Yakalar", "Ücretsiz hızlı teslimat + hazır yemek önerileri"
    return f"Grup (yaş {p['yas']:.0f})", "Genel kampanya"


def main():
    df, gizli = veri_uret()
    print(f"🛒 {len(df)} müşteri, {df.shape[1]} özellik, etiket YOK. İlk satırlar:")
    print(df.head(4).round(2).to_string(index=False))

    X = StandardScaler().fit_transform(df)              # 🪤 ölçeklemeyi unutma!

    print("\n🎯 K seçimi:")
    ks = list(range(2, 10))
    inertia, siluet = [], []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        inertia.append(km.inertia_)
        siluet.append(silhouette_score(X, km.labels_, sample_size=1500, random_state=0))
        print(f"   K={k}: inertia={km.inertia_:>8.0f}  siluet={siluet[-1]:.3f}")
    en_iyi = max(siluet)
    adaylar = [k for k, sl in zip(ks, siluet) if sl >= en_iyi - 0.01]
    k_sec = max(adaylar)
    print(f"   → Siluet {adaylar} için neredeyse eşit. İş mantığı: pazarlama ekibi daha ayrıntılı\n"
          f"     gruplarla daha isabetli kampanya yapar. Eşit sayılanlardan en ayrıntılısını seçiyoruz: K = {k_sec}")

    km = KMeans(k_sec, n_init=10, random_state=0).fit(X)
    df["segment"] = km.labels_

    genel = df.drop(columns="segment").mean()
    profiller = df.groupby("segment").mean()
    boyut = df["segment"].value_counts().sort_index()

    print("\n📋 SEGMENT PROFİLLERİ")
    isimler = {}
    for seg, p in profiller.iterrows():
        isim, kampanya = grup_ismi(p, genel)
        isimler[seg] = isim
        print(f"\n   {isim}  ({boyut[seg]} müşteri, %{boyut[seg] / len(df) * 100:.0f})")
        print(f"      yaş {p['yas']:.0f} | ayda {p['aylik_ziyaret']:.1f} ziyaret | sepet {p['sepet_tl']:.0f} TL | "
              f"indirim %{p['indirim_orani'] * 100:.0f} | online %{p['online_orani'] * 100:.0f} | "
              f"gece %{p['gece_orani'] * 100:.0f}")
        print(f"      🎁 Kampanya önerisi: {kampanya}")

    # Gizli gerçekle karşılaştır (gerçek hayatta bu imkân yoktur!)
    print(f"\n🕵️ Gizli gerçek tiplerle uyum (Adjusted Rand, 1 = mükemmel): {adjusted_rand_score(gizli, km.labels_):.3f}")
    print(pd.crosstab(pd.Series(gizli, name="gizli tip"), df["segment"].map(isimler).rename("bulunan segment")).to_string())

    # PCA ile harita
    pca = PCA(2).fit(X)
    X2 = pca.transform(X)
    print(f"\n🔦 PCA: 2 bileşen bilginin %{pca.explained_variance_ratio_.sum() * 100:.0f}'ini koruyor")
    yuk = pd.DataFrame(pca.components_.T, index=df.columns[:-1], columns=["PC1", "PC2"])
    print(f"   PC1'i en çok belirleyenler: {', '.join(yuk['PC1'].abs().nlargest(3).index)}")
    print(f"   PC2'yi en çok belirleyenler: {', '.join(yuk['PC2'].abs().nlargest(3).index)}")

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    axes[0].plot(ks, inertia, "o-")
    axes[0].set_title("Dirsek yöntemi")
    axes[0].set_xlabel("K")
    ax2 = axes[0].twinx()
    ax2.plot(ks, siluet, "s--", color="crimson")
    ax2.set_ylabel("siluet", color="crimson")
    axes[0].axvline(k_sec, color="gray", ls=":")

    renkler = plt.cm.tab10(np.arange(k_sec))
    for seg in range(k_sec):
        m = df["segment"] == seg
        etiket = isimler[seg].split(" ", 1)[1]
        axes[1].scatter(X2[m, 0], X2[m, 1], s=6, color=renkler[seg], label=etiket, alpha=0.6)
    merkez2 = pca.transform(km.cluster_centers_)
    axes[1].scatter(merkez2[:, 0], merkez2[:, 1], c="black", marker="X", s=200)
    axes[1].set_title("Müşteri haritası (PCA ile 10 boyut → 2)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(markerscale=3, fontsize=9)

    z = (profiller - genel) / df.drop(columns="segment").std()
    im = axes[2].imshow(z.to_numpy(), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    axes[2].set_yticks(range(k_sec), [isimler[s].split(" ", 1)[1] for s in z.index])
    axes[2].set_xticks(range(z.shape[1]), z.columns, rotation=45, ha="right")
    axes[2].set_title("Segment profilleri (ortalamadan sapma)")
    fig.colorbar(im, ax=axes[2])
    fig.tight_layout()
    fig.savefig(CIKTI / "musteri_segmentleri.png", dpi=90)
    print(f"\n✅ Grafik: {CIKTI / 'musteri_segmentleri.png'}")


if __name__ == "__main__":
    main()
