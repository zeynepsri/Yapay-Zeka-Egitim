"""
🛠️ Dünya 03 Projesi: İstanbul'un Bir Yılı 🌦️

1) 365 gün × 24 saatlik gerçekçi bir hava verisi üretiyoruz
   (mevsim döngüsü, gece-gündüz farkı, yağmurlu günler, lodos/poyraz)
2) Pandas ile özetliyoruz
3) Tek sayfalık görsel rapor çiziyoruz → ciktilar/istanbulun_bir_yili.png

Bu dünyada öğrendiklerin: subplots, plot, bar, hist, scatter, boxplot,
imshow + colorbar, annotate, iyi grafik kuralları
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(1453)
AYLAR = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]


def veri_uret():
    zaman = pd.date_range("2026-01-01", periods=365 * 24, freq="h")
    gun = zaman.dayofyear.to_numpy()
    saat = zaman.hour.to_numpy()

    mevsim = 15 - 9.5 * np.cos(2 * np.pi * (gun - 20) / 365)          # Ocak soğuk, Temmuz sıcak
    gunluk = 3.5 * np.sin(2 * np.pi * (saat - 9) / 24)                 # Öğleden sonra en sıcak
    # Günlük hava sistemi: birkaç gün süren sıcak/soğuk dalgalar
    dalga = np.repeat(np.convolve(rng.normal(0, 2.2, 365 + 6), np.ones(7) / 7 * 2, mode="valid"), 24)
    sicaklik = mevsim + gunluk + dalga + rng.normal(0, 0.7, len(zaman))

    # Yağmur: kışın daha olası, günlük karar
    yagmur_olasiligi = 0.32 + 0.2 * np.cos(2 * np.pi * (np.arange(365) - 15) / 365)
    yagmurlu_gun = rng.random(365) < yagmur_olasiligi
    gunluk_yagis = np.where(yagmurlu_gun, rng.gamma(1.6, 5.5, 365), 0)

    nem = np.clip(72 - (sicaklik - 15) * 1.1 + np.repeat(yagmurlu_gun, 24) * 14 + rng.normal(0, 6, len(zaman)), 25, 100)
    ruzgar_yonu = rng.choice(["Poyraz (KD)", "Lodos (GB)", "Diğer"], 365, p=[0.45, 0.2, 0.35])

    saatlik = pd.DataFrame({"zaman": zaman, "sicaklik": sicaklik.round(1), "nem": nem.round()})
    gunluk_df = pd.DataFrame({
        "tarih": pd.date_range("2026-01-01", periods=365, freq="D"),
        "yagis_mm": gunluk_yagis.round(1),
        "ruzgar": ruzgar_yonu,
    })
    return saatlik, gunluk_df


def rapor(saatlik, gunluk_df):
    saatlik["tarih"] = saatlik["zaman"].dt.normalize()
    gun_ozet = saatlik.groupby("tarih").agg(min=("sicaklik", "min"), max=("sicaklik", "max"),
                                            ort=("sicaklik", "mean"), nem=("nem", "mean"))
    gun_ozet = gun_ozet.join(gunluk_df.set_index("tarih"))
    gun_ozet["ay"] = gun_ozet.index.month

    fig = plt.figure(figsize=(16, 11))
    izgara = fig.add_gridspec(3, 3, height_ratios=[1.1, 1, 1])
    fig.suptitle("İstanbul'un Bir Yılı (2026, simülasyon)", fontsize=18, fontweight="bold")

    # 1) Yıllık sıcaklık eğrisi (min-max bandı)
    ax = fig.add_subplot(izgara[0, :])
    ax.fill_between(gun_ozet.index, gun_ozet["min"], gun_ozet["max"], color="tomato", alpha=0.25, label="Günlük min-max")
    ax.plot(gun_ozet.index, gun_ozet["ort"].rolling(7, center=True).mean(), color="darkred", lw=2, label="7 günlük ortalama")
    en_sicak = gun_ozet["max"].idxmax()
    en_soguk = gun_ozet["min"].idxmin()
    ax.annotate(f"En sıcak: {gun_ozet.loc[en_sicak, 'max']:.1f}°C", xy=(en_sicak, gun_ozet.loc[en_sicak, "max"]),
                xytext=(0, 14), textcoords="offset points", ha="center", arrowprops=dict(arrowstyle="->"))
    ax.annotate(f"En soğuk: {gun_ozet.loc[en_soguk, 'min']:.1f}°C", xy=(en_soguk, gun_ozet.loc[en_soguk, "min"]),
                xytext=(40, -10), textcoords="offset points", arrowprops=dict(arrowstyle="->"))
    ax.set_ylim(gun_ozet["min"].min() - 4, gun_ozet["max"].max() + 6)
    ax.set_title("Sıcaklık yıl boyunca: Temmuz-Ağustos zirvede, Ocak-Şubat dipte")
    ax.set_ylabel("°C")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    # 2) Aylık toplam yağış
    ax = fig.add_subplot(izgara[1, 0])
    aylik_yagis = gun_ozet.groupby("ay")["yagis_mm"].sum()
    renkler = ["steelblue" if v >= aylik_yagis.median() else "lightsteelblue" for v in aylik_yagis]
    ax.bar(AYLAR, aylik_yagis.values, color=renkler)
    ax.set_title("Aylık yağış (mm): Kış yağışlı, yaz kurak")
    ax.tick_params(axis="x", rotation=45)

    # 3) Saatlik sıcaklık dağılımı
    ax = fig.add_subplot(izgara[1, 1])
    ax.hist(saatlik["sicaklik"], bins=40, color="orange", edgecolor="white")
    ax.axvline(saatlik["sicaklik"].median(), color="black", ls="--", label=f"medyan {saatlik['sicaklik'].median():.1f}°C")
    ax.set_title("Saatlik sıcaklık dağılımı")
    ax.set_xlabel("°C")
    ax.legend()

    # 4) Sıcaklık - nem ilişkisi
    ax = fig.add_subplot(izgara[1, 2])
    yagmurlu = gun_ozet["yagis_mm"] > 0
    ax.scatter(gun_ozet.loc[~yagmurlu, "ort"], gun_ozet.loc[~yagmurlu, "nem"], alpha=0.6, s=15, color="darkorange", label="Kuru gün")
    ax.scatter(gun_ozet.loc[yagmurlu, "ort"], gun_ozet.loc[yagmurlu, "nem"], alpha=0.6, s=15, color="royalblue", label="Yağmurlu gün")
    kor = gun_ozet["ort"].corr(gun_ozet["nem"])
    ax.set_title(f"Sıcaklık ↑ nem ↓ (korelasyon {kor:+.2f})")
    ax.set_xlabel("Günlük ortalama °C")
    ax.set_ylabel("Nem %")
    ax.legend(loc="upper right")

    # 5) Mevsimlere göre kutu grafiği
    ax = fig.add_subplot(izgara[2, 0])
    mevsim_ad = {12: "Kış", 1: "Kış", 2: "Kış", 3: "İlkbahar", 4: "İlkbahar", 5: "İlkbahar",
                 6: "Yaz", 7: "Yaz", 8: "Yaz", 9: "Sonbahar", 10: "Sonbahar", 11: "Sonbahar"}
    gun_ozet["mevsim"] = gun_ozet["ay"].map(mevsim_ad)
    sira = ["Kış", "İlkbahar", "Yaz", "Sonbahar"]
    ax.boxplot([gun_ozet.loc[gun_ozet["mevsim"] == m, "ort"] for m in sira], tick_labels=sira)
    ax.set_title("Mevsimlere göre günlük ortalama sıcaklık")
    ax.set_ylabel("°C")

    # 6) Ay x saat ısı haritası
    ax = fig.add_subplot(izgara[2, 1])
    tablo = saatlik.pivot_table(index=saatlik["zaman"].dt.month, columns=saatlik["zaman"].dt.hour, values="sicaklik", aggfunc="mean")
    im = ax.imshow(tablo, cmap="RdYlBu_r", aspect="auto")
    ax.set_yticks(range(12), AYLAR)
    ax.set_xticks(range(0, 24, 3), [f"{s:02d}" for s in range(0, 24, 3)])
    ax.set_xlabel("Saat")
    ax.set_title("Ay × saat ortalama sıcaklık")
    fig.colorbar(im, ax=ax, label="°C")

    # 7) Rüzgar yönü
    ax = fig.add_subplot(izgara[2, 2])
    ruzgar = gun_ozet["ruzgar"].value_counts()
    ax.barh(ruzgar.index, ruzgar.values, color=["teal", "slategray", "sandybrown"][: len(ruzgar)])
    ax.set_title("Hakim rüzgar (gün sayısı)")
    ax.invert_yaxis()

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    hedef = CIKTI / "istanbulun_bir_yili.png"
    fig.savefig(hedef, dpi=100)
    plt.close(fig)
    return gun_ozet, hedef


def main():
    saatlik, gunluk_df = veri_uret()
    print(f"🌦️ {len(saatlik):,} saatlik ölçüm üretildi.")
    gun_ozet, hedef = rapor(saatlik, gunluk_df)

    print("\n📺 Pito'nun yayın notları:")
    tam_aylar = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz",
                 "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
    sicak, soguk = gun_ozet["max"].idxmax(), gun_ozet["min"].idxmin()
    print(f"   🌡️ Yılın en sıcak günü: {sicak.day} {tam_aylar[sicak.month - 1]} ({gun_ozet['max'].max():.1f}°C)")
    print(f"   🥶 Yılın en soğuk günü: {soguk.day} {tam_aylar[soguk.month - 1]} ({gun_ozet['min'].min():.1f}°C)")
    print(f"   ☔ Yağmurlu gün sayısı: {(gun_ozet['yagis_mm'] > 0).sum()}")
    print(f"   💧 Toplam yağış: {gun_ozet['yagis_mm'].sum():.0f} mm")
    print(f"   🔗 Sıcaklık-nem korelasyonu: {gun_ozet['ort'].corr(gun_ozet['nem']):+.2f}")
    print(f"\n✅ Rapor kaydedildi: {hedef}")


if __name__ == "__main__":
    main()
