"""
🛠️ Dünya 01 Projesi: Pito'nun Fotoğraf Stüdyosu 📸

1) Bir İstanbul gün batımını SIFIRDAN, sadece NumPy ile çiziyoruz
   (gökyüzü geçişi, güneş, deniz, yansımalar, Kız Kulesi silueti)
2) Filtreler uyguluyoruz. Hepsi döngüsüz, toptan koli işlemleri:
   siyah-beyaz, negatif, parlaklık, ayna, kırpma, bulanıklaştırma, kenar bulma
3) Hepsini tek bir görsele dizip kaydediyoruz → ciktilar/fotograf_studyosu.png

Bu dünyada öğrendiklerin: shape, broadcasting, maskeleme, dilimleme,
axis, np.clip, dtype dönüşümleri
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Ekran açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)

Y, G = 240, 360           # Yükseklik, genişlik (piksel)
UFUK = 140                # Denizin başladığı satır


# ===================== 1) MANZARAYI ÇİZ =====================
def manzara_ciz():
    foto = np.zeros((Y, G, 3), dtype=np.float32)       # (yükseklik, genişlik, RGB), 0-1 arası

    # Gökyüzü: yukarıdan aşağı mor → turuncu geçiş (broadcasting!)
    t = np.linspace(0, 1, UFUK)[:, None]               # (140, 1) → her satır için bir oran
    ust = np.array([0.25, 0.15, 0.45])                 # mor
    alt = np.array([1.00, 0.55, 0.20])                 # turuncu
    foto[:UFUK] = (1 - t)[:, :, None] * ust + t[:, :, None] * alt    # (140,1,1)*(3,) → (140,1,3) → G'ye yayılır

    # Deniz: koyu lacivert, ufka yaklaştıkça açılır
    t2 = np.linspace(0, 1, Y - UFUK)[:, None, None]
    foto[UFUK:] = (1 - t2) * np.array([0.20, 0.25, 0.45]) + t2 * np.array([0.05, 0.08, 0.20])

    # Güneş: merkeze uzaklığı r'den küçük pikseller (maske!)
    satirlar, sutunlar = np.mgrid[0:Y, 0:G]            # Her pikselin koordinatı
    gunes_merkez = (UFUK - 15, 230)
    uzaklik = np.sqrt((satirlar - gunes_merkez[0]) ** 2 + (sutunlar - gunes_merkez[1]) ** 2)
    gunes = (uzaklik < 32) & (satirlar < UFUK)
    foto[gunes] = [1.0, 0.85, 0.35]

    # Güneşin parıltısı: uzaklığa göre azalan sarılık (toptan!)
    parilti = np.exp(-uzaklik / 60)[:, :, None] * np.array([0.5, 0.3, 0.0])
    foto[:UFUK] += parilti[:UFUK]

    # Denizdeki yansıma: güneşin altına titrek bir şerit
    serit = (np.abs(sutunlar - gunes_merkez[1]) < 30 - (satirlar - UFUK) * 0.2) & (satirlar >= UFUK)
    titreme = (np.sin(satirlar * 1.3) > 0.2)
    foto[serit & titreme] = [1.0, 0.7, 0.3]

    # Kız Kulesi silueti: dikdörtgenler + üçgen çatı
    foto[UFUK - 8:UFUK + 2, 70:130] = 0.05              # ada
    foto[UFUK - 45:UFUK - 8, 88:108] = 0.05             # kule gövdesi
    foto[UFUK - 70:UFUK - 45, 94:102] = 0.05            # kule tepesi
    for i in range(12):                                 # külah (bu tek döngüyü affedin 🙂)
        foto[UFUK - 82 + i, 98 - i // 2:98 + i // 2 + 1] = 0.05

    # Martılar
    for (sy, sx) in [(40, 60), (55, 150), (30, 300)]:
        foto[sy, sx - 6:sx] = 0.1
        foto[sy - 2, sx - 8:sx - 5] = 0.1
        foto[sy, sx + 1:sx + 7] = 0.1
        foto[sy - 2, sx + 6:sx + 9] = 0.1

    return np.clip(foto, 0, 1)                         # 0-1 dışına taşanları kırp


# ===================== 2) FİLTRELER =====================
def siyah_beyaz(foto):
    # İnsan gözü yeşile daha duyarlı → ağırlıklı ortalama (axis=2: renk boyutunu ez)
    gri = foto @ np.array([0.299, 0.587, 0.114])       # (Y, G, 3) @ (3,) → (Y, G)
    return np.stack([gri] * 3, axis=2)


def negatif(foto):
    return 1 - foto


def parlaklik(foto, miktar):
    return np.clip(foto + miktar, 0, 1)


def ayna(foto):
    return foto[:, ::-1]                               # Sütunları ters çevir


def kirp(foto):
    return foto[40:200, 150:330]                       # Güneşe yakınlaş


def sepya(foto):
    matris = np.array([[0.393, 0.769, 0.189],
                       [0.349, 0.686, 0.168],
                       [0.272, 0.534, 0.131]])
    return np.clip(foto @ matris.T, 0, 1)              # Her piksel bir matrisle çarpılıyor


def kaydir_topla(gri, cekirdek):
    """2D konvolüsyon: çekirdeği resmin üstünde kaydırıp ağırlıklı toplar.
    Döngü sadece çekirdeğin hücreleri üzerinde (3x3=9 tur), pikseller üzerinde DEĞİL."""
    k = cekirdek.shape[0] // 2
    dolgulu = np.pad(gri, k, mode="edge")
    sonuc = np.zeros_like(gri)
    for i in range(cekirdek.shape[0]):
        for j in range(cekirdek.shape[1]):
            sonuc += cekirdek[i, j] * dolgulu[i:i + gri.shape[0], j:j + gri.shape[1]]
    return sonuc


def bulanik(foto):
    cekirdek = np.ones((5, 5)) / 25                    # 5x5 ortalama filtresi
    return np.stack([kaydir_topla(foto[:, :, c], cekirdek) for c in range(3)], axis=2)


def kenar_bul(foto):
    gri = siyah_beyaz(foto)[:, :, 0]
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)  # Dikey kenarlar
    gx = kaydir_topla(gri, sobel_x)
    gy = kaydir_topla(gri, sobel_x.T)                  # Yatay kenarlar
    buyukluk = np.sqrt(gx ** 2 + gy ** 2)
    buyukluk = buyukluk / buyukluk.max()
    return np.stack([buyukluk] * 3, axis=2)


# ===================== 3) STÜDYO =====================
def main():
    foto = manzara_ciz()
    print(f"🖼️ Manzara çizildi: shape={foto.shape}, dtype={foto.dtype}, "
          f"{foto.size:,} sayıdan oluşuyor")
    print(f"   Sol üst piksel (gökyüzü): {foto[0, 0].round(2)} | Güneş merkezi: {foto[125, 230].round(2)}")

    filtreler = [
        ("Orijinal", foto),
        ("Siyah-Beyaz", siyah_beyaz(foto)),
        ("Negatif", negatif(foto)),
        ("Parlak (+0.25)", parlaklik(foto, 0.25)),
        ("Ayna", ayna(foto)),
        ("Kırpma", kirp(foto)),
        ("Sepya", sepya(foto)),
        ("Bulanık (5x5)", bulanik(foto)),
        ("Kenar Bulma (Sobel)", kenar_bul(foto)),
    ]

    fig, eksenler = plt.subplots(3, 3, figsize=(12, 8.5))
    for eksen, (ad, resim) in zip(eksenler.ravel(), filtreler):
        eksen.imshow(np.clip(resim, 0, 1))
        eksen.set_title(f"{ad}  {resim.shape[:2]}", fontsize=10)
        eksen.axis("off")
    fig.suptitle("Pito'nun Fotoğraf Stüdyosu: Hepsi NumPy!", fontsize=14)
    plt.tight_layout()
    hedef = CIKTI / "fotograf_studyosu.png"
    fig.savefig(hedef, dpi=110)
    print(f"✅ Kaydedildi: {hedef}")

    # Biraz da istatistik
    print("\n📊 Renk kanalı ortalamaları (R, G, B):", foto.mean(axis=(0, 1)).round(3))
    yer = np.unravel_index(foto.sum(axis=2).argmax(), foto.shape[:2])
    print(f"   En parlak piksel (satır, sütun): {tuple(int(i) for i in yer)}")
    print(f"   Siluet (çok karanlık) piksel oranı: %{(foto.max(axis=2) < 0.1).mean() * 100:.1f}")


if __name__ == "__main__":
    main()
