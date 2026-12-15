"""
✏️ Elle çizilmiş gibi görünen şekiller üretir + çizimleri modele hazırlar.

Gerçek el çizimleri toplamak zahmetli. Biz de bilgisayara "titrek elle" çizdiriyoruz:
her şekil rastgele döndürülüyor, büyütülüp küçültülüyor, kaydırılıyor, çizgiler titretiliyor
ve kalem kalınlığı değişiyor. Böylece model her seferinde biraz farklı bir şekil görüyor.

    python cizimler.py          # → ciktilar/cizim_ornekleri.png
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SINIFLAR = ["daire", "kare", "üçgen", "yıldız", "kalp", "ev", "şimşek", "ok", "gülen yüz"]
EMOJILER = {"daire": "⭕", "kare": "⬜", "üçgen": "🔺", "yıldız": "⭐", "kalp": "❤️", "ev": "🏠",
            "şimşek": "⚡", "ok": "➡️", "gülen yüz": "🙂"}
BOYUT = 28          # modelin gördüğü boyut (MNIST gibi)
TUVAL = 128         # çizimin yapıldığı tuval


# ======================= Şekillerin "tarifleri" (koordinatlar -1 ile 1 arası) =======================
def _cember(n=60, merkez=(0, 0), r=1.0, bas=0.0, tur=1.0):
    t = bas + np.linspace(0, 2 * np.pi * tur, n)
    return np.c_[merkez[0] + r * np.cos(t), merkez[1] + r * np.sin(t)]


def _cokgen(koseler):
    k = np.array(koseler, dtype=float)
    return np.vstack([k, k[:1]])


def sekil_tarifi(sinif, rng):
    """Bir şeklin vuruşlarını (stroke) döndürür: her biri (n, 2) boyutlu bir nokta dizisi."""
    if sinif == "daire":
        return [_cember(bas=rng.uniform(0, 2 * np.pi), tur=rng.uniform(1.0, 1.12))]
    if sinif == "kare":
        return [_cokgen([(-1, -1), (1, -1), (1, 1), (-1, 1)])]
    if sinif == "üçgen":
        return [_cokgen([(0, -1), (1, 0.8), (-1, 0.8)])]
    if sinif == "yıldız":                                  # tek vuruşta beş köşeli yıldız
        aci = -np.pi / 2 + np.arange(6) * 4 * np.pi / 5
        return [np.c_[np.cos(aci), np.sin(aci)]]
    if sinif == "kalp":
        t = np.linspace(0, 2 * np.pi, 80)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        return [np.c_[x / 17, y / 17 + 0.1]]
    if sinif == "ev":
        govde = [(-0.8, 0.1), (-0.8, 1), (0.8, 1), (0.8, 0.1)]
        cati = [(-1, 0.15), (0, -1), (1, 0.15)]
        vuruslar = [np.array(govde), np.array(cati)]
        if rng.random() < 0.5:                             # bazen kapı da çizilir
            vuruslar.append(np.array([(-0.2, 1), (-0.2, 0.5), (0.2, 0.5), (0.2, 1)]))
        return vuruslar
    if sinif == "şimşek":
        return [np.array([(0.3, -1), (-0.5, 0.1), (0.1, 0.1), (-0.3, 1), (0.6, -0.2), (0.0, -0.2), (0.4, -1)])]
    if sinif == "ok":
        return [np.array([(-1, 0), (1, 0)]), np.array([(0.45, -0.5), (1, 0), (0.45, 0.5)])]
    if sinif == "gülen yüz":
        gozler = [_cember(12, (-0.35, -0.3), 0.08), _cember(12, (0.35, -0.3), 0.08)]
        t = np.linspace(0.15 * np.pi, 0.85 * np.pi, 25)
        agiz = np.c_[0.5 * np.cos(t), 0.15 + 0.4 * np.sin(t)]
        return [_cember(bas=rng.uniform(0, 2 * np.pi))] + gozler + [agiz]
    raise ValueError(sinif)


# ======================= "Titrek el" =======================
def _yeniden_ornekle(vurus, adim=0.04):
    """Noktaları sıklaştır ki titreme düzgün dağılsın."""
    parcalar = [vurus[:1]]
    for a, b in zip(vurus[:-1], vurus[1:]):
        n = max(int(np.linalg.norm(b - a) / adim), 1)
        parcalar.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(parcalar)


def _titret(vurus, rng, siddet):
    v = _yeniden_ornekle(vurus)
    gurultu = rng.normal(0, siddet, v.shape)
    cekirdek = np.ones(9) / 9                                # düzgün, el gibi dalgalanma
    gurultu = np.c_[np.convolve(gurultu[:, 0], cekirdek, "same"), np.convolve(gurultu[:, 1], cekirdek, "same")]
    return v + gurultu * 3


def ciz(sinif, rng):
    """Bir şekli TUVAL×TUVAL boyutunda, siyah zemin üstüne beyaz çizgiyle çizer (PIL resmi)."""
    aci = rng.uniform(-0.3, 0.3)
    if sinif == "ok":                                        # ok her yöne bakabilir
        aci += rng.choice([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    olcek = rng.uniform(0.55, 0.95) * np.array([rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)])
    kayma = rng.uniform(-0.15, 0.15, 2)
    donme = np.array([[np.cos(aci), -np.sin(aci)], [np.sin(aci), np.cos(aci)]])
    kalinlik = int(rng.integers(3, 12))
    resim = Image.new("L", (TUVAL, TUVAL), 0)
    kalem = ImageDraw.Draw(resim)
    vuruslar = [(_titret(v, rng, siddet=rng.uniform(0.005, 0.02)) @ donme.T) * olcek + kayma
                for v in sekil_tarifi(sinif, rng)]
    tasma = max(np.abs(v).max() for v in vuruslar)
    if tasma > 0.92:                                         # tuvalden taşmasın
        vuruslar = [v * 0.92 / tasma for v in vuruslar]
    for v in vuruslar:
        piksel = (v + 1) / 2 * (TUVAL - 1)
        kalem.line([tuple(p) for p in piksel], fill=255, width=kalinlik, joint="curve")
    return resim


# ======================= Ortak ön işleme (eğitimde de, uygulamada da AYNI!) =======================
def on_isle(resim):
    """
    Herhangi bir çizimi modelin beklediği hale getirir:
    gri ton → (gerekirse) renkleri ters çevir → çizimin etrafını kırp → kareye tamamla → 28×28 → 0-1 arası.
    Böylece çizimin tuvalin neresinde, ne büyüklükte olduğu fark etmez.
    """
    if resim.mode in ("RGBA", "LA"):                         # şeffaf arka planı siyaha yasla
        zemin = Image.new("RGBA", resim.size, (0, 0, 0, 255))
        resim = Image.alpha_composite(zemin, resim.convert("RGBA"))
    a = np.asarray(resim.convert("L"), dtype=np.float32)
    if np.median(a) > 127:                                   # beyaz kâğıda siyah kalem → ters çevir
        a = 255 - a
    satirlar, sutunlar = np.where(a > 40)
    if len(satirlar) == 0:
        return np.zeros((BOYUT, BOYUT), dtype=np.float32)    # boş tuval
    a = a[satirlar.min():satirlar.max() + 1, sutunlar.min():sutunlar.max() + 1]
    h, w = a.shape
    kenar = int(max(h, w) * 1.2) + 2                          # biraz boşluk bırak
    kare = np.zeros((kenar, kenar), dtype=np.float32)
    kare[(kenar - h) // 2:(kenar - h) // 2 + h, (kenar - w) // 2:(kenar - w) // 2 + w] = a
    kucuk = Image.fromarray(kare.astype(np.uint8)).resize((BOYUT, BOYUT), Image.LANCZOS)
    return np.asarray(kucuk, dtype=np.float32) / 255.0


def veri_seti(sinif_basina, tohum=0):
    """(X, y): X (n, 28, 28) float32, y (n,) int64"""
    rng = np.random.default_rng(tohum)
    X, y = [], []
    for i, s in enumerate(SINIFLAR):
        for _ in range(sinif_basina):
            X.append(on_isle(ciz(s, rng)))
            y.append(i)
    return np.stack(X), np.array(y, dtype=np.int64)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(len(SINIFLAR), 8, figsize=(10, 11))
    for i, s in enumerate(SINIFLAR):
        for j in range(8):
            ax[i, j].imshow(on_isle(ciz(s, rng)), cmap="gray")
            ax[i, j].axis("off")
        ax[i, 0].set_title(s, fontsize=9, loc="left")
    fig.tight_layout()
    cikti = Path(__file__).parent / "ciktilar"
    cikti.mkdir(exist_ok=True)
    fig.savefig(cikti / "cizim_ornekleri.png", dpi=80)
    print(f"✅ {cikti / 'cizim_ornekleri.png'}")
