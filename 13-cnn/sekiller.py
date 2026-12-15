"""🔺 Sentetik şekil veri seti üretici.

5 sınıf: daire, kare, üçgen, yıldız, artı
Her resim 32x32 gri, rastgele boyut / konum / açı / kalınlık / gürültü ile.

    X, y = sekil_veri_seti(n=1000)        # X: (n, 1, 32, 32) float32 [0, 1], y: (n,) int
    X, y = sekil_veri_seti(n=500, konum="kose")   # sadece köşelerde (kaydırma testi için)
"""
from __future__ import annotations

import numpy as np

SINIFLAR = ["daire", "kare", "üçgen", "yıldız", "artı"]
BOYUT = 32


def _cokgen_icinde(px, py, koseler):
    """Noktaların bir çokgenin içinde olup olmadığını döndürür (ray casting, vektörel)."""
    icinde = np.zeros(px.shape, dtype=bool)
    n = len(koseler)
    for i in range(n):
        x1, y1 = koseler[i]
        x2, y2 = koseler[(i + 1) % n]
        kesisim = ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-12) + x1)
        icinde ^= kesisim
    return icinde


def _sekil_ciz(sinif: int, cx, cy, r, aci, rng) -> np.ndarray:
    yy, xx = np.mgrid[0:BOYUT, 0:BOYUT].astype(np.float32)
    # Koordinatları şeklin merkezine göre döndür
    dx, dy = xx - cx, yy - cy
    c, s = np.cos(aci), np.sin(aci)
    rx, ry = c * dx + s * dy, -s * dx + c * dy

    if sinif == 0:                                           # daire
        maske = rx ** 2 + ry ** 2 <= r ** 2
    elif sinif == 1:                                         # kare
        k = r * 0.85
        maske = (np.abs(rx) <= k) & (np.abs(ry) <= k)
    elif sinif == 2:                                         # üçgen
        koseler = [(r * np.cos(a), r * np.sin(a)) for a in np.deg2rad([-90, 30, 150])]
        maske = _cokgen_icinde(rx, ry, koseler)
    elif sinif == 3:                                         # yıldız
        koseler = []
        for i in range(10):
            yaricap = r if i % 2 == 0 else r * 0.45
            a = np.deg2rad(-90 + i * 36)
            koseler.append((yaricap * np.cos(a), yaricap * np.sin(a)))
        maske = _cokgen_icinde(rx, ry, koseler)
    else:                                                    # artı
        kalinlik = r * rng.uniform(0.25, 0.38)
        maske = ((np.abs(rx) <= kalinlik) & (np.abs(ry) <= r)) | ((np.abs(ry) <= kalinlik) & (np.abs(rx) <= r))

    resim = maske.astype(np.float32)
    if rng.random() < 0.4:                                   # bazen sadece dış çizgi
        ic = np.zeros_like(resim)
        ic[1:-1, 1:-1] = resim[:-2, 1:-1] * resim[2:, 1:-1] * resim[1:-1, :-2] * resim[1:-1, 2:]
        resim = resim - ic * (rng.random() < 0.9)
    return resim


def sekil_veri_seti(n: int = 1000, konum: str = "her_yer", tohum: int = 0, gurultu: float = 0.15):
    """konum: 'her_yer' | 'merkez' (sadece ortada) | 'kose' (sadece köşelerde)"""
    rng = np.random.default_rng(tohum)
    X = np.zeros((n, 1, BOYUT, BOYUT), dtype=np.float32)
    y = rng.integers(0, len(SINIFLAR), n)
    for i in range(n):
        r = rng.uniform(5, 9) if konum != "her_yer" else rng.uniform(5, 12)
        if konum == "merkez":
            cx, cy = rng.uniform(14, 18, 2)
        elif konum == "kose":
            cx = rng.choice([r + 0.5, BOYUT - r - 1.5]) + rng.uniform(-0.5, 0.5)
            cy = rng.choice([r + 0.5, BOYUT - r - 1.5]) + rng.uniform(-0.5, 0.5)
        else:
            cx, cy = rng.uniform(r, BOYUT - r, 2)
        resim = _sekil_ciz(y[i], cx, cy, r, rng.uniform(0, 2 * np.pi), rng)
        resim = resim * rng.uniform(0.6, 1.0) + rng.normal(0, gurultu, resim.shape)
        X[i, 0] = np.clip(resim, 0, 1)
    return X, y


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, y = sekil_veri_seti(25, tohum=1)
    fig, axes = plt.subplots(5, 5, figsize=(7, 7))
    for ax, resim, etiket in zip(axes.ravel(), X, y):
        ax.imshow(resim[0], cmap="gray")
        ax.set_title(SINIFLAR[etiket], fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    from pathlib import Path

    hedef = Path(__file__).parent / "ciktilar" / "sekil_ornekleri.png"
    hedef.parent.mkdir(exist_ok=True)
    fig.savefig(hedef)
    print(f"✅ {hedef} kaydedildi")
