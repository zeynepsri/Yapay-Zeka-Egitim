"""İstanbul ev ilanı üreticisi (Dünya 5'teki Emlakçı Hüseyin Bey'in verisinin aynısı)."""
import numpy as np
import pandas as pd

ILCE_M2_FIYATI = {   # Hayali ama gerçekçi oranlar (TL/m²)
    "Beşiktaş": 115_000, "Sarıyer": 105_000, "Kadıköy": 95_000, "Üsküdar": 78_000,
    "Ataşehir": 70_000, "Bakırköy": 88_000, "Maltepe": 60_000, "Pendik": 42_000,
    "Beylikdüzü": 38_000, "Esenyurt": 28_000,
}
OZELLIKLER = ["ilce", "m2", "oda", "bina_yasi", "kat", "metro_mesafe_m", "deniz_manzarasi", "site_ici"]


def veri_uret(n=3000, tohum=34):
    rng = np.random.default_rng(tohum)
    ilce = rng.choice(list(ILCE_M2_FIYATI), n)
    m2 = np.clip(rng.normal(105, 30, n), 40, 260).round()
    oda = np.clip((m2 / 32 + rng.normal(0, 0.6, n)).round(), 1, 6).astype(int)
    bina_yasi = rng.integers(0, 50, n)
    kat = rng.integers(-1, 15, n)
    metro_m = rng.gamma(2, 600, n).round(-1)
    deniz = (rng.random(n) < np.where(np.isin(ilce, ["Beşiktaş", "Sarıyer", "Kadıköy", "Üsküdar", "Maltepe"]), 0.25, 0.05)).astype(int)
    site = (rng.random(n) < 0.3).astype(int)
    birim = np.array([ILCE_M2_FIYATI[i] for i in ilce])
    fiyat = (m2 * birim * (1 - 0.009 * bina_yasi) * (1 + 0.35 * deniz) * (1 + 0.12 * site)
             * (1 - 0.00004 * metro_m) * np.where(kat <= 0, 0.88, 1.0) * rng.lognormal(0, 0.12, n))
    return pd.DataFrame({"ilce": ilce, "m2": m2, "oda": oda, "bina_yasi": bina_yasi, "kat": kat,
                         "metro_mesafe_m": metro_m, "deniz_manzarasi": deniz, "site_ici": site,
                         "fiyat": fiyat.round(-4)})
