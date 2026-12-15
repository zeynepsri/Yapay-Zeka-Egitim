"""
Modeli eğitip "dükkâna" hazır hale getirir:  python egit.py
Çıktı: modeller/ev_fiyati.joblib  (model + kimlik kartı)
"""
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from veri import ILCE_M2_FIYATI, OZELLIKLER, veri_uret

VARSAYILAN_YOL = Path(__file__).parent / "modeller" / "ev_fiyati.joblib"
SURUM = "1.0.0"


def egit(yol=VARSAYILAN_YOL, n=3000):
    df = veri_uret(n)
    X, y = df[OZELLIKLER], df["fiyat"]
    X_e, X_t, y_e, y_t = train_test_split(X, y, test_size=0.2, random_state=0)

    on_isleme = ColumnTransformer([("ilce", OneHotEncoder(handle_unknown="ignore"), ["ilce"])], remainder="passthrough")
    model = TransformedTargetRegressor(                       # log(fiyat) öğren, TL olarak geri ver
        regressor=Pipeline([("on_isleme", on_isleme), ("model", HistGradientBoostingRegressor(random_state=0))]),
        func=np.log, inverse_func=np.exp)
    model.fit(X_e, y_e)
    tahmin = model.predict(X_t)
    metrikler = {"r2": round(r2_score(y_t, tahmin), 4), "ortalama_yuzde_hata": round(mean_absolute_percentage_error(y_t, tahmin), 4)}

    paket = {                                                 # 🪪 modelin kimlik kartı
        "model": model,
        "surum": SURUM,
        "egitim_tarihi": datetime.now().isoformat(timespec="seconds"),
        "ozellikler": OZELLIKLER,
        "ilceler": list(ILCE_M2_FIYATI),
        "metrikler": metrikler,
        "egitim_araliklari": {k: [float(X_e[k].min()), float(X_e[k].max())] for k in ["m2", "oda", "bina_yasi", "kat", "metro_mesafe_m"]},
        "egitim_ortalamalari": {k: float(X_e[k].mean()) for k in ["m2", "bina_yasi", "metro_mesafe_m"]},
    }
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paket, yol)
    return paket


if __name__ == "__main__":
    t0 = time.perf_counter()
    p = egit()
    print(f"✅ Model v{p['surum']} eğitildi ve kaydedildi: {VARSAYILAN_YOL}")
    print(f"   R² {p['metrikler']['r2']}, ortalama yüzde hata %{p['metrikler']['ortalama_yuzde_hata'] * 100:.1f} | {time.perf_counter() - t0:.1f} sn")
