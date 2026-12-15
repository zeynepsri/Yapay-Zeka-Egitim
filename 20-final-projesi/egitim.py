"""
🎓 Çizim tanıyan CNN'i eğitir.

    python egitim.py                       # ~1 dakika (CPU)
    python egitim.py --sinif-basina 3000 --epok 10    # daha uzun

Uygulamada "Yanlış mı? Doğrusunu söyle" ile toplanan GERÇEK çizimler (toplanan/ klasörü)
varsa, onlar da eğitime katılır ve gerçek çizimlerdeki başarı ayrıca ölçülür.

Çıktılar:
    modeller/cizim_cnn.pt        → ağırlıklar + sınıflar + metrikler (tek dosya)
    ciktilar/egitim_raporu.png   → kayıp eğrisi + karışıklık matrisi + yanlış bilinenler
Her eğitim, Dünya 18'deki deney defterine de yazılır (deneyler/ klasörü).
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cizimler import SINIFLAR, veri_seti

KOK = Path(__file__).parent
VARSAYILAN_YOL = KOK / "modeller" / "cizim_cnn.pt"
TOPLANAN = KOK / "toplanan"
sys.path.insert(0, str(KOK.parent / "18-deney-takibi"))     # Dünya 18'in deney defteri


class CizimCNN(nn.Module):
    """Dünya 13'teki karanlık oda: el fenerleri (filtreler) + havuzlama + karar katmanı."""

    def __init__(self, sinif_sayisi=len(SINIFLAR)):
        super().__init__()
        def blok(g, c):
            return nn.Sequential(nn.Conv2d(g, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                                 nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2))
        self.ozellikler = nn.Sequential(blok(1, 32), blok(32, 64), blok(64, 128))   # 28 → 14 → 7 → 3
        self.karar = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 3 * 3, 128), nn.ReLU(),
                                   nn.Dropout(0.3), nn.Linear(128, sinif_sayisi))

    def forward(self, x):
        return self.karar(self.ozellikler(x))


def model_yukle(yol=VARSAYILAN_YOL):
    paket = torch.load(yol, map_location="cpu", weights_only=False)
    model = CizimCNN(len(paket["siniflar"]))
    model.load_state_dict(paket["agirliklar"])
    model.eval()
    return model, paket


def toplananlari_oku(klasor=TOPLANAN):
    """toplanan/<sınıf>/*.png → (X, y). Kullanıcıların gerçek çizimleri."""
    from PIL import Image

    X, y = [], []
    for i, s in enumerate(SINIFLAR):
        for dosya in sorted((Path(klasor) / s).glob("*.png")):
            X.append(np.asarray(Image.open(dosya).convert("L"), dtype=np.float32) / 255.0)
            y.append(i)
    if not X:
        return None, None
    return np.stack(X), np.array(y, dtype=np.int64)


def egit(yol=VARSAYILAN_YOL, sinif_basina=1000, epok=6, tohum=0, rapor=True, defter=True, sessiz=False):
    yaz = (lambda *a, **k: None) if sessiz else print
    torch.manual_seed(tohum)
    t0 = time.perf_counter()
    X, y = veri_seti(sinif_basina, tohum=tohum)
    Xt, yt = veri_seti(max(sinif_basina // 5, 20), tohum=tohum + 1000)     # ayrı tohumla üretilmiş test seti
    Xg, yg = toplananlari_oku()
    gercek_test = None
    if Xg is not None:
        sira = np.random.default_rng(tohum).permutation(len(Xg))
        test_idx, egitim_idx = sira[: len(sira) // 4], sira[len(sira) // 4:]   # gerçeklerin 1/4'ü teste
        gercek_test = (torch.tensor(Xg[test_idx])[:, None], torch.tensor(yg[test_idx]))
        tekrar = max(1, sinif_basina // 50)                                      # az ama değerli: çoğalt
        X = np.concatenate([X] + [Xg[egitim_idx]] * tekrar)
        y = np.concatenate([y] + [yg[egitim_idx]] * tekrar)
        yaz(f"🙋 {len(Xg)} gerçek çizim bulundu: {len(egitim_idx)} tanesi eğitime ({tekrar}× çoğaltılarak), {len(test_idx)} tanesi teste")
    X, Xt = torch.tensor(X)[:, None], torch.tensor(Xt)[:, None]
    y, yt = torch.tensor(y), torch.tensor(yt)
    yaz(f"🖍️ {len(X)} eğitim, {len(Xt)} sentetik test çizimi hazır ({time.perf_counter() - t0:.0f} sn)")

    model = CizimCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    adim_sayisi = epok * ((len(X) + 63) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=adim_sayisi)
    gecmis = []

    deney = None
    if defter:
        try:
            from deney_defteri import Deney
            deney = Deney("cizim-cnn", parametreler={"sinif_basina": sinif_basina, "epok": epok, "tohum": tohum},
                          klasor=KOK / "deneyler").__enter__()
        except ImportError:
            pass

    for e in range(epok):
        model.train()
        toplam = 0.0
        for i in torch.randperm(len(X)).split(64):
            xb = X[i]
            if torch.rand(1) < 0.5:                         # basit veri artırma: biraz kaydır
                xb = torch.roll(xb, shifts=(int(torch.randint(-1, 2, (1,))), int(torch.randint(-1, 2, (1,)))), dims=(2, 3))
            kayip = nn.functional.cross_entropy(model(xb), y[i], label_smoothing=0.05)
            opt.zero_grad()
            kayip.backward()
            opt.step()
            sched.step()
            toplam += kayip.item() * len(i)
        model.eval()
        with torch.no_grad():
            dogruluk = (model(Xt).argmax(1) == yt).float().mean().item()
            gercek = (model(gercek_test[0]).argmax(1) == gercek_test[1]).float().mean().item() if gercek_test and len(gercek_test[1]) else None
        gecmis.append((toplam / len(X), dogruluk))
        if deney:
            deney.olcum_kaydet(epok=e, kayip=gecmis[-1][0], test_dogrulugu=dogruluk, **({"gercek_dogruluk": gercek} if gercek is not None else {}))
        ek = f" | GERÇEK çizimlerde %{gercek * 100:.1f}" if gercek is not None else ""
        yaz(f"   epok {e + 1:>2}/{epok}: kayıp {gecmis[-1][0]:.3f} | sentetik test %{dogruluk * 100:.1f}{ek}")

    with torch.no_grad():
        tahmin = model(Xt).argmax(1)
    karisiklik = np.zeros((len(SINIFLAR), len(SINIFLAR)), dtype=int)
    for g, t in zip(yt.tolist(), tahmin.tolist()):
        karisiklik[g, t] += 1

    paket = {"agirliklar": model.state_dict(), "siniflar": SINIFLAR, "surum": "1.0.0",
             "egitim_tarihi": datetime.now().isoformat(timespec="seconds"),
             "metrikler": {"test_dogrulugu": round(gecmis[-1][1], 4),
                           "gercek_dogruluk": None if gercek is None else round(gercek, 4),
                           "gercek_cizim_sayisi": 0 if Xg is None else len(Xg)}, "karisiklik": karisiklik.tolist(),
             "ayarlar": {"sinif_basina": sinif_basina, "epok": epok, "tohum": tohum}}
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    torch.save(paket, yol)
    if deney:
        deney.sonuc_kaydet(test_dogrulugu=gecmis[-1][1])
        deney.__exit__(None, None, None)
    if rapor:
        rapor_ciz(gecmis, karisiklik, Xt, yt, tahmin)
    if gercek is None:
        yaz("🪤 Sentetik testte başarı çok yüksek olabilir ama asıl sınav İNSAN çizimleri! Uygulamada çiz,")
        yaz("   yanlış bildiklerini 'Doğrusunu söyle' ile düzelt, sonra yeniden eğit: gerçek başarı da ölçülecek.")
    yaz(f"✅ Model kaydedildi: {yol} | toplam {time.perf_counter() - t0:.0f} sn")
    return paket


def rapor_ciz(gecmis, karisiklik, Xt, yt, tahmin):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot([g[0] for g in gecmis], "o-", label="eğitim kaybı")
    ax2 = ax.twinx()
    ax2.plot([g[1] * 100 for g in gecmis], "s-", color="tab:green", label="test doğruluğu %")
    ax.set_xlabel("epok")
    ax.set_title("Eğitim")
    ax2.set_ylim(0, 102)
    ax.legend(loc="upper right")
    ax2.legend(loc="lower right")
    ax = fig.add_subplot(gs[:, 1:])
    oran = karisiklik / karisiklik.sum(1, keepdims=True)
    ax.imshow(oran, cmap="Blues")
    for i in range(len(SINIFLAR)):
        for j in range(len(SINIFLAR)):
            if karisiklik[i, j]:
                ax.text(j, i, karisiklik[i, j], ha="center", va="center", color="white" if oran[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(SINIFLAR)), SINIFLAR, rotation=45)
    ax.set_yticks(range(len(SINIFLAR)), SINIFLAR)
    ax.set_xlabel("modelin tahmini")
    ax.set_ylabel("gerçek")
    ax.set_title("Karışıklık matrisi: kim kiminle karışıyor?")
    yanlis = (tahmin != yt).nonzero().flatten()[:8]
    if len(yanlis) == 0:
        a = fig.add_subplot(gs[1, 0])
        a.axis("off")
        a.text(0.02, 0.5, "Sentetik testte hiç yanlış yok!\n\nAma bu çizimleri de bilgisayar çizdi.\n"
               "Asıl sınav insan çizimleri: uygulamada çiz,\nyanlışları 'Doğrusunu söyle' ile düzelt\nve yeniden eğit.",
               fontsize=11, va="center")
    for k, idx in enumerate(yanlis.tolist()):
        a = fig.add_subplot(gs[1, 0].subgridspec(2, 4)[k // 4, k % 4])
        a.imshow(Xt[idx, 0], cmap="gray")
        a.set_title(f"{SINIFLAR[yt[idx]]}\n→ {SINIFLAR[tahmin[idx]]}", fontsize=8)
        a.axis("off")
    fig.suptitle("Çizim tanıyan CNN: eğitim raporu (altta solda: yanlış bilinenler, gerçek → tahmin)")
    fig.tight_layout()
    (KOK / "ciktilar").mkdir(exist_ok=True)
    fig.savefig(KOK / "ciktilar" / "egitim_raporu.png", dpi=80)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sinif-basina", type=int, default=1000)
    p.add_argument("--epok", type=int, default=6)
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()
    egit(sinif_basina=a.sinif_basina, epok=a.epok, tohum=a.tohum)
