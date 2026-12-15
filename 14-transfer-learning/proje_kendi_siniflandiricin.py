"""
🛠️ Dünya 14 Projesi: Kendi Fotoğraflarınla Sınıflandırıcı 📸

ImageNet'te eğitilmiş ResNet18'i kendi sınıflarına uyarlar.

Klasör yapısı:
    veri/egitim/<sinif_adi>/*.jpg
    veri/dogrulama/<sinif_adi>/*.jpg

Kullanım:
    python proje_kendi_siniflandiricin.py --veri veri --epoch 8 --strateji dondur
    python proje_kendi_siniflandiricin.py --demo                     # demo veri seti üret ve eğit
    python proje_kendi_siniflandiricin.py --tahmin foto.jpg           # kayıtlı modelle tahmin
    python proje_kendi_siniflandiricin.py --demo --agirliksiz         # internet yoksa (ağırlıksız)

Stratejiler:
    dondur     → gövde donuk, sadece yeni kafa eğitilir (hızlı, az veri)
    ince_ayar  → önce kafa, sonra gövde de çok küçük lr ile eğitilir
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

KOK = Path(__file__).parent
MODEL_YOLU = KOK / "modeller" / "siniflandirici.pt"
CIHAZ = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
ORTALAMA, SAPMA = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ======================= Demo veri: kumaş desenleri =======================
def demo_veri_uret(hedef: Path, sinif_basi=(60, 20), boyut=128, tohum=0):
    rng = np.random.default_rng(tohum)
    desenler = ["cizgili", "puantiyeli", "kareli", "duz"]
    for bolum, adet in zip(["egitim", "dogrulama"], sinif_basi):
        for desen in desenler:
            klasor = hedef / bolum / desen
            klasor.mkdir(parents=True, exist_ok=True)
            for i in range(adet):
                zemin = tuple(int(c) for c in rng.integers(0, 256, 3))
                renk = tuple(int(c) for c in rng.integers(0, 256, 3))
                img = Image.new("RGB", (boyut * 2, boyut * 2), zemin)
                d = ImageDraw.Draw(img)
                aralik = int(rng.integers(14, 34))
                kalin = int(rng.integers(3, aralik // 2))
                if desen == "cizgili":
                    for x in range(0, boyut * 2, aralik):
                        d.rectangle([x, 0, x + kalin, boyut * 2], fill=renk)
                elif desen == "puantiyeli":
                    r = kalin
                    for x in range(0, boyut * 2, aralik):
                        for y in range((x // aralik) % 2 * aralik // 2, boyut * 2, aralik):
                            d.ellipse([x - r, y - r, x + r, y + r], fill=renk)
                elif desen == "kareli":
                    for x in range(0, boyut * 2, aralik):
                        d.rectangle([x, 0, x + kalin, boyut * 2], fill=renk)
                        d.rectangle([0, x, boyut * 2, x + kalin], fill=renk)
                img = img.rotate(float(rng.uniform(0, 180)), resample=Image.BILINEAR)
                img = img.crop((boyut // 2, boyut // 2, boyut * 3 // 2, boyut * 3 // 2))
                gurultu = rng.normal(0, 12, (boyut, boyut, 3))
                img = Image.fromarray(np.clip(np.asarray(img) + gurultu, 0, 255).astype(np.uint8))
                img.save(klasor / f"{desen}_{i:03d}.jpg", quality=90)
    print(f"🧵 Demo veri seti üretildi: {hedef} ({len(desenler)} desen: {', '.join(desenler)})")


# ======================= Model =======================
def model_kur(sinif_sayisi, agirlikli=True):
    agirlik = torchvision.models.ResNet18_Weights.DEFAULT if agirlikli else None
    model = torchvision.models.resnet18(weights=agirlik)
    model.fc = nn.Linear(model.fc.in_features, sinif_sayisi)        # 🔪 kafa değişti
    return model


def govdeyi_dondur(model, dondur=True):
    for ad, p in model.named_parameters():
        p.requires_grad = (not dondur) or ad.startswith("fc.")


def donusumler(boyut=224):
    egitim = transforms.Compose([
        transforms.RandomResizedCrop(boyut, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.3, 0.3, 0.3),
        transforms.ToTensor(),
        transforms.Normalize(ORTALAMA, SAPMA),
    ])
    test = transforms.Compose([
        transforms.Resize(int(boyut * 1.14)),
        transforms.CenterCrop(boyut),
        transforms.ToTensor(),
        transforms.Normalize(ORTALAMA, SAPMA),
    ])
    return egitim, test


def degerlendir(model, yukleyici, sinif_sayisi):
    model.eval()
    dogru = np.zeros(sinif_sayisi)
    toplam = np.zeros(sinif_sayisi)
    with torch.no_grad():
        for X, y in yukleyici:
            tahmin = model(X.to(CIHAZ)).argmax(1).cpu()
            for t, g in zip(tahmin, y):
                toplam[g] += 1
                dogru[g] += int(t == g)
    return dogru.sum() / toplam.sum(), dogru / np.maximum(toplam, 1)


def bir_tur(model, yukleyici, optimizer):
    model.train()
    toplam, n = 0.0, 0
    for X, y in yukleyici:
        X, y = X.to(CIHAZ), y.to(CIHAZ)
        kayip = nn.functional.cross_entropy(model(X), y)
        optimizer.zero_grad()
        kayip.backward()
        optimizer.step()
        toplam += kayip.item() * len(y)
        n += len(y)
    return toplam / n


def egit(veri: Path, epoch: int, strateji: str, agirlikli: bool, boyut: int, batch: int):
    egitim_t, test_t = donusumler(boyut)
    egitim_ds = ImageFolder(veri / "egitim", transform=egitim_t)
    dog_ds = ImageFolder(veri / "dogrulama", transform=test_t)
    siniflar = egitim_ds.classes
    egitim_dl = DataLoader(egitim_ds, batch_size=batch, shuffle=True, num_workers=0)
    dog_dl = DataLoader(dog_ds, batch_size=batch, num_workers=0)
    print(f"📁 {len(egitim_ds)} eğitim, {len(dog_ds)} doğrulama fotoğrafı | sınıflar: {siniflar} | cihaz: {CIHAZ}")

    model = model_kur(len(siniflar), agirlikli).to(CIHAZ)
    acc0, _ = degerlendir(model, dog_dl, len(siniflar))
    print(f"🎲 Eğitimden önce (rastgele kafa): doğrulama %{acc0 * 100:.1f}")

    en_iyi = 0.0
    MODEL_YOLU.parent.mkdir(exist_ok=True)

    def kaydet_eger_iyi(acc):
        nonlocal en_iyi
        if acc > en_iyi:
            en_iyi = acc
            torch.save({"durum": model.state_dict(), "siniflar": siniflar, "boyut": boyut}, MODEL_YOLU)
            return " 💾"
        return ""

    # Aşama 1: kafa (her iki stratejide)
    govdeyi_dondur(model, True)
    kafa_epoch = epoch if strateji == "dondur" else max(1, epoch // 2)
    opt = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
    print(f"\n🧊 Aşama 1: Gövde donuk, sadece kafa eğitiliyor "
          f"({sum(p.numel() for p in model.parameters() if p.requires_grad):,} parametre)")
    for e in range(1, kafa_epoch + 1):
        t0 = time.perf_counter()
        kayip = bir_tur(model, egitim_dl, opt)
        acc, _ = degerlendir(model, dog_dl, len(siniflar))
        print(f"   epoch {e}: loss {kayip:.3f} | doğrulama %{acc * 100:.1f} | {time.perf_counter() - t0:.0f} sn{kaydet_eger_iyi(acc)}")

    # Aşama 2: ince ayar
    if strateji == "ince_ayar":
        govdeyi_dondur(model, False)
        opt = torch.optim.Adam([
            {"params": model.fc.parameters(), "lr": 5e-4},
            {"params": [p for ad, p in model.named_parameters() if not ad.startswith("fc.")], "lr": 1e-5},
        ])
        print(f"\n🔥 Aşama 2: Gövde çözüldü, çok küçük lr ile ince ayar "
              f"({sum(p.numel() for p in model.parameters()):,} parametre)")
        for e in range(kafa_epoch + 1, epoch + 1):
            t0 = time.perf_counter()
            kayip = bir_tur(model, egitim_dl, opt)
            acc, _ = degerlendir(model, dog_dl, len(siniflar))
            print(f"   epoch {e}: loss {kayip:.3f} | doğrulama %{acc * 100:.1f} | {time.perf_counter() - t0:.0f} sn{kaydet_eger_iyi(acc)}")

    durum = torch.load(MODEL_YOLU, map_location=CIHAZ)
    model.load_state_dict(durum["durum"])
    acc, sinif_acc = degerlendir(model, dog_dl, len(siniflar))
    print(f"\n🏆 En iyi model: doğrulama %{acc * 100:.1f}")
    for s, a in zip(siniflar, sinif_acc):
        print(f"   {s:<14} %{a * 100:.0f}  {'█' * int(a * 20)}")
    print(f"💾 Kaydedildi: {MODEL_YOLU}")
    if not agirlikli:
        print("\n💡 --agirliksiz modundaydık: gövde RASTGELE başladı, yani devralınacak bir usta bilgisi yoktu.\n"
              "   Donuk rastgele gövdenin üstüne kafa eğitmek bu yüzden zayıf kalır. ImageNet ağırlıklarıyla\n"
              "   (internet varken --agirliksiz olmadan) aynı veride çok daha yüksek doğruluk görmen beklenir.\n"
              "   Transfer learning'in farkı tam olarak bu!")
    (MODEL_YOLU.parent / "siniflar.json").write_text(json.dumps(siniflar, ensure_ascii=False))


def tahmin_et(foto: Path, agirlikli=True):
    durum = torch.load(MODEL_YOLU, map_location=CIHAZ)
    siniflar = durum["siniflar"]
    model = model_kur(len(siniflar), agirlikli=False)
    model.load_state_dict(durum["durum"])
    model.to(CIHAZ).eval()
    _, test_t = donusumler(durum["boyut"])
    x = test_t(Image.open(foto).convert("RGB")).unsqueeze(0).to(CIHAZ)     # tek resim → batch'e çevir
    with torch.no_grad():
        olas = torch.softmax(model(x), 1)[0].cpu().numpy()
    print(f"🔮 {foto.name}:")
    for i in np.argsort(-olas)[:5]:
        print(f"   {siniflar[i]:<14} %{olas[i] * 100:5.1f}  {'█' * int(olas[i] * 30)}")


def main():
    p = argparse.ArgumentParser(description="Transfer learning ile kendi fotoğraf sınıflandırıcın")
    p.add_argument("--veri", type=Path, default=KOK / "veri")
    p.add_argument("--epoch", type=int, default=6)
    p.add_argument("--strateji", choices=["dondur", "ince_ayar"], default="ince_ayar")
    p.add_argument("--boyut", type=int, default=224, help="Girdi resim boyutu (CPU'da hız için 128 deneyebilirsin)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--demo", action="store_true", help="Kumaş deseni demo veri seti üret ve onunla eğit")
    p.add_argument("--agirliksiz", action="store_true", help="ImageNet ağırlıklarını indirme (internet yoksa)")
    p.add_argument("--tahmin", type=Path, help="Kayıtlı modelle tek bir fotoğrafı sınıflandır")
    a = p.parse_args()

    if a.tahmin:
        tahmin_et(a.tahmin)
        return
    if a.demo:
        a.veri = KOK / "veri" / "kumas_desenleri"
        if not (a.veri / "egitim").exists():
            demo_veri_uret(a.veri)
    if not (a.veri / "egitim").exists():
        print(f"❌ {a.veri / 'egitim'} bulunamadı. Klasör yapısını README'de bulabilirsin ya da --demo kullan.")
        return
    egit(a.veri, a.epoch, a.strateji, not a.agirliksiz, a.boyut, a.batch)


if __name__ == "__main__":
    main()
