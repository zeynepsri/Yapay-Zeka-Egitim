"""
🛠️ Dünya 17 Projesi: Terzi Dükkânı 🧵
Hazır bir Türkçe BERT'i restoran yorumlarında duygu analizine "uyarlıyoruz" ve
üç farklı dikiş tekniğini karşılaştırıyoruz:

    kafa   : Bütün model donuk, sadece en üstteki sınıflandırıcı eğitilir   (paça kısaltmak)
    tam    : Bütün ağırlıklar eğitilir                                      (ceketi baştan dikmek)
    lora   : Model donuk, attention'a küçük "ek parçalar" (LoRA) dikilir    (akıllı tadilat)

Kullanım:
    python proje_terzi.py                                   # gerçek Türkçe BERT (ilk seferde ~450 MB indirir)
    python proje_terzi.py --etiket 400 --epok 4             # daha çok etiketli veri
    python proje_terzi.py --strateji lora                   # sadece bir strateji
    python proje_terzi.py --model distilbert/distilbert-base-multilingual-cased   # başka bir model
    python proje_terzi.py --tahmin "kahve soğuktu ama garson çok kibardı"         # kaydedilmiş modelle tahmin
    python proje_terzi.py --cevrimdisi                      # internetsiz: minik rastgele modelle boru hattı testi

Çıktılar: ciktilar/terzi.png, modeller/terzi-<strateji>/
"""
import argparse
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from yorumlar import veri_seti  # noqa: E402

transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()
KOK = Path(__file__).parent
CIKTI, MODELLER = KOK / "ciktilar", KOK / "modeller"
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
VARSAYILAN_MODEL = "dbmdz/bert-base-turkish-cased"


# ======================= LoRA: elle, kütüphanesiz =======================
class LoRALinear(nn.Module):
    """
    Donuk bir Linear katmanın yanına küçük bir "yama" diker:
        y = W·x  +  (B·A)·x · (alfa / r)
    W: d×d donuk (örn. 768×768 = 590 bin sayı)
    A: r×d, B: d×r eğitilir (r=8 ise 2×8×768 = 12 bin sayı, yani ~%2)
    B sıfırla başlar, yani başlangıçta model hiç değişmemiş olur.
    """

    def __init__(self, katman: nn.Linear, r=8, alfa=16):
        super().__init__()
        self.katman = katman
        for p in self.katman.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, katman.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(katman.out_features, r))
        self.olcek = alfa / r

    def forward(self, x):
        return self.katman(x) + (x @ self.A.T @ self.B.T) * self.olcek


LORA_HEDEFLERI = ("query", "value", "q_lin", "v_lin", "q_proj", "v_proj")


def lora_uygula(model, r=8):
    for ad, modul in list(model.named_modules()):
        for cocuk_ad, cocuk in list(modul.named_children()):
            if isinstance(cocuk, nn.Linear) and cocuk_ad in LORA_HEDEFLERI:
                setattr(modul, cocuk_ad, LoRALinear(cocuk, r=r))


def stratejiyi_hazirla(model, strateji):
    if strateji == "tam":
        return
    for ad, p in model.named_parameters():
        p.requires_grad = "classifier" in ad          # kafa her zaman eğitilir
    if strateji == "lora":
        lora_uygula(model)


def egitilen_sayisi(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters())


# ======================= Eğitim ve değerlendirme =======================
def kodla(tok, metinler):
    return tok(metinler, padding=True, truncation=True, max_length=48, return_tensors="pt")


@torch.no_grad()
def dogruluk(model, tok, metinler, etiketler, batch=64):
    model.eval()
    dogru = 0
    for i in range(0, len(metinler), batch):
        e = {k: v.to(CIHAZ) for k, v in kodla(tok, metinler[i:i + batch]).items()}
        dogru += (model(**e).logits.argmax(-1).cpu() == torch.tensor(etiketler[i:i + batch])).sum().item()
    return dogru / len(metinler)


def ince_ayar(model, tok, egitim, test, strateji, epok, batch=16):
    lr = {"kafa": 1e-3, "tam": 3e-5, "lora": 5e-4}[strateji]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    toplam = epok * math.ceil(len(egitim[0]) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda a: min(1.0, (a + 1) / (0.1 * toplam)) * max(0.0, 1 - a / toplam))
    gecmis = [dogruluk(model, tok, *test)]
    print(f"      başlangıç (hiç eğitilmeden): %{gecmis[0] * 100:.1f}")
    metinler, etiketler = egitim
    for e in range(epok):
        model.train()
        sira = torch.randperm(len(metinler)).tolist()
        for i in range(0, len(sira), batch):
            idx = sira[i:i + batch]
            girdi = {k: v.to(CIHAZ) for k, v in kodla(tok, [metinler[j] for j in idx]).items()}
            y = torch.tensor([etiketler[j] for j in idx], device=CIHAZ)
            kayip = model(**girdi, labels=y).loss
            opt.zero_grad()
            kayip.backward()
            opt.step()
            sched.step()
        gecmis.append(dogruluk(model, tok, *test))
        print(f"      epok {e + 1}: test doğruluğu %{gecmis[-1] * 100:.1f}")
    return gecmis


# ======================= Çevrimdışı minik model =======================
def cevrimdisi_model_hazirla():
    """İnternet yokken: kendi tokenizer'ımızı eğitip minik, RASTGELE bir BERT kaydediyoruz."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    yol = MODELLER / "mini-bert-rastgele"
    metinler, _ = veri_seti(5000, tohum=99)
    t = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.train_from_iterator(metinler, trainers.WordPieceTrainer(vocab_size=300, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"], show_progress=False))
    t.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                  sep_token="[SEP]", mask_token="[MASK]")
    cfg = BertConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                     intermediate_size=128, max_position_embeddings=64, num_labels=2)
    BertForSequenceClassification(cfg).save_pretrained(yol)
    tok.save_pretrained(yol)
    return str(yol)


# ======================= Ana program =======================
def tahmin_et(yol, metin):
    tok = AutoTokenizer.from_pretrained(yol)
    model = AutoModelForSequenceClassification.from_pretrained(yol).to(CIHAZ).eval()
    with torch.no_grad():
        olasilik = torch.softmax(model(**{k: v.to(CIHAZ) for k, v in kodla(tok, [metin]).items()}).logits, -1)[0]
    duygu = "😊 olumlu" if olasilik[1] > 0.5 else "😠 olumsuz"
    print(f'"{metin}" → {duygu} (olumlu olasılığı %{olasilik[1] * 100:.0f})')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=VARSAYILAN_MODEL)
    p.add_argument("--strateji", choices=["kafa", "tam", "lora", "hepsi"], default="hepsi")
    p.add_argument("--etiket", type=int, default=200, help="eğitimde kullanılacak etiketli yorum sayısı")
    p.add_argument("--epok", type=int, default=3)
    p.add_argument("--cevrimdisi", action="store_true")
    p.add_argument("--tahmin", help="kaydedilmiş modelle bir yoruma tahmin yap")
    p.add_argument("--kayitli", default=str(MODELLER / "terzi-tam"), help="--tahmin için model klasörü")
    a = p.parse_args()
    CIKTI.mkdir(exist_ok=True)
    MODELLER.mkdir(exist_ok=True)

    if a.tahmin:
        tahmin_et(a.kayitli, a.tahmin)
        return

    torch.manual_seed(17)
    model_adi = cevrimdisi_model_hazirla() if a.cevrimdisi else a.model
    if a.cevrimdisi:
        print("🔌 Çevrimdışı mod: minik ve RASTGELE bir BERT kullanılıyor. Sonuçlar bir şey ifade etmez,")
        print("   sadece kodun uçtan uca çalıştığını gösterir. Asıl ders için internetle çalıştır.\n")

    egitim = veri_seti(a.etiket, tohum=1)
    test = veri_seti(600, tohum=2)
    print(f"🧵 Model: {model_adi}\n📒 {a.etiket} etiketli eğitim yorumu, {len(test[0])} test yorumu | cihaz: {CIHAZ}")
    tok = AutoTokenizer.from_pretrained(model_adi)
    print(f"✂️ Tokenizer örneği: {tok.tokenize('porsiyonlar doyurucuydu ama servis yavaştı')}\n")

    stratejiler = ["kafa", "lora", "tam"] if a.strateji == "hepsi" else [a.strateji]
    sonuclar = {}
    for s in stratejiler:
        torch.manual_seed(17)
        model = AutoModelForSequenceClassification.from_pretrained(model_adi, num_labels=2).to(CIHAZ)
        stratejiyi_hazirla(model, s)
        egitilen, toplam = egitilen_sayisi(model)
        print(f"🪡 Strateji: {s:<5} | eğitilen parametre: {egitilen:,} / {toplam:,} (%{egitilen / toplam * 100:.2f})")
        t0 = time.perf_counter()
        gecmis = ince_ayar(model, tok, egitim, test, s, a.epok)
        sure = time.perf_counter() - t0
        sonuclar[s] = (gecmis, egitilen, sure)
        print(f"      ⏱️ {sure:.0f} sn\n")
        if s != "lora":                   # LoRALinear özel bir sınıf; kaydetmeyi basit tutmak için sadece kafa ve tam
            model.save_pretrained(MODELLER / f"terzi-{s}")
            tok.save_pretrained(MODELLER / f"terzi-{s}")

    print("📊 ÖZET")
    for s, (g, n, sure) in sonuclar.items():
        print(f"   {s:<5} → %{g[-1] * 100:5.1f} doğruluk | {n:>11,} eğitilen parametre | {sure:5.0f} sn")

    ornekler = ["yemekler hiç lezzetli değildi", "servis yavaştı ama tatlılar gerçekten tazeydi",
                "fiyatlar uygun ve manzara büyüleyiciydi tavsiye ederim"]
    son = [s for s in ("tam", "kafa") if s in sonuclar]
    if son:
        print(f"\n🔮 '{son[0]}' modeliyle birkaç tahmin:")
        for m in ornekler:
            tahmin_et(str(MODELLER / f"terzi-{son[0]}"), m)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for s, (g, n, sure) in sonuclar.items():
        ax[0].plot(range(len(g)), [x * 100 for x in g], "o-", label=s)
    ax[0].set_xlabel("epok")
    ax[0].set_ylabel("test doğruluğu (%)")
    ax[0].set_title("Hangi dikiş en iyi oturdu?")
    ax[0].legend()
    ax[1].bar(list(sonuclar), [v[1] for v in sonuclar.values()], color=["#888", "#4a9", "#c64"][:len(sonuclar)])
    ax[1].set_yscale("log")
    ax[1].set_title("Eğitilen parametre sayısı (log ölçek)")
    fig.suptitle(f"Terzi Dükkânı: {Path(model_adi).name}, {a.etiket} etiketli yorum")
    fig.tight_layout()
    fig.savefig(CIKTI / "terzi.png", dpi=90)
    print(f"\n✅ Grafik: {CIKTI / 'terzi.png'}")


if __name__ == "__main__":
    main()
