"""
🛠️ Dünya 16 Projesi: Sıfırdan Mini GPT 🤖✍️

Karakter seviyesinde, her parçası elle yazılmış küçük bir GPT:
  - Karakter tokenizer'ı
  - Nedensel maskeli çok başlı attention (nn.MultiheadAttention KULLANMADAN)
  - Transformer blokları: LayerNorm + residual + feed-forward
  - "Sonraki karakter" oyunuyla eğitim
  - Farklı sıcaklıklarla metin üretme
  - Attention haritası görselleştirme

Eğitim metni: derlem.txt (bu repo için yazılmış özgün bir metin)
Çıktılar: ciktilar/mini_gpt.png, ciktilar/mini_gpt.pt

Kullanım:
    python proje_mini_gpt.py                   # eğit + üret
    python proje_mini_gpt.py --adim 3000       # daha uzun eğit (daha iyi metin)
    python proje_mini_gpt.py --metin kitap.txt # kendi metninle eğit
"""
import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).parent
(KOK / "ciktilar").mkdir(exist_ok=True)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


# ======================= Tokenizer =======================
class KarakterTokenizer:
    def __init__(self, metin):
        self.karakterler = sorted(set(metin))
        self.k2i = {k: i for i, k in enumerate(self.karakterler)}

    def __len__(self):
        return len(self.karakterler)

    def kodla(self, metin):
        return [self.k2i[k] for k in metin if k in self.k2i]

    def coz(self, ids):
        return "".join(self.karakterler[i] for i in ids)


# ======================= Model parçaları =======================
class NedenselOzDikkat(nn.Module):
    """Çok başlı, maskeli self-attention: sıfırdan."""

    def __init__(self, boyut, kafa_sayisi, baglam, dropout):
        super().__init__()
        assert boyut % kafa_sayisi == 0
        self.kafa_sayisi = kafa_sayisi
        self.qkv = nn.Linear(boyut, 3 * boyut)              # Q, K, V tek seferde
        self.cikis = nn.Linear(boyut, boyut)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("maske", torch.tril(torch.ones(baglam, baglam)).view(1, 1, baglam, baglam))
        self.son_agirliklar = None

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) → (B, kafa, T, C/kafa): her kafa ayrı bir "kulak"
        q, k, v = (t.view(B, T, self.kafa_sayisi, C // self.kafa_sayisi).transpose(1, 2) for t in (q, k, v))
        skor = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))                 # (B, kafa, T, T)
        skor = skor.masked_fill(self.maske[:, :, :T, :T] == 0, float("-inf"))  # 🙈 gelecek yasak
        agirlik = F.softmax(skor, dim=-1)
        self.son_agirliklar = agirlik.detach()
        y = self.dropout(agirlik) @ v                                            # (B, kafa, T, C/kafa)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                         # kafaları birleştir
        return self.cikis(y)


class Blok(nn.Module):
    def __init__(self, boyut, kafa_sayisi, baglam, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(boyut)
        self.dikkat = NedenselOzDikkat(boyut, kafa_sayisi, baglam, dropout)
        self.ln2 = nn.LayerNorm(boyut)
        self.ffn = nn.Sequential(nn.Linear(boyut, 4 * boyut), nn.GELU(), nn.Linear(4 * boyut, boyut), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.dikkat(self.ln1(x))      # iletişim  (+ residual)
        x = x + self.ffn(self.ln2(x))         # düşünme   (+ residual)
        return x


class MiniGPT(nn.Module):
    def __init__(self, sozluk, baglam=64, boyut=96, kafa=4, katman=3, dropout=0.25):
        super().__init__()
        self.baglam = baglam
        self.token_gomme = nn.Embedding(sozluk, boyut)
        self.konum_gomme = nn.Embedding(baglam, boyut)
        self.bloklar = nn.Sequential(*[Blok(boyut, kafa, baglam, dropout) for _ in range(katman)])
        self.ln = nn.LayerNorm(boyut)
        self.kafa = nn.Linear(boyut, sozluk)

    def forward(self, idx, hedef=None):
        B, T = idx.shape
        x = self.token_gomme(idx) + self.konum_gomme(torch.arange(T, device=idx.device))
        logit = self.kafa(self.ln(self.bloklar(x)))
        kayip = None
        if hedef is not None:
            kayip = F.cross_entropy(logit.view(-1, logit.size(-1)), hedef.view(-1))
        return logit, kayip

    @torch.no_grad()
    def uret(self, idx, yeni_token, sicaklik=1.0, top_k=None):
        for _ in range(yeni_token):
            idx_kirp = idx[:, -self.baglam:]
            logit, _ = self(idx_kirp)
            logit = logit[:, -1, :] / sicaklik
            if top_k:
                v, _ = torch.topk(logit, top_k)
                logit[logit < v[:, [-1]]] = float("-inf")
            sonraki = torch.multinomial(F.softmax(logit, dim=-1), 1)
            idx = torch.cat([idx, sonraki], dim=1)
        return idx


# ======================= Eğitim =======================
def batch_al(veri, baglam, batch):
    i = torch.randint(len(veri) - baglam - 1, (batch,))
    x = torch.stack([veri[j:j + baglam] for j in i])
    y = torch.stack([veri[j + 1:j + baglam + 1] for j in i])       # bir kaydırılmış = sonraki karakter
    return x.to(CIHAZ), y.to(CIHAZ)


@torch.no_grad()
def kayip_olc(model, veri, baglam, tekrar=20):
    model.eval()
    torch.manual_seed(0)
    k = torch.stack([model(*batch_al(veri, baglam, 32))[1] for _ in range(tekrar)]).mean().item()
    torch.seed()
    model.train()
    return k


def ezber_orani(uretilen, derlem, n=20):
    parcalar = [uretilen[i:i + n] for i in range(0, len(uretilen) - n, 5)]
    return sum(p in derlem for p in parcalar) / max(len(parcalar), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metin", type=Path, default=KOK / "derlem.txt")
    p.add_argument("--adim", type=int, default=1250)
    p.add_argument("--baglam", type=int, default=64)
    p.add_argument("--ezberci", action="store_true", help="erken durdurmayı kapat, son adımdaki modeli kullan")
    a = p.parse_args()
    torch.manual_seed(1337)

    metin = a.metin.read_text(encoding="utf-8").lower()
    tok = KarakterTokenizer(metin)
    veri = torch.tensor(tok.kodla(metin), dtype=torch.long)
    n = int(0.9 * len(veri))
    egitim, dogrulama = veri[:n], veri[n:]
    print(f"📚 Derlem: {len(metin):,} karakter | sözlük: {len(tok)} karakter")
    print(f"   Sözlük: {''.join(tok.karakterler)!r}")

    model = MiniGPT(len(tok), baglam=a.baglam).to(CIHAZ)
    print(f"🤖 Mini GPT: {sum(p.numel() for p in model.parameters()):,} parametre | cihaz: {CIHAZ}")
    baslangic = tok.coz(model.uret(torch.zeros((1, 1), dtype=torch.long, device=CIHAZ), 80)[0].tolist())
    print(f"\n🎲 Eğitimden ÖNCE üretilen metin:\n   {baslangic!r}\n")

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.adim, pct_start=0.1)
    gecmis = []
    en_iyi = (float("inf"), 0, None)     # (doğrulama kaybı, adım, ağırlıklar): erken durdurma
    t0 = time.perf_counter()
    for adim in range(1, a.adim + 1):
        x, y = batch_al(egitim, a.baglam, 32)
        _, kayip = model(x, y)
        opt.zero_grad()
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # gradient patlamasına karşı
        opt.step()
        sched.step()
        if adim % 250 == 0 or adim == 1:
            ek, dk = kayip_olc(model, egitim, a.baglam), kayip_olc(model, dogrulama, a.baglam)
            gecmis.append((adim, ek, dk))
            isaret = ""
            if dk < en_iyi[0]:
                en_iyi = (dk, adim, {k: v.clone() for k, v in model.state_dict().items()})
                isaret = "  ⭐ en iyi"
            print(f"   adım {adim:>5}: eğitim {ek:.3f} | doğrulama {dk:.3f} | {time.perf_counter() - t0:.0f} sn{isaret}")

    if not a.ezberci:
        model.load_state_dict(en_iyi[2])
    print(f"\n   🏁 Doğrulamada en iyi olan adım: {en_iyi[1]}" + ("" if a.ezberci else " (bu model geri yüklendi: erken durdurma)"))
    if gecmis[-1][2] > en_iyi[0] + 0.05:
        print("   🪤 Sonlara doğru doğrulama kaybı yükseldi: model metni EZBERLEMEYE başladı (overfitting).")

    print(f"   (Rastgele tahminin kaybı ln({len(tok)}) = {math.log(len(tok)):.2f} idi)")

    # ---------- Üretim ----------
    model.eval()
    baslangiclar = ["pito ", "usta ", "sonra "]
    print("\n✍️ Eğitimden SONRA üretilen metinler:")
    for sicaklik in [0.5, 0.9, 1.4]:
        tohum = torch.tensor([tok.kodla(baslangiclar[0])], device=CIHAZ)
        cikti = tok.coz(model.uret(tohum, 200, sicaklik=sicaklik)[0].tolist())
        print(f"\n   🌡️ sıcaklık {sicaklik} | ezber oranı %{ezber_orani(cikti, metin) * 100:.0f}:\n   {cikti}")
    print("\n   🔎 Ezber oranı: üretilen metindeki 20 harflik parçaların yüzde kaçı derlemde AYNEN geçiyor?")
    print("      %100'e yakınsa model yazmıyor, KOPYALIYOR (son adımdaki ezberci modelde böyle olurdu).")
    print("      Düşükse kendi cümlelerini kuruyor: Türkçeye benziyor ama anlamsız. Daha büyük derlem")
    print("      ve daha büyük model = daha anlamlı metin. Dev dil modelleri trilyonlarca token görür.")

    # ---------- Attention haritası ----------
    cumle = "pito bir simit aldı, çayını içti"
    idx = torch.tensor([tok.kodla(cumle)], device=CIHAZ)
    with torch.no_grad():
        model(idx)
    son_blok = model.bloklar[-1].dikkat.son_agirliklar[0].cpu()      # (kafa, T, T)

    fig = plt.figure(figsize=(17, 9))
    ax = fig.add_subplot(2, 3, 1)
    adimlar, ek, dk = zip(*gecmis)
    ax.plot(adimlar, ek, "o-", label="eğitim")
    ax.plot(adimlar, dk, "s-", label="doğrulama")
    ax.axhline(math.log(len(tok)), color="gray", ls=":", label="rastgele tahmin")
    ax.set_title("Kayıp: sonraki karakteri tahmin etme")
    ax.set_xlabel("adım")
    ax.legend()
    harfler = list(cumle)
    for h in range(min(4, son_blok.shape[0])):
        ax = fig.add_subplot(2, 3, 2 + h)
        ax.imshow(son_blok[h], cmap="viridis")
        ax.set_xticks(range(len(harfler)), harfler, fontsize=7)
        ax.set_yticks(range(len(harfler)), harfler, fontsize=7)
        ax.set_title(f"Son blok, kafa {h + 1}: satır = şu anki harf,\nsütun = kulak verdiği harf", fontsize=9)
    ax = fig.add_subplot(2, 3, 6)
    ax.axis("off")
    ax.text(0, 0.5, "Üçgen şekli: nedensel maske.\nHer harf sadece kendisine ve\ngeçmişe bakabiliyor.\n\n"
            "Farklı kafalar farklı şeylere\nodaklanıyor: kimi bir önceki\nharfe, kimi kelimenin başına,\nkimi boşluklara...",
            fontsize=12, va="center")
    fig.suptitle("Sıfırdan Mini GPT", fontsize=15)
    fig.tight_layout()
    fig.savefig(KOK / "ciktilar" / "mini_gpt.png", dpi=90)
    torch.save({"model": model.state_dict(), "karakterler": tok.karakterler, "baglam": a.baglam}, KOK / "ciktilar" / "mini_gpt.pt")
    print(f"\n✅ Grafik: {KOK / 'ciktilar' / 'mini_gpt.png'}")


if __name__ == "__main__":
    main()
