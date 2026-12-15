"""👂 Dünya 15: Kulaktan Kulağa (Tokenizasyon, embedding, RNN elle)"""
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

print("👂 MELEK HANIM'IN RESTORANI\n")

# ===================== Tokenizasyon =====================
cumle = "Yemekler hiç güzel değildi, servis de yavaştı!"
kelimeler = re.findall(r"\w+", cumle.lower())
print("✂️ Kelime tokenları  :", kelimeler)
print("✂️ Karakter tokenları:", list(cumle.lower())[:20], "...")

# ===================== Sözlük =====================
derlem = [
    "yemekler çok güzeldi", "servis çok yavaştı", "tatlılar harikaydı",
    "yemekler güzel değildi", "fiyatlar uygundu", "garson çok kibardı",
]
sayac = Counter(k for c in derlem for k in c.split())
sozluk = {"<PAD>": 0, "<UNK>": 1}
for kelime, _ in sayac.most_common():
    sozluk[kelime] = len(sozluk)
print(f"\n📖 Sözlük ({len(sozluk)} token):", dict(list(sozluk.items())[:8]), "...")


def kodla(metin, uzunluk=6):
    ids = [sozluk.get(k, 1) for k in metin.split()]          # bilinmeyen → 1
    return ids[:uzunluk] + [0] * (uzunluk - len(ids))         # doldur (pad)


print("🔢 'yemekler çok güzeldi'       →", kodla("yemekler çok güzeldi"))
print("🔢 'pizza çok güzeldi' (pizza?) →", kodla("pizza çok güzeldi"), " ← pizza bilinmiyor (1)")

# ===================== Embedding = arama tablosu =====================
torch.manual_seed(0)
gomme = nn.Embedding(len(sozluk), 4, padding_idx=0)
x = torch.tensor([kodla("yemekler çok güzeldi")])
print(f"\n🗺️ Embedding tablosu şekli: {tuple(gomme.weight.shape)}")
print(f"   Cümle {tuple(x.shape)} → embedding {tuple(gomme(x).shape)}")
print("   'çok' kelimesinin (rastgele, henüz eğitilmemiş) koordinatı:", gomme.weight[sozluk['çok']].detach().numpy().round(2))
print("   <PAD>'in koordinatı:", gomme.weight[0].detach().numpy(), "(padding_idx → hep sıfır)")

# ===================== Mini kelime haritası: birlikte geçme sayılarından =====================
# "Bir kelimeyi, çevresindeki kelimelerle tanırsın." Basit bir yöntem: komşuluk matrisi + SVD
cumleler = [
    "sabah kahve içtim", "sabah çay içtim", "akşam çay içtim", "öğlen kahve içtim",
    "kahve sıcaktı", "çay sıcaktı", "çorba sıcaktı", "dondurma soğuktu", "ayran soğuktu",
    "akşam çorba içtim", "öğlen ayran içtim", "yaz dondurma yedim", "kış çorba içtim",
    "sabah poğaça yedim", "akşam pilav yedim", "öğlen pilav yedim", "poğaça sıcaktı",
    "kahve acıydı", "çay acıydı", "dondurma tatlıydı", "kahve tatlıydı",
]
kelime_listesi = sorted({k for c in cumleler for k in c.split()})
idx = {k: i for i, k in enumerate(kelime_listesi)}
M = np.zeros((len(idx), len(idx)))
for c in cumleler:
    ks = c.split()
    for a in ks:
        for b in ks:
            if a != b:
                M[idx[a], idx[b]] += 1
U, S, _ = np.linalg.svd(np.log1p(M))
vektorler = U[:, :5] * S[:5]                                   # her kelime için 5 boyutlu koordinat


def en_yakinlar(kelime, n=3):
    v = vektorler[idx[kelime]]
    benzerlik = vektorler @ v / (np.linalg.norm(vektorler, axis=1) * np.linalg.norm(v) + 1e-9)
    sira = np.argsort(-benzerlik)
    return [(kelime_listesi[i], round(float(benzerlik[i]), 2)) for i in sira if kelime_listesi[i] != kelime][:n]


print("\n🗺️ Mini kelime haritası (komşuluk + SVD):")
for k in ["kahve", "dondurma", "akşam", "pilav"]:
    print(f"   {k:<9} → en yakınlar: {en_yakinlar(k)}")

# ===================== RNN hücresi elle =====================
print("\n👂 Elle RNN (kulaktan kulağa):")
torch.manual_seed(1)
gomme_boyutu, gizli = 4, 3
W_x = torch.randn(gizli, gomme_boyutu) * 0.5
W_h = torch.randn(gizli, gizli) * 0.5
h = torch.zeros(gizli)
for kelime in "yemekler güzel değildi".split():
    xk = gomme.weight[sozluk.get(kelime, 1)].detach()
    h = torch.tanh(W_x @ xk + W_h @ h)
    print(f"   '{kelime:<9}' duyuldu → özet h = {h.numpy().round(3)}")

# ===================== Hazır LSTM =====================
lstm = nn.LSTM(input_size=4, hidden_size=8, batch_first=True, bidirectional=True)
g = gomme(torch.tensor([kodla("yemekler güzel değildi"), kodla("servis çok yavaştı")]))
cikti, (h_son, c_son) = lstm(g)
print(f"\n🧠 LSTM: girdi {tuple(g.shape)} → her adımın çıktısı {tuple(cikti.shape)}, "
      f"son gizli durum {tuple(h_son.shape)} (2 yön × batch × gizli)")

# ===================== Vanishing gradient deneyi =====================
print("\n😵 Unutkanlık: 1. kelimenin gradienti, cümle uzadıkça (basit RNN vs LSTM)")
for uzunluk in [5, 20, 50, 100]:
    sonuc = []
    for katman in [nn.RNN(8, 16, batch_first=True), nn.LSTM(8, 16, batch_first=True)]:
        torch.manual_seed(0)
        girdi = torch.randn(1, uzunluk, 8, requires_grad=True)
        out, _ = katman(girdi)
        out[0, -1].sum().backward()
        sonuc.append(girdi.grad[0, 0].abs().mean().item())
    print(f"   {uzunluk:>3} kelime: RNN {sonuc[0]:.2e} | LSTM {sonuc[1]:.2e}")
