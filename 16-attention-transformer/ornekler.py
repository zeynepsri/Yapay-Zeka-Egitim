"""💃 Dünya 16: Düğün Salonu (Attention'ı adım adım)"""
import torch
import torch.nn as nn

torch.manual_seed(0)
print("💃 DÜĞÜN SALONU\n")

# ===================== Elle attention: "o" kime kulak veriyor? =====================
kelimeler = ["Ayşe'nin", "oğlu", "kızla", "nişanlanmış", "o", "öğretmen"]
# Elle yazılmış 4 boyutlu "anahtarlar": [kişi mi, kadın mı, eylem mi, meslek mi]
K = torch.tensor([
    [1.0, 1.0, 0.0, 0.0],    # Ayşe'nin
    [1.0, 0.0, 0.0, 0.0],    # oğlu
    [1.0, 1.0, 0.0, 0.0],    # kızla
    [0.0, 0.0, 1.0, 0.0],    # nişanlanmış
    [0.5, 0.5, 0.0, 0.0],    # o
    [0.0, 0.0, 0.0, 1.0],    # öğretmen
])
# Konuma göre küçük bir ek: yakın geçmişteki kişilere biraz daha dikkat
K[2, 0] += 0.6
V = torch.eye(6)                                        # her kelime "kendini" söylesin
q = torch.tensor([2.0, 1.5, 0.0, 0.0])                  # "o": bir KİŞİ arıyorum, muhtemelen KADIN

skor = K @ q / 2.0                                      # Q·K / √d   (d=4)
agirlik = torch.softmax(skor, dim=0)
print('🔍 "o" kelimesinin attention ağırlıkları:')
for k, a in zip(kelimeler, agirlik):
    print(f"   {k:<12} {'█' * int(a * 40):<40} %{a * 100:4.1f}")
print(f'   → "o" en çok "{kelimeler[agirlik.argmax()]}" kelimesine kulak verdi')

# ===================== Q, K, V öğrenilen matrislerden =====================
T, d = 5, 8
x = torch.randn(T, d)                                   # 5 kelime, 8 boyutlu embedding
W_q, W_k, W_v = (nn.Linear(d, d, bias=False) for _ in range(3))
Q, Kx, Vx = W_q(x), W_k(x), W_v(x)
skor = Q @ Kx.T / d ** 0.5                              # (5, 5): herkes herkese
A = torch.softmax(skor, dim=-1)
cikti = A @ Vx
print(f"\n🧮 Q {tuple(Q.shape)} · Kᵀ → skor {tuple(skor.shape)} → softmax → @ V → çıktı {tuple(cikti.shape)}")
print("   Her satırın toplamı:", A.sum(dim=-1).detach().numpy().round(3))

# ===================== Nedensel maske =====================
maske = torch.tril(torch.ones(T, T))
skor_m = skor.masked_fill(maske == 0, float("-inf"))
A_m = torch.softmax(skor_m, dim=-1)
print("\n🙈 Nedensel maske sonrası attention (geleceğe bakmak yasak):")
print(A_m.detach().numpy().round(2))

# ===================== √d neden? =====================
for d_ in [4, 64, 512]:
    q_, k_ = torch.randn(d_), torch.randn(10, d_)
    ham = torch.softmax(k_ @ q_, 0).max().item()
    olcekli = torch.softmax(k_ @ q_ / d_ ** 0.5, 0).max().item()
    print(f"📏 d={d_:<4} √d'siz en büyük ağırlık %{ham * 100:5.1f} | √d ile %{olcekli * 100:5.1f}")
print("   → √d olmadan, boyut büyüdükçe softmax tek kişiye kilitleniyor.")

# ===================== Konum bilgisi olmadan =====================
cumle1 = torch.randn(3, d)                              # [köpek, adamı, ısırdı]
cumle2 = cumle1[[1, 0, 2]]                              # [adamı, köpek, ısırdı]
attn = nn.MultiheadAttention(d, num_heads=2, batch_first=True)
o1, _ = attn(cumle1[None], cumle1[None], cumle1[None])
o2, _ = attn(cumle2[None], cumle2[None], cumle2[None])
print(f"\n🐕 Konum bilgisi yokken 'ısırdı' kelimesinin çıktısı iki cümlede aynı mı? "
      f"{torch.allclose(o1[0, 2], o2[0, 2], atol=1e-6)} → sıra bilinmiyor!")
konum = nn.Embedding(3, d)
p = konum(torch.arange(3))
o1, _ = attn((cumle1 + p)[None], (cumle1 + p)[None], (cumle1 + p)[None])
o2, _ = attn((cumle2 + p)[None], (cumle2 + p)[None], (cumle2 + p)[None])
print(f"   Konum embedding'i eklenince aynı mı? {torch.allclose(o1[0, 2], o2[0, 2], atol=1e-6)} ✅")

# ===================== Sıcaklık =====================
logit = torch.tensor([3.0, 2.0, 1.0, 0.5])
print("\n🌡️ Sıcaklık ve olasılıklar (logit [3, 2, 1, 0.5]):")
for s in [0.3, 1.0, 2.0]:
    print(f"   sıcaklık {s}: {torch.softmax(logit / s, 0).numpy().round(3)}")
