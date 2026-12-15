"""🧵 Dünya 17: Terzi Dükkânı (internetsiz çalışan örnekler)"""
import torch
import torch.nn as nn
import transformers
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import BertConfig, BertModel

transformers.logging.set_verbosity_error()
from yorumlar import veri_seti  # noqa: E402

print("🧵 TERZİ DÜKKÂNI\n")

# ===================== 1) Alt kelime (subword) tokenizer =====================
# Türkçe eklemeli bir dil: "ev, evler, evlerimiz, evlerimizden..." Hepsini sözlüğe koyamayız.
# Çözüm: kelimeleri sık geçen PARÇALARA bölmek. BERT'in WordPiece'i, GPT'nin BPE'si bunu yapar.
metinler, _ = veri_seti(5000, tohum=0)
metinler += ["evlerimize gittik", "evlerimizi sevdik", "okullarımızdan geldik", "kitaplarımızdan okuduk", "kitaplıktan aldık"] * 50
for boyut in [60, 300, 600]:
    t = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.train_from_iterator(metinler, trainers.WordPieceTrainer(vocab_size=boyut, special_tokens=["[UNK]"], show_progress=False))
    print(f"✂️ sözlük {boyut:>3}: {t.encode('porsiyonlar doyurucuydu evlerimizden').tokens}")
print("   → Sözlük küçükse kelimeler harflere bölünüyor, büyükse kelimeler bütün kalıyor.")
print("   → Ortası tatlı nokta: sık kökler bütün kalıyor, ekler (##ydu, ##ler, ##im) ayrı parça oluyor.\n   → Bu sayede model hiç görmediği 'evlerimizden' kelimesini bile tanıdık parçalarla okuyabiliyor.\n")

# ===================== 2) BERT'in içine bakış (ağırlık indirmeden) =====================
cfg = BertConfig(vocab_size=32000)                       # bert-base boyutları, RASTGELE ağırlıklarla
bert = BertModel(cfg)
toplam = sum(p.numel() for p in bert.parameters())
print(f"🏗️ BERT-base: {cfg.num_hidden_layers} katman, {cfg.num_attention_heads} kafa, {cfg.hidden_size} boyut")
print(f"   Toplam {toplam:,} parametre ≈ {toplam * 4 / 1e6:.0f} MB (float32)")
parcalar = {
    "embedding'ler": sum(p.numel() for p in bert.embeddings.parameters()),
    "12 Transformer bloğu": sum(p.numel() for p in bert.encoder.parameters()),
    "pooler": sum(p.numel() for p in bert.pooler.parameters()),
}
for ad, n in parcalar.items():
    print(f"   {ad:<22} {n:>12,}  (%{n / toplam * 100:.0f})")

girdi = {"input_ids": torch.tensor([[2, 1500, 870, 3, 0, 0]]), "attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0]])}
with torch.no_grad():
    cikti = bert(**girdi)
print(f"\n📦 Girdi: [CLS] kelime kelime [SEP] [PAD] [PAD]  (attention_mask: {girdi['attention_mask'][0].tolist()})")
print(f"   Her token için bir vektör: {tuple(cikti.last_hidden_state.shape)}  (batch, token, 768)")
print("   Sınıflandırma için genelde [CLS] tokenının vektörü kullanılır: cümlenin 'özeti'.\n")

# ===================== 3) LoRA: küçük yama, büyük etki =====================
d, r = 768, 8
W = nn.Linear(d, d)
A = torch.randn(r, d) * 0.01
B = torch.zeros(d, r)
x = torch.randn(4, d)
print(f"🩹 LoRA: {d}×{d} katman = {d * d:,} sayı | yama A ({r}×{d}) + B ({d}×{r}) = {2 * d * r:,} sayı (%{2 * d * r / (d * d) * 100:.1f})")
print(f"   Başlangıçta B=0, yani yamalı çıktı orijinalle aynı mı? {torch.allclose(W(x), W(x) + x @ A.T @ B.T)}")
print(f"   B·A çarpımının boyutu {tuple((B @ A).shape)} ama rank'ı en fazla {r}: 'küçük ama yerinde düzeltme'")
qv_katmani = 2 * 12                                      # her blokta query ve value
print(f"   BERT-base'in bütün query/value katmanlarına r=8 LoRA: {qv_katmani * 2 * d * r:,} eğitilen parametre")
print(f"   (tam ince ayarın %{qv_katmani * 2 * d * r / toplam * 100:.2f}'si kadar!)\n")

# ===================== 4) Dondurmak =====================
for p in bert.parameters():
    p.requires_grad = False
kafa = nn.Linear(768, 2)
egitilen = sum(p.numel() for p in kafa.parameters())
print(f"🧊 BERT donuk + yeni kafa: sadece {egitilen:,} parametre eğitilir. En hızlısı, ama esnekliği en az olanı.")
