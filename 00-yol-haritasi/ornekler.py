"""🧑‍🔧 Dünya 00: Çırak ile Usta (Kural yazmak vs örnekten öğrenmek)

İlk makine öğrenmesi modelini eğitiyoruz. Henüz detayları anlaman gerekmiyor,
sadece "veri + cevap → model → tahmin" akışını gör.
"""
from sklearn.tree import DecisionTreeClassifier, export_text

print("🧑‍🔧 ÇIRAK İLE USTA\n")

# --- 1) Klasik programlama: kuralı BİZ yazıyoruz ---
def kural_ile_meyve(agirlik_gram, puruzlu_mu):
    if puruzlu_mu:
        return "portakal"
    return "elma"


print("📜 Kural ile:", kural_ile_meyve(150, True), "|", kural_ile_meyve(170, False))

# --- 2) Makine öğrenmesi: örnekleri ve cevapları veriyoruz ---
# Her örnek: [ağırlık (gram), pürüzlü mü (1/0)]   ← X: özellikler
X = [
    [140, 0], [130, 0], [150, 0], [170, 0],   # elmalar: pürüzsüz
    [150, 1], [170, 1], [160, 1], [180, 1],   # portakallar: pürüzlü
]
y = ["elma", "elma", "elma", "elma", "portakal", "portakal", "portakal", "portakal"]  # ← y: cevaplar

cirak = DecisionTreeClassifier(random_state=0)   # Henüz hiçbir şey bilmeyen çırak
cirak.fit(X, y)                                  # 🏋️ EĞİTİM: örneklere bak, kuralı bul

# --- 3) Çırağın öğrendiği kural ---
print("\n🧠 Çırağın kendi bulduğu kural:")
print(export_text(cirak, feature_names=["agirlik", "puruzlu_mu"]))

# --- 4) Hiç görmediği meyveler için tahmin ---
yeni_meyveler = [[155, 1], [135, 0], [190, 1]]
tahminler = cirak.predict(yeni_meyveler)
for meyve, tahmin in zip(yeni_meyveler, tahminler):
    print(f"🔮 {meyve[0]} gram, {'pürüzlü' if meyve[1] else 'pürüzsüz'} → {tahmin}")

# --- 5) Ne kadar emin? ---
olasiliklar = cirak.predict_proba([[155, 1]])[0]
print("\n📊 [155 g, pürüzlü] için emin olma durumu:")
for sinif, p in zip(cirak.classes_, olasiliklar):
    print(f"   {sinif}: %{p * 100:.0f}")

print("""
💡 Fark ettin mi? Biz hiç "pürüzlüyse portakaldır" demedik.
   Çırak bunu ÖRNEKLERE BAKARAK kendisi buldu.
   Makine öğrenmesinin bütün fikri bu: veri + cevap → kural.
""")
