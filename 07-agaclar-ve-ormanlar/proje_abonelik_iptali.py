"""
🛠️ Dünya 07 Projesi: Pito Müzik Abonelik İptali (Churn) Tahmini 🎧

1) 5000 abonelik gerçekçi veri üret
2) Sığ karar ağacı → pazarlama ekibi için okunabilir kurallar + ağaç çizimi
3) Derinlik arttıkça ezberleme
4) Random Forest vs Gradient Boosting
5) Permutation importance: iptalin asıl sebepleri
6) İş kararı: En riskli 200 kişiye indirim → kaç kişi kurtulur?

Çıktı: ciktilar/abonelik_iptali.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

CIKTI = Path(__file__).parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(2026)


def veri_uret(n=5000):
    yas = rng.integers(16, 65, n)
    uyelik_ay = rng.gamma(2, 8, n).clip(1, 72).round()
    paket = rng.choice(["Öğrenci", "Bireysel", "Aile"], n, p=[0.25, 0.55, 0.20])
    ucret = pd.Series(paket).map({"Öğrenci": 40, "Bireysel": 80, "Aile": 130}).to_numpy()
    son30_giris = np.clip(rng.poisson(12, n) - (rng.random(n) < 0.25) * rng.integers(5, 15, n), 0, 30)
    gunluk_dakika = np.clip(rng.gamma(2, 25, n) * (son30_giris / 12 + 0.2), 0, 400).round()
    calma_listesi = rng.poisson(3 + uyelik_ay / 8)
    destek_sikayeti = rng.poisson(0.3, n)
    odeme_hatasi = (rng.random(n) < 0.08).astype(int)
    arkadas_sayisi = rng.poisson(2, n)

    # Gizli "gerçek" iptal mekanizması (doğrusal olmayan etkileşimlerle!)
    z = (
        -0.5
        + 1.6 * (son30_giris < 5)
        + 0.9 * (destek_sikayeti >= 2)
        + 1.3 * odeme_hatasi
        - 0.035 * np.minimum(uyelik_ay, 36)
        - 0.25 * np.minimum(calma_listesi, 8) / 2
        - 0.3 * np.minimum(arkadas_sayisi, 5) / 2
        + 0.8 * ((paket == "Öğrenci") & (yas > 24))          # öğrenci indirimi bitenler!
        + 0.5 * ((paket == "Aile") & (son30_giris < 8))
        - 0.004 * gunluk_dakika
    )
    iptal = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    df = pd.DataFrame({
        "yas": yas, "uyelik_ay": uyelik_ay, "paket": paket, "aylik_ucret": ucret,
        "son30_giris_gunu": son30_giris, "gunluk_dakika": gunluk_dakika,
        "calma_listesi_sayisi": calma_listesi, "destek_sikayeti": destek_sikayeti,
        "odeme_hatasi": odeme_hatasi, "takip_edilen_arkadas": arkadas_sayisi, "iptal": iptal,
    })
    return df


def kurallari_yazdir(agac, ozellikler):
    """Ağacın her yaprağını 'EĞER ... İSE iptal oranı %X' şeklinde yazar."""
    t = agac.tree_

    def gez(dugum, kosullar):
        if t.children_left[dugum] == -1:                      # yaprak
            n = int(t.n_node_samples[dugum])
            oran = t.value[dugum][0][1] / t.value[dugum][0].sum()
            isaret = "🔴" if oran > 0.5 else ("🟡" if oran > 0.25 else "🟢")
            print(f"   {isaret} %{oran * 100:>4.0f} iptal ({n:>4} kişi) ← " + " VE ".join(kosullar))
            return
        ad, esik = ozellikler[t.feature[dugum]], t.threshold[dugum]
        gez(t.children_left[dugum], kosullar + [f"{ad} ≤ {esik:g}"])
        gez(t.children_right[dugum], kosullar + [f"{ad} > {esik:g}"])

    gez(0, [])


def main():
    df = veri_uret()
    print(f"🎧 {len(df)} abone, iptal oranı %{df['iptal'].mean() * 100:.1f}\n")
    X = pd.get_dummies(df.drop(columns="iptal"), columns=["paket"], dtype=int)
    y = df["iptal"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

    # ---- 1) Pazarlama ekibi için okunabilir ağaç ----
    sig = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=0).fit(X_tr, y_tr)
    print("📖 Pazarlama ekibine gösterilecek kurallar (1 = iptal eder):")
    kurallari_yazdir(sig, list(X.columns))
    print(f"   Sığ ağaç AUC: {roc_auc_score(y_te, sig.predict_proba(X_te)[:, 1]):.3f}")

    # ---- 2) Derinlik ve ezberleme ----
    derinlikler = list(range(1, 21))
    egitim_auc, test_auc = [], []
    for d in derinlikler:
        a = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_tr, y_tr)
        egitim_auc.append(roc_auc_score(y_tr, a.predict_proba(X_tr)[:, 1]))
        test_auc.append(roc_auc_score(y_te, a.predict_proba(X_te)[:, 1]))
    en_iyi_d = derinlikler[int(np.argmax(test_auc))]
    print(f"\n📏 En iyi test AUC derinlik {en_iyi_d}'de ({max(test_auc):.3f}). "
          f"Derinlik 20'de eğitim {egitim_auc[-1]:.3f}, test {test_auc[-1]:.3f} → ezber!")

    # ---- 3) Model yarışı ----
    modeller = {
        # make_pipeline: önce ölçekle, sonra modele ver (Dünya 09'da detaylı)
        "Lojistik regresyon": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        f"Karar ağacı (derinlik {en_iyi_d})": DecisionTreeClassifier(max_depth=en_iyi_d, random_state=0),
        "Random Forest (300 ağaç)": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, early_stopping=True, random_state=0),
    }
    sonuclar = {}
    print("\n🏁 MODEL YARIŞI (test AUC)")
    for ad, m in modeller.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        sonuclar[ad] = (m, p)
        auc = roc_auc_score(y_te, p)
        print(f"   {ad:<28} {auc:.3f}  {'█' * int((auc - 0.5) * 60)}")

    en_iyi_ad = max(sonuclar, key=lambda k: roc_auc_score(y_te, sonuclar[k][1]))
    en_iyi, p_en_iyi = sonuclar[en_iyi_ad]
    print(f"   🏆 Kazanan: {en_iyi_ad}")
    print("   💡 Fark çok küçük! Karmaşık model her zaman kazanmaz. Veri gürültülüyse basit modeller\n"
          "      de yarışır. Bu yüzden HER ZAMAN basit bir modelle başla ve onu geçmeye çalış.")

    # ---- 4) Asıl sebepler ----
    perm = permutation_importance(en_iyi, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=0, n_jobs=-1)
    onem = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
    print("\n🔍 İptalin asıl sebepleri (permutation importance):")
    for ad, deger in onem.head(6).items():
        print(f"   {ad:<24} {'▇' * int(deger * 300)} {deger:.3f}")

    # ---- 5) İş kararı ----
    test = X_te.copy()
    test["gercek_iptal"] = y_te.to_numpy()
    test["risk"] = p_en_iyi
    hedef = test.nlargest(200, "risk")
    rastgele = test.sample(200, random_state=0)
    ikna_orani = 0.30                                 # İndirim teklif edilen iptalcilerin %30'u kalıyor
    kurtarilan_model = hedef["gercek_iptal"].sum() * ikna_orani
    kurtarilan_rastgele = rastgele["gercek_iptal"].sum() * ikna_orani
    print("\n💼 İŞ KARARI: 200 kişiye %50 indirim teklif edeceğiz (iptalcilerin %30'u ikna oluyor)")
    print(f"   🎯 Modelin seçtiği en riskli 200 kişi: {hedef['gercek_iptal'].sum()} gerçek iptalci → ~{kurtarilan_model:.0f} abone kurtarılır")
    print(f"   🎲 Rastgele 200 kişi                : {rastgele['gercek_iptal'].sum()} gerçek iptalci → ~{kurtarilan_rastgele:.0f} abone kurtarılır")
    print(f"   → Model, aynı bütçeyle {kurtarilan_model / max(kurtarilan_rastgele, 1):.1f} kat daha fazla abone kurtarıyor! 💰")

    # ---- Grafikler ----
    fig = plt.figure(figsize=(18, 11))
    ax = fig.add_subplot(2, 1, 1)
    plot_tree(sig, feature_names=list(X.columns), class_names=["kalır", "iptal"], filled=True, rounded=True,
              impurity=False, proportion=True, fontsize=9, ax=ax)
    ax.set_title("Pazarlama ekibi için 3 soruluk karar ağacı", fontsize=14)

    ax = fig.add_subplot(2, 3, 4)
    ax.plot(derinlikler, egitim_auc, "o-", label="Eğitim")
    ax.plot(derinlikler, test_auc, "s-", label="Test")
    ax.axvline(en_iyi_d, color="gray", ls="--")
    ax.set_title("Derinlik arttıkça ezberleme")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("AUC")
    ax.legend()

    ax = fig.add_subplot(2, 3, 5)
    onem.head(8)[::-1].plot.barh(ax=ax, color="teal")
    ax.set_title("İptalin asıl sebepleri (permutation)")

    ax = fig.add_subplot(2, 3, 6)
    test_sirali = test.sort_values("risk", ascending=False)
    yakalanan = test_sirali["gercek_iptal"].cumsum() / test_sirali["gercek_iptal"].sum()
    ax.plot(np.arange(1, len(test) + 1) / len(test) * 100, yakalanan * 100, label="Model")
    ax.plot([0, 100], [0, 100], "k--", label="Rastgele")
    ax.set_title("Kazanç eğrisi: riskli %20'ye ulaşınca\niptalcilerin yüzde kaçını yakalarız?")
    ax.set_xlabel("İletişime geçilen abonelerin %'si (risk sırasıyla)")
    ax.set_ylabel("Yakalanan iptalcilerin %'si")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "abonelik_iptali.png", dpi=90)
    print(f"\n✅ Grafik: {CIKTI / 'abonelik_iptali.png'}")


if __name__ == "__main__":
    main()
