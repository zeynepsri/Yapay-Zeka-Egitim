"""🏭 Sadece NumPy ile yazılmış çok katmanlı sinir ağı (MLP).

Gizli katmanlarda ReLU, çıktıda softmax, kayıp olarak cross-entropy.
İleri yayılım, backpropagation ve mini-batch gradient descent elle yazılmıştır.

Kullanım:
    ag = SinirAgi([2, 32, 32, 3])        # 2 girdi, iki gizli katman, 3 sınıf
    ag.egit(X, y, epoch=2000, lr=0.5)
    ag.tahmin(X_yeni)
"""
from __future__ import annotations

import numpy as np


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)        # Sayısal kararlılık: büyük üslerde taşmayı önler
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(olasiliklar, y):
    n = len(y)
    return -np.log(olasiliklar[np.arange(n), y] + 1e-12).mean()


class SinirAgi:
    def __init__(self, katmanlar: list[int], tohum: int = 0):
        rng = np.random.default_rng(tohum)
        self.W, self.b = [], []
        for girdi, cikti in zip(katmanlar[:-1], katmanlar[1:]):
            # He başlatması: ReLU için küçük, rastgele, katman boyutuna göre ölçekli
            self.W.append(rng.normal(0, np.sqrt(2 / girdi), (girdi, cikti)))
            self.b.append(np.zeros(cikti))

    # ---------------- İLERİ ----------------
    def ileri(self, X):
        """Her istasyonun girdisini ve ara sonucunu (z) saklar: geri dönüşte lazım olacak."""
        self._aktivasyonlar = [X]
        self._zler = []
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            self._zler.append(z)
            a = softmax(z) if i == len(self.W) - 1 else relu(z)
            self._aktivasyonlar.append(a)
        return a

    # ---------------- GERİ ----------------
    def geri(self, y):
        """Backpropagation: suçu sondan başa dağıtır, her W ve b için gradient döndürür."""
        n = len(y)
        olasilik = self._aktivasyonlar[-1]
        d = olasilik.copy()
        d[np.arange(n), y] -= 1                 # softmax + cross-entropy türevi: tahmin - doğru
        d /= n

        dW, db = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            girdi = self._aktivasyonlar[i]
            dW[i] = girdi.T @ d                 # bu istasyonun suç payı
            db[i] = d.sum(axis=0)
            if i > 0:
                d = d @ self.W[i].T             # suçu bir önceki istasyona aktar
                d[self._zler[i - 1] <= 0] = 0   # ReLU: kapalı nöron suç almaz
        return dW, db

    # ---------------- EĞİTİM ----------------
    def kayip(self, X, y):
        return cross_entropy(self.ileri(X), y)

    def egit(self, X, y, epoch=1000, lr=0.5, batch=None, rapor_araligi=0, geri_cagir=None, tohum=0):
        rng = np.random.default_rng(tohum)
        gecmis = []
        n = len(X)
        batch = batch or n
        for e in range(1, epoch + 1):
            sira = rng.permutation(n)
            for bas in range(0, n, batch):
                idx = sira[bas:bas + batch]
                self.ileri(X[idx])
                dW, db = self.geri(y[idx])
                for i in range(len(self.W)):
                    self.W[i] -= lr * dW[i]
                    self.b[i] -= lr * db[i]
            kayip = self.kayip(X, y)
            gecmis.append(kayip)
            if rapor_araligi and e % rapor_araligi == 0:
                print(f"   epoch {e:>5}: loss {kayip:.4f}  doğruluk %{self.dogruluk(X, y) * 100:.1f}")
            if geri_cagir:
                geri_cagir(e, self)
        return gecmis

    def tahmin_olasilik(self, X):
        return self.ileri(X)

    def tahmin(self, X):
        return self.ileri(X).argmax(axis=1)

    def dogruluk(self, X, y):
        return (self.tahmin(X) == y).mean()

    def parametre_sayisi(self):
        return sum(W.size + b.size for W, b in zip(self.W, self.b))
