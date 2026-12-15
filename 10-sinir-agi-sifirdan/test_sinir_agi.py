"""SinirAgi testleri: gradient kontrolü ve XOR. Çalıştır: pytest -v"""
import numpy as np
import pytest

from sinir_agi import SinirAgi, softmax


def test_softmax_toplami_bir():
    z = np.random.default_rng(0).normal(size=(5, 4)) * 100     # büyük sayılarla bile taşmamalı
    p = softmax(z)
    assert np.allclose(p.sum(axis=1), 1)
    assert np.all(p >= 0)


def test_cikti_sekli():
    ag = SinirAgi([3, 8, 5])
    assert ag.ileri(np.zeros((7, 3))).shape == (7, 5)


@pytest.mark.parametrize("katmanlar", [[2, 3], [2, 5, 3], [4, 6, 6, 3]])
def test_gradient_kontrolu(katmanlar):
    """Backprop'un verdiği türev, sayısal türevle aynı olmalı."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6, katmanlar[0]))
    y = rng.integers(0, katmanlar[-1], 6)
    ag = SinirAgi(katmanlar, tohum=2)

    ag.ileri(X)
    dW, db = ag.geri(y)

    h = 1e-6
    for i in range(len(ag.W)):
        for (r, c) in [(0, 0), (ag.W[i].shape[0] - 1, ag.W[i].shape[1] - 1)]:
            eski = ag.W[i][r, c]
            ag.W[i][r, c] = eski + h
            arti = ag.kayip(X, y)
            ag.W[i][r, c] = eski - h
            eksi = ag.kayip(X, y)
            ag.W[i][r, c] = eski
            sayisal = (arti - eksi) / (2 * h)
            assert dW[i][r, c] == pytest.approx(sayisal, rel=1e-4, abs=1e-7)


def test_xor_ogrenilir():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    ag = SinirAgi([2, 8, 2], tohum=3)
    ag.egit(X, y, epoch=2000, lr=0.5)
    assert ag.dogruluk(X, y) == 1.0


def test_egitim_kaybi_duser():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    ag = SinirAgi([2, 16, 2])
    gecmis = ag.egit(X, y, epoch=200, lr=0.5)
    assert gecmis[-1] < gecmis[0] * 0.5
