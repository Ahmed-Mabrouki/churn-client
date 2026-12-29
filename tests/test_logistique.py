"""Lancer avec : python -m pytest"""

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from logistique import compute_cost, compute_gradient, gradient_descent, mesures, sigmoid


def donnees():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = (rng.random(300) < sigmoid(X @ np.array([1.5, -1.0, 0.5]) - 0.5)).astype(int)
    return X, y


def test_sigmoid():
    assert sigmoid(0) == 0.5
    assert np.isclose(sigmoid(2) + sigmoid(-2), 1)


def test_cout_de_depart():
    # Avec w = 0 et b = 0, toutes les probabilités valent 0.5 : le coût est ln(2).
    X, y = donnees()
    assert np.isclose(compute_cost(X, y, np.zeros(3), 0.0), np.log(2))


def test_gradient_proche_de_la_pente_mesuree():
    X, y = donnees()
    w, b, eps, lam = np.array([0.3, 0.1, -0.2]), 0.4, 1e-5, 2.0
    dj_dw, dj_db = compute_gradient(X, y, w, b, lam)
    for j in range(3):
        d = np.zeros(3)
        d[j] = eps
        pente = (compute_cost(X, y, w + d, b, lam) - compute_cost(X, y, w - d, b, lam)) / (2 * eps)
        assert np.isclose(dj_dw[j], pente, atol=1e-7)
    pente_b = (compute_cost(X, y, w, b + eps, lam) - compute_cost(X, y, w, b - eps, lam)) / (2 * eps)
    assert np.isclose(dj_db, pente_b, atol=1e-7)


def test_meme_resultat_que_scikit_learn():
    # La régularisation par défaut de scikit-learn correspond à lambda = 1.
    X, y = donnees()
    w, b, _ = gradient_descent(X, y, alpha=0.5, nb_iterations=3000, lambda_=1.0)
    modele = LogisticRegression(tol=1e-8, max_iter=1000).fit(X, y)
    assert np.allclose(w, modele.coef_[0], atol=1e-4)
    assert np.isclose(b, modele.intercept_[0], atol=1e-4)


def test_mesures():
    r = mesures(np.array([1, 1, 1, 0, 0]), np.array([1, 0, 1, 1, 0]))
    assert (r["VP"], r["FP"], r["FN"], r["VN"]) == (2, 1, 1, 1)
    assert np.isclose(r["précision"], 2 / 3) and np.isclose(r["rappel"], 2 / 3)
    assert r["exactitude"] == 0.6
