"""Régression logistique avec NumPy.

Notation habituelle des cours de machine learning :
    X       : tableau (m, n), m exemples et n variables (features)
    y       : tableau (m,), 1 = le client part, 0 = le client reste
    w, b    : les paramètres que le modèle apprend
    alpha   : le taux d'apprentissage (learning rate)
    lambda_ : la force de la régularisation
"""

import numpy as np


def sigmoid(z):
    """Transforme n'importe quel nombre en une probabilité entre 0 et 1."""
    return 1 / (1 + np.exp(-z))


def predict_proba(X, w, b):
    """Probabilité que y = 1 pour chaque ligne de X."""
    return sigmoid(X @ w + b)


def compute_cost(X, y, w, b, lambda_=0.0):
    """Coût logistique (log loss) moyen, plus la pénalité sur les poids."""
    m = len(y)
    p = predict_proba(X, w, b)
    p = np.clip(p, 1e-15, 1 - 1e-15)  # évite log(0)
    perte = -y * np.log(p) - (1 - y) * np.log(1 - p)
    return np.sum(perte) / m + lambda_ / (2 * m) * np.sum(w**2)


def compute_gradient(X, y, w, b, lambda_=0.0):
    """Dérivées partielles du coût par rapport à w et à b."""
    m = len(y)
    erreurs = predict_proba(X, w, b) - y
    dj_dw = X.T @ erreurs / m + lambda_ / m * w
    dj_db = np.sum(erreurs) / m
    return dj_dw, dj_db


def gradient_descent(X, y, alpha, nb_iterations, lambda_=0.0):
    """Apprend w et b en partant de zéro. Renvoie w, b et l'historique du coût."""
    w = np.zeros(X.shape[1])
    b = 0.0
    historique = [compute_cost(X, y, w, b, lambda_)]
    for _ in range(nb_iterations):
        # Mise à jour simultanée : les deux dérivées d'abord, les paramètres ensuite.
        dj_dw, dj_db = compute_gradient(X, y, w, b, lambda_)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        historique.append(compute_cost(X, y, w, b, lambda_))
    return w, b, historique


def mesures(y, y_pred):
    """Compte les quatre cas possibles et calcule les mesures habituelles."""
    vp = int(np.sum((y_pred == 1) & (y == 1)))  # départs bien détectés
    fp = int(np.sum((y_pred == 1) & (y == 0)))  # fausses alertes
    fn = int(np.sum((y_pred == 0) & (y == 1)))  # départs ratés
    vn = int(np.sum((y_pred == 0) & (y == 0)))  # clients fidèles bien reconnus
    precision = vp / (vp + fp) if vp + fp else 0.0
    rappel = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
    return {"exactitude": (vp + vn) / len(y), "précision": precision, "rappel": rappel,
            "F1": f1, "VP": vp, "FP": fp, "FN": fn, "VN": vn}
