"""Gradient boosting écrit à la main, pour l'onglet pédagogique.

Le même code sert à la régression et à la classification : seules la
constante de départ, la formule du pseudo-résidu et la valeur des feuilles
changent d'un problème à l'autre.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def sigmoide(f):
    return 1.0 / (1.0 + np.exp(-f))


class PerteQuadratique:
    nom = "quadratique"

    def depart(self, y):
        return y.mean()

    def residu(self, y, f):
        return y - f

    def feuille(self, y, f, r):
        return r.mean()

    def valeur(self, y, f):
        return np.mean((y - f) ** 2)


class PerteLogistique:
    nom = "logistique"

    def depart(self, y):
        p = y.mean()
        return np.log(p / (1 - p))

    def residu(self, y, f):
        return y - sigmoide(f)

    def feuille(self, y, f, r):
        # pas de Newton (Friedman, 2001)
        p = sigmoide(f)
        return r.sum() / max((p * (1 - p)).sum(), 1e-12)

    def valeur(self, y, f):
        p = np.clip(sigmoide(f), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class Boosting:
    def __init__(self, perte, n_arbres=50, taux=0.1, profondeur=1, min_feuille=1):
        self.perte = perte
        self.n_arbres = n_arbres
        self.taux = taux
        self.profondeur = profondeur
        self.min_feuille = min_feuille

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.f0 = self.perte.depart(y)
        f = np.full(len(y), self.f0)
        self.arbres, self.valeurs = [], []
        self.historique = [self.perte.valeur(y, f)]
        for _ in range(self.n_arbres):
            r = self.perte.residu(y, f)
            arbre = DecisionTreeRegressor(
                max_depth=self.profondeur, min_samples_leaf=self.min_feuille
            ).fit(X, r)
            feuilles = arbre.apply(X)
            gamma = {
                k: self.perte.feuille(y[feuilles == k], f[feuilles == k], r[feuilles == k])
                for k in np.unique(feuilles)
            }
            f = f + self.taux * np.array([gamma[k] for k in feuilles])
            self.arbres.append(arbre)
            self.valeurs.append(gamma)
            self.historique.append(self.perte.valeur(y, f))
        return self

    def score(self, X, m=None):
        """F_m(x) : la somme des m premiers arbres (tous par défaut)."""
        X = np.asarray(X, dtype=float)
        m = len(self.arbres) if m is None else m
        f = np.full(len(X), self.f0)
        for arbre, gamma in zip(self.arbres[:m], self.valeurs[:m]):
            f = f + self.taux * np.array([gamma[k] for k in arbre.apply(X)])
        return f

    def etapes(self, X):
        """Score après chaque arbre, de F_0 à F_M."""
        X = np.asarray(X, dtype=float)
        f = np.full(len(X), self.f0)
        sortie = [f.copy()]
        for arbre, gamma in zip(self.arbres, self.valeurs):
            f = f + self.taux * np.array([gamma[k] for k in arbre.apply(X)])
            sortie.append(f.copy())
        return np.array(sortie)


# Petit exemple du rapport : six loyers à Yaoundé (milliers de FCFA)
LOYERS = {
    "appartement": ["A", "B", "C", "D", "E", "F"],
    "quartier": ["Biyem-Assi", "Biyem-Assi", "Bastos", "Bastos", "Mendong", "Bastos"],
    "surface": [40, 55, 70, 90, 60, 100],
    "loyer": [60, 80, 150, 200, 70, 240],
}


def matrice_loyers():
    q = np.array(LOYERS["quartier"])
    return np.column_stack([
        q == "Bastos", q == "Biyem-Assi", q == "Mendong", LOYERS["surface"]
    ]).astype(float)
