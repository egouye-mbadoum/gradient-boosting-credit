"""Préparation des données de crédit et modèles utilisés dans l'application.

Toutes les pages de l'application passent par ce module, ce qui garantit
que le découpage apprentissage / test et le codage des variables sont
identiques partout.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DOSSIER = Path(__file__).resolve().parent
FICHIER = DOSSIER / "donnees" / "credit_clients.csv"

GRAINE = 42
PART_TEST = 0.20

# Coûts du TD1, en milliers de FCFA
COUT_FN = 500  # crédit accordé à un futur défaillant
COUT_FP = 100  # bon client refusé : marge perdue

NUMERIQUES = [
    "age",
    "revenu_mensuel_kfcfa",
    "anciennete_banque_ans",
    "solde_moyen_kfcfa",
    "nb_credits_anterieurs",
    "incidents_paiement_12m",
    "montant_credit_kfcfa",
    "duree_credit_mois",
    "taux_endettement",
]
STATUTS = ["Salarié", "Indépendant", "Retraité", "Sans emploi"]

LIBELLES = {
    "age": "Âge",
    "revenu_mensuel_kfcfa": "Revenu mensuel",
    "anciennete_banque_ans": "Ancienneté banque",
    "solde_moyen_kfcfa": "Solde moyen",
    "nb_credits_anterieurs": "Crédits antérieurs",
    "incidents_paiement_12m": "Incidents (12 mois)",
    "montant_credit_kfcfa": "Montant du crédit",
    "duree_credit_mois": "Durée du crédit",
    "taux_endettement": "Taux d'endettement",
    "garantie": "Garantie",
    "mobile_banking": "Mobile banking",
    "statut_Indépendant": "Statut : indépendant",
    "statut_Retraité": "Statut : retraité",
    "statut_Sans emploi": "Statut : sans emploi",
}

# Réglage retenu après la recherche par validation croisée (analyse.py)
PARAMS_GB = dict(
    learning_rate=0.02,
    n_estimators=400,
    max_depth=2,
    min_samples_leaf=30,
    subsample=0.8,
)


def charger(chemin=FICHIER):
    return pd.read_csv(chemin)


def coder(df):
    """Passe des colonnes brutes du fichier aux variables numériques du modèle.

    Le salarié sert de modalité de référence pour le statut professionnel.
    Les valeurs manquantes du revenu sont laissées telles quelles : chaque
    modèle les traite à sa façon.
    """
    X = df[NUMERIQUES].astype(float).copy()
    X["garantie"] = (df["garantie"] == "Oui").astype(int)
    X["mobile_banking"] = (df["mobile_banking"] == "Oui").astype(int)
    for s in STATUTS[1:]:
        X[f"statut_{s}"] = (df["statut_pro"] == s).astype(int)
    return X


def decouper(df):
    X = coder(df)
    y = df["defaut"].astype(int)
    return train_test_split(
        X, y, test_size=PART_TEST, stratify=y, random_state=GRAINE
    )


def regle_comite(df):
    """Règle actuelle : refus si endettement > 40 % ou au moins 2 incidents."""
    return (
        (df["taux_endettement"] > 0.40) | (df["incidents_paiement_12m"] >= 2)
    ).astype(int)


def gradient_boosting(**reglages):
    p = {**PARAMS_GB, **reglages}
    return make_pipeline(
        SimpleImputer(strategy="median"),
        GradientBoostingClassifier(random_state=GRAINE, **p),
    )


def catalogue():
    return {
        "Gradient boosting": gradient_boosting(),
        "Gradient boosting (histogrammes)": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_depth=3,
            min_samples_leaf=30, random_state=GRAINE,
        ),
        "Régression logistique": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000),
        ),
        "Forêt aléatoire": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=500, min_samples_leaf=10,
                random_state=GRAINE, n_jobs=-1,
            ),
        ),
    }


def plis():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)


def cout(y, decision):
    y = np.asarray(y)
    d = np.asarray(decision)
    fn = int(((d == 0) & (y == 1)).sum())
    fp = int(((d == 1) & (y == 0)).sum())
    return COUT_FN * fn + COUT_FP * fp


def meilleur_seuil(y, proba):
    grille = np.round(np.arange(0.02, 0.81, 0.01), 2)
    couts = np.array([cout(y, (proba >= s).astype(int)) for s in grille])
    return float(grille[couts.argmin()]), grille, couts / len(y)


def matrice(y, decision):
    y = np.asarray(y)
    d = np.asarray(decision)
    return {
        "VP": int(((d == 1) & (y == 1)).sum()),
        "FN": int(((d == 0) & (y == 1)).sum()),
        "FP": int(((d == 1) & (y == 0)).sum()),
        "VN": int(((d == 0) & (y == 0)).sum()),
    }


def indicateurs_seuil(y, decision):
    m = matrice(y, decision)
    n = sum(m.values())
    vp, fn, fp, vn = m["VP"], m["FN"], m["FP"], m["VN"]
    rappel = vp / (vp + fn) if vp + fn else 0.0
    precision = vp / (vp + fp) if vp + fp else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
    return {
        "exactitude": (vp + vn) / n,
        "rappel": rappel,
        "précision": precision,
        "spécificité": vn / (vn + fp) if vn + fp else 0.0,
        "F-mesure": f1,
        "coût par demandeur": cout(y, decision) / n,
    }


def evaluer(modeles, X_app, y_app, X_test, y_test):
    """Validation croisée sur l'apprentissage, puis un seul passage sur le test."""
    lignes, probas_test, probas_cv = [], {}, {}
    for nom, m in modeles.items():
        p_cv = cross_val_predict(m, X_app, y_app, cv=plis(), method="predict_proba")[:, 1]
        seuil, _, _ = meilleur_seuil(y_app, p_cv)
        debut = time.perf_counter()
        m.fit(X_app, y_app)
        duree = time.perf_counter() - debut
        p = m.predict_proba(X_test)[:, 1]
        probas_test[nom], probas_cv[nom] = p, p_cv
        ind = indicateurs_seuil(y_test, (p >= seuil).astype(int))
        lignes.append({
            "modèle": nom,
            "AUROC (VC)": roc_auc_score(y_app, p_cv),
            "AUROC (test)": roc_auc_score(y_test, p),
            "Gini (test)": 2 * roc_auc_score(y_test, p) - 1,
            "précision moyenne": average_precision_score(y_test, p),
            "log-loss": log_loss(y_test, p),
            "Brier": brier_score_loss(y_test, p),
            "seuil": seuil,
            **ind,
            "temps (s)": duree,
        })
    return pd.DataFrame(lignes).set_index("modèle"), probas_test, probas_cv


CACHE = DOSSIER / "donnees" / "resultats.joblib"
SUIVI_DEFAUT = (0.1, 3, 400, 1.0, 1)


def suivi_pertes(X_app, y_app, taux, profondeur, n_arbres, sous_ech, min_feuille):
    """Log-loss d'apprentissage et de validation après chaque arbre."""
    X_a, X_v, y_a, y_v = train_test_split(
        X_app, y_app, test_size=0.25, stratify=y_app, random_state=GRAINE
    )
    imp = SimpleImputer(strategy="median").fit(X_a)
    X_a, X_v = imp.transform(X_a), imp.transform(X_v)
    gb = GradientBoostingClassifier(
        learning_rate=taux, max_depth=profondeur, n_estimators=n_arbres,
        subsample=sous_ech, min_samples_leaf=min_feuille, random_state=GRAINE,
    ).fit(X_a, y_a)

    def pertes(X, y):
        F = np.array([f.ravel() for f in gb.staged_decision_function(X)])
        y = np.asarray(y)
        return np.mean(np.logaddexp(0, F) - y * F, axis=1)

    return pertes(X_a, y_a), pertes(X_v, y_v)


def calculer_tout():
    """Tous les résultats lourds : validation croisée, ajustements, importances."""
    from sklearn.inspection import permutation_importance

    df = charger()
    X_app, X_test, y_app, y_test = decouper(df)
    modeles = catalogue()
    tab, p_test, p_cv = evaluer(modeles, X_app, y_app, X_test, y_test)
    imp = {}
    for nom in ("Gradient boosting", "Régression logistique"):
        r = permutation_importance(modeles[nom], X_test, y_test, scoring="roc_auc",
                                   n_repeats=15, random_state=GRAINE)
        imp[nom] = pd.Series(r.importances_mean, index=X_test.columns)
    import sklearn

    suivi = (SUIVI_DEFAUT, suivi_pertes(X_app, y_app, *SUIVI_DEFAUT))
    return dict(suivi_defaut=suivi, version=sklearn.__version__, X_app=X_app, X_test=X_test, y_app=y_app, y_test=y_test, tab=tab,
                p_test=p_test, p_cv=p_cv, modeles=modeles, importances=pd.DataFrame(imp))


def resultats_precalcules():
    """Charge les résultats enregistrés ; les recalcule s'ils manquent ou sont illisibles."""
    import joblib
    import sklearn

    if CACHE.exists():
        try:
            res = joblib.load(CACHE)
            if res.get("version") == sklearn.__version__:
                return res
        except Exception:
            pass
    res = calculer_tout()
    try:
        joblib.dump(res, CACHE, compress=3)
    except OSError:
        pass
    return res


def courbes_apprentissage(X_app, y_app, taux=(0.02, 0.1, 0.5), n_arbres=600):
    """Log-loss après chaque arbre, en apprentissage et en validation."""
    X_a, X_v, y_a, y_v = train_test_split(
        X_app, y_app, test_size=0.25, stratify=y_app, random_state=GRAINE
    )
    imp = SimpleImputer(strategy="median").fit(X_a)
    X_a, X_v = imp.transform(X_a), imp.transform(X_v)
    sortie = {}
    for nu in taux:
        gb = GradientBoostingClassifier(
            learning_rate=nu, n_estimators=n_arbres, max_depth=3,
            random_state=GRAINE,
        ).fit(X_a, y_a)
        app = [log_loss(y_a, p[:, 1]) for p in gb.staged_predict_proba(X_a)]
        val = [log_loss(y_v, p[:, 1]) for p in gb.staged_predict_proba(X_v)]
        sortie[nu] = (np.array(app), np.array(val))
    return sortie


def dependance(modele, X, variable, grille):
    """Dépendance partielle : probabilité moyenne quand on fixe une variable."""
    valeurs = []
    Z = X.copy()
    for v in grille:
        Z[variable] = v
        valeurs.append(modele.predict_proba(Z)[:, 1].mean())
    return np.array(valeurs)


if __name__ == "__main__":
    # python modele.py : recalcule et enregistre les résultats
    if CACHE.exists():
        CACHE.unlink()
    resultats_precalcules()
    print("Résultats enregistrés dans", CACHE)
