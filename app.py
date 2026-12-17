"""Gradient boosting et risque de crédit : tableau d'analyse.

Lancement : streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

import boosting_maison as BM
import innovations as INV
import modele as M
import style as S

st.set_page_config(page_title="Gradient boosting · risque de crédit", layout="wide")
S.appliquer()

AUTEURS = "BANHORO Bayo Donald · EGOUYE Mbadoum · MENDRIKA Miranto And'ria · LIMA Christin · DUVACEL"


# ---------------------------------------------------------------------------
# Calculs mis en cache
# ---------------------------------------------------------------------------

@st.cache_data
def donnees():
    return M.charger()


@st.cache_resource(show_spinner="Chargement des modèles…")
def resultats():
    return M.resultats_precalcules()


@st.cache_data(show_spinner="Construction des arbres…")
def suivi_pertes(taux, profondeur, n_arbres, sous_ech, min_feuille):
    R = resultats()
    defaut = R.get("suivi_defaut")
    if defaut and defaut[0] == (taux, profondeur, n_arbres, sous_ech, min_feuille):
        return defaut[1]
    return M.suivi_pertes(R["X_app"], R["y_app"], taux, profondeur, n_arbres, sous_ech, min_feuille)


def importances():
    return resultats()["importances"]


@st.cache_resource(show_spinner=False)
def boosting_endettement(taux, profondeur):
    R = resultats()
    return BM.Boosting(BM.PerteLogistique(), n_arbres=300, taux=taux, profondeur=profondeur,
                       min_feuille=20).fit(R["X_app"][["taux_endettement"]].to_numpy(), R["y_app"])


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

df = donnees()


# ---------------------------------------------------------------------------
# I. Le portefeuille
# ---------------------------------------------------------------------------

def section_portefeuille():
    S.bandeau("Banque commerciale · zone CEMAC · crédits à la consommation",
              "Qui fait défaut, et peut-on le prévoir ?",
              "2 000 crédits arrivés à échéance, dont on connaît l'issue. Montants en milliers de FCFA.")

    S.chiffres([
        (S.nombre(len(df), 0), "crédits observés"),
        (S.pct(df["defaut"].mean()), "ont fait défaut"),
        (S.nombre(df["revenu_mensuel_kfcfa"].isna().sum(), 0), "revenus non déclarés"),
        ("500 / 100", "coût d'un défaut / d'un refus à tort (kFCFA)"),
    ])

    st.markdown(
        "La direction des risques veut savoir quels emprunteurs font défaut et décider, pour un "
        "nouveau demandeur, d'accorder ou non le crédit. Aujourd'hui, le comité refuse un dossier "
        "dès que le **taux d'endettement dépasse 40 %** ou que le client a eu **au moins deux "
        "incidents de paiement** dans l'année. La question posée ici est simple : un gradient "
        "boosting décide-t-il mieux que cette règle, et mieux qu'une régression logistique ?"
    )

    st.markdown("## Le défaut selon le profil")
    g, d = st.columns([1, 2.4])
    variables = {
        "Taux d'endettement": "taux_endettement",
        "Incidents de paiement (12 mois)": "incidents_paiement_12m",
        "Statut professionnel": "statut_pro",
        "Âge": "age",
        "Ancienneté à la banque": "anciennete_banque_ans",
        "Revenu mensuel": "revenu_mensuel_kfcfa",
        "Solde moyen": "solde_moyen_kfcfa",
        "Montant du crédit": "montant_credit_kfcfa",
        "Durée du crédit": "duree_credit_mois",
        "Garantie": "garantie",
        "Mobile banking": "mobile_banking",
    }
    with g:
        nom = st.selectbox("Variable", list(variables))
        col = variables[nom]
        st.markdown(
            "<div style='font-size:.92rem;color:#475569'>Chaque barre donne le taux de défaut "
            "observé dans un groupe de clients ; le trait horizontal rappelle le taux moyen "
            "du portefeuille.</div>", unsafe_allow_html=True)

    serie = df[col]
    if col == "taux_endettement":
        groupes = pd.cut(serie, [0, .2, .3, .4, .5, .6, 2],
                         labels=["< 20 %", "20-30 %", "30-40 %", "40-50 %", "50-60 %", "> 60 %"], right=False)
    elif col == "incidents_paiement_12m":
        groupes = serie.clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3 ou plus"})
    elif col == "revenu_mensuel_kfcfa":
        groupes = pd.qcut(serie, 5, precision=0).astype(str).where(serie.notna(), "non déclaré")
    elif serie.dtype.kind in "if" and serie.nunique() > 6:
        groupes = pd.qcut(serie, 5, precision=0).astype(str)
    else:
        groupes = serie.astype(str)

    t = df.groupby(groupes, observed=True)["defaut"].agg(["mean", "size"]).reset_index()
    t.columns = ["groupe", "taux", "effectif"]
    fig = go.Figure(go.Bar(
        x=t["groupe"].astype(str), y=t["taux"], width=0.6,
        marker_color=[S.BRIQUE if v > df["defaut"].mean() else S.ENCRE for v in t["taux"]],
        customdata=t["effectif"],
        hovertemplate="%{x}<br>défaut : %{y:.1%}<br>%{customdata} clients<extra></extra>",
    ))
    fig.add_hline(y=df["defaut"].mean(), line=dict(color=S.BRIQUE, width=1, dash="dot"))
    fig.update_layout(height=360, yaxis_tickformat=".0%", yaxis_title="taux de défaut", xaxis_title=nom,
                      showlegend=False)
    with d:
        st.plotly_chart(fig, width="stretch")

    if col == "taux_endettement":
        S.marge("le risque reste contenu sous 40 % d'endettement puis augmente nettement. "
                "C'est ce seuil qu'utilise le comité ; reste à savoir si un modèle le retrouve seul.",
                "Lecture")
    elif col == "incidents_paiement_12m":
        S.marge(f"seuls {int((df[col] >= 3).sum())} clients ont eu trois incidents ou plus. "
                "Sur si peu de cas, aucun modèle ne peut estimer le risque avec précision.", "Lecture")

    st.markdown("## Nature des variables")
    nature = pd.DataFrame([
        ["defaut", "qualitative binaire", "variable à expliquer : classification, coût logistique"],
        ["âge, revenu, ancienneté, solde, montant, endettement", "quantitatives continues", "gardées telles quelles, sans standardisation"],
        ["crédits antérieurs, incidents", "comptages", "gardés tels quels"],
        ["durée du crédit", "discrète ordonnée (12 à 60 mois)", "traitée comme un nombre"],
        ["statut professionnel", "nominale à 4 modalités", "trois indicatrices, « salarié » en référence"],
        ["garantie, mobile banking", "binaires", "codées 0 / 1"],
        ["revenu (43 manquants)", "valeurs manquantes", "médiane de l'apprentissage, ou gestion native"],
        ["id_client", "identifiant", "écarté"],
    ], columns=["variables", "nature", "traitement"])
    S.tableau(nature)

    with st.expander("Voir les premières lignes du fichier"):
        st.dataframe(df.head(50), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# II. Le boosting à la main
# ---------------------------------------------------------------------------

def regle_arbre(arbre, noms):
    t = arbre.tree_
    if t.feature[0] < 0:
        return "aucune coupure"
    var, seuil = noms[t.feature[0]], t.threshold[0]
    if var.startswith("quartier"):
        return f"{var} ?"
    return f"{var} ≤ {seuil:g}".replace(".", ",")


def section_main():
    S.bandeau("Comprendre le boosting", "Le boosting à la main",
              "Le même code, écrit sans bibliothèque de boosting, traite une régression et une classification.")

    st.markdown(
        "Le principe tient en trois lignes : on part d'une constante, on calcule ce que le modèle "
        "se trompe encore à prédire (le pseudo-résidu), on ajuste un petit arbre sur ces erreurs et "
        "on en ajoute une fraction ν à la prédiction. Pour passer de la régression à la "
        "classification, **seule la formule du pseudo-résidu change** : `y − F` dans un cas, "
        "`y − p` dans l'autre."
    )

    onglet1, onglet2 = st.tabs(["Six loyers à Yaoundé", "Endettement et défaut"])

    with onglet1:
        g, d = st.columns([1, 2])
        with g:
            nu = st.select_slider("Taux d'apprentissage ν", [0.1, 0.2, 0.3, 0.5, 0.7, 1.0], value=0.5)
            m = st.slider("Nombre d'arbres", 0, 40, 2)
        X = BM.matrice_loyers()
        y = np.array(BM.LOYERS["loyer"], dtype=float)
        mod = BM.Boosting(BM.PerteQuadratique(), n_arbres=40, taux=nu, profondeur=1).fit(X, y)
        etapes = mod.etapes(X)
        noms = ["quartier = Bastos", "quartier = Biyem-Assi", "quartier = Mendong", "surface"]

        t = pd.DataFrame(BM.LOYERS)
        t.columns = ["appartement", "quartier", "surface (m²)", "loyer réel"]
        t["prédiction"] = etapes[m]
        t["erreur restante"] = y - etapes[m]
        with d:
            S.tableau(t, numeriques=("surface (m²)", "loyer réel", "prédiction", "erreur restante"),
                      formats={"prédiction": lambda v: S.nombre(v), "erreur restante": lambda v: S.nombre(v)})

        historique = np.array(mod.historique)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.arange(41), y=historique, mode="lines+markers",
                                 line=dict(color=S.ENCRE, width=1.5), marker=dict(size=4),
                                 hovertemplate="%{x} arbres : %{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[m], y=[historique[m]], mode="markers",
                                 marker=dict(size=11, color=S.BRIQUE), hoverinfo="skip"))
        fig.update_layout(height=300, showlegend=False, xaxis_title="nombre d'arbres",
                          yaxis_title="erreur quadratique moyenne")
        with g:
            S.chiffres([(S.nombre(historique[m], 0), f"erreur quadratique après {m} arbre(s)")])
        st.plotly_chart(fig, width="stretch")

        regles = [f"<li>Arbre {k + 1} : <i>{regle_arbre(a, noms)}</i></li>"
                  for k, a in enumerate(mod.arbres[:min(m, 6)])]
        if regles:
            st.markdown("<ul style='columns:2'>" + "".join(regles) + "</ul>", unsafe_allow_html=True)
        S.marge("après une trentaine d'arbres, l'erreur sur ces six appartements est presque nulle : "
                "le modèle a appris leurs loyers par cœur. Il ne dirait rien de fiable sur un septième.",
                "Attention")

    with onglet2:
        R = resultats()
        g, d = st.columns([1, 2.4])
        with g:
            nu2 = st.select_slider("Taux ν", [0.02, 0.05, 0.1, 0.3, 0.5, 1.0], value=0.1, key="nu2")
            m2 = st.slider("Arbres", 0, 300, 30, key="m2")
            prof = st.radio("Profondeur des arbres", [1, 2, 3], horizontal=True, key="prof2")
        x_app = R["X_app"][["taux_endettement"]].to_numpy()
        x_val = R["X_test"][["taux_endettement"]].to_numpy()
        mod = boosting_endettement(nu2, prof)
        grille = np.linspace(0.02, 1.0, 300).reshape(-1, 1)
        p = BM.sigmoide(mod.score(grille, m2))

        tranches = pd.cut(df["taux_endettement"], np.arange(0, 1.05, 0.05))
        obs = df.groupby(tranches, observed=True)["defaut"].agg(["mean", "size"])
        obs = obs[obs["size"] >= 15]
        centres = [i.mid for i in obs.index]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=centres, y=obs["mean"], mode="markers", name="taux observé (tranches de 5 points)",
                                 marker=dict(color=S.GRIS, size=obs["size"] ** 0.5 * 1.3, line=dict(width=0))))
        fig.add_trace(go.Scatter(x=grille[:, 0], y=p, mode="lines", name=f"probabilité après {m2} arbres",
                                 line=dict(color=S.ENCRE, width=2, shape="hv")))
        fig.update_layout(height=380, xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                          xaxis_title="taux d'endettement", yaxis_title="probabilité de défaut")
        with d:
            st.plotly_chart(fig, width="stretch")

        y_val = R["y_test"].to_numpy()
        perte_val = [BM.PerteLogistique().valeur(y_val, f) for f in mod.etapes(x_val)]
        with g:
            S.chiffres([
                (S.nombre(mod.historique[m2], 3), "log-loss en apprentissage"),
                (S.nombre(perte_val[m2], 3), "log-loss sur le test"),
            ])
        S.marge("avec zéro arbre, la probabilité vaut 14,5 % pour tout le monde : c'est F₀, le log-odds "
                "du taux de défaut. Chaque arbre ajoute une marche ; en augmentant ν ou la profondeur, "
                "la courbe se met à suivre le bruit des tranches peu peuplées.", "Lecture")


# ---------------------------------------------------------------------------
# III. Comparer les modèles
# ---------------------------------------------------------------------------

def section_comparaison():
    R = resultats()
    tab = R["tab"]
    y_test = R["y_test"]
    test = df.loc[R["X_test"].index]
    regle = M.regle_comite(test)
    ind_regle = M.indicateurs_seuil(y_test, regle)
    cout_tout = M.cout(y_test, np.zeros(len(y_test))) / len(y_test)

    S.bandeau("Évaluer le modèle", "Le boosting face aux autres règles",
              "Réglages choisis par validation croisée à 5 blocs sur 1 600 crédits ; "
              "jugement final sur 400 crédits mis de côté dès le départ.")

    gb = tab.loc["Gradient boosting"]
    rl = tab.loc["Régression logistique"]
    S.chiffres([
        (S.nombre(gb["AUROC (test)"], 3), "AUROC du gradient boosting (test)"),
        (S.nombre(rl["AUROC (test)"], 3), "AUROC de la régression logistique"),
        (S.nombre(ind_regle["coût par demandeur"], 1), "coût par demandeur avec la règle du comité (kFCFA)"),
        (S.nombre(gb["coût par demandeur"], 1), "coût par demandeur avec le boosting (kFCFA)"),
    ])

    lignes = [["Tout accorder", "", "", "", "", "", S.nombre(cout_tout)],
              ["Règle du comité", "", "", "", S.pct(ind_regle["rappel"], 0), S.pct(ind_regle["spécificité"], 0),
               S.nombre(ind_regle["coût par demandeur"])]]
    for nom, r in tab.iterrows():
        lignes.append([nom, S.nombre(r["AUROC (VC)"], 3), S.nombre(r["AUROC (test)"], 3),
                       S.nombre(r["seuil"], 2), S.pct(r["rappel"], 0), S.pct(r["spécificité"], 0),
                       S.nombre(r["coût par demandeur"])])
    t = pd.DataFrame(lignes, columns=["règle de décision", "AUROC (VC)", "AUROC (test)", "seuil",
                                      "défauts détectés", "bons clients servis", "coût / demandeur"])
    S.tableau(t, numeriques=t.columns[1:])

    o1, o2, o3 = st.tabs(["Courbes ROC", "Précision-rappel", "Calibration"])
    styles = {
        "Gradient boosting": dict(color=S.ENCRE, width=2),
        "Gradient boosting (histogrammes)": dict(color=S.ARDOISE, width=1.8, dash="dot"),
        "Régression logistique": dict(color=S.BRIQUE, width=1.6),
        "Forêt aléatoire": dict(color=S.AMBRE, width=1.6, dash="dash"),
    }
    with o1:
        fig = go.Figure()
        for nom, p in R["p_test"].items():
            fpr, tpr, _ = roc_curve(y_test, p)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=nom, line=styles[nom], mode="lines"))
        fig.add_trace(go.Scatter(x=[1 - ind_regle["spécificité"]], y=[ind_regle["rappel"]], mode="markers",
                                 name="règle du comité", marker=dict(symbol="square", size=11, color=S.BRIQUE)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="hasard",
                                 line=dict(color=S.FILET, width=1)))
        fig.update_layout(height=460, xaxis_title="bons clients refusés à tort (1 − spécificité)",
                          yaxis_title="défauts détectés (rappel)")
        st.plotly_chart(fig, width="stretch")
        S.marge("la règle du comité n'est qu'un point : elle ne classe pas les clients, elle tranche. "
                "Toutes les courbes passent au-dessus de ce point, ce qui veut dire que chaque modèle "
                "peut détecter autant de défauts en refusant moins de bons clients.", "Lecture")
    with o2:
        fig = go.Figure()
        for nom, p in R["p_test"].items():
            pr, rc, _ = precision_recall_curve(y_test, p)
            fig.add_trace(go.Scatter(x=rc, y=pr, name=nom, line=styles[nom], mode="lines"))
        fig.add_hline(y=y_test.mean(), line=dict(color=S.FILET, width=1, dash="dot"))
        fig.update_layout(height=440, xaxis_title="rappel", yaxis_title="précision")
        st.plotly_chart(fig, width="stretch")
    with o3:
        fig = go.Figure()
        for nom in ("Gradient boosting", "Régression logistique"):
            frac, moy = calibration_curve(y_test, R["p_test"][nom], n_bins=8, strategy="quantile")
            fig.add_trace(go.Scatter(x=moy, y=frac, name=nom, mode="lines+markers", line=styles[nom]))
        fig.add_trace(go.Scatter(x=[0, .7], y=[0, .7], mode="lines", name="calibration parfaite",
                                 line=dict(color=S.FILET, width=1)))
        fig.update_layout(height=440, xaxis_title="probabilité prédite (moyenne du groupe)",
                          yaxis_title="taux de défaut observé", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        S.marge(f"score de Brier : {S.nombre(gb['Brier'], 3)} pour le boosting, "
                f"{S.nombre(rl['Brier'], 3)} pour la logistique. Plus il est bas, plus les probabilités "
                "sont fiables.", "Qualité des probabilités")

    st.markdown("## Ce qu'il faut en retenir")
    st.markdown(
        f"Le gradient boosting réduit le coût des erreurs d'environ "
        f"**{S.nombre(100 * (1 - gb['coût par demandeur'] / ind_regle['coût par demandeur']), 0)} %** "
        "par rapport à la règle du comité. Mais sur ces 2 000 crédits, il **ne fait pas mieux que la "
        "régression logistique** : les effets sont presque additifs et monotones, et un modèle "
        "linéaire suffit à les capter. Sa puissance ne sert que si les données contiennent des "
        "structures plus riches."
    )


# ---------------------------------------------------------------------------
# IV. Seuil
# ---------------------------------------------------------------------------

def section_seuil():
    R = resultats()
    S.bandeau("Évaluer le modèle", "Où placer le seuil de refus ?",
              "Un défaut coûte plus cher qu'un refus : le seuil de 50 % n'a aucune raison d'être le bon.")

    g, d = st.columns([1, 2.3])
    with g:
        nom = st.selectbox("Modèle", list(R["p_test"]), index=0)
        c_fn = st.number_input("Coût d'un défaut accordé (kFCFA)", 50, 2000, M.COUT_FN, step=50)
        c_fp = st.number_input("Coût d'un bon client refusé (kFCFA)", 10, 1000, M.COUT_FP, step=10)

    y_app, p_cv = R["y_app"].to_numpy(), R["p_cv"][nom]
    grille = np.round(np.arange(0.02, 0.81, 0.01), 2)
    couts = np.array([
        (c_fn * ((p_cv < s) & (y_app == 1)).sum() + c_fp * ((p_cv >= s) & (y_app == 0)).sum()) / len(y_app)
        for s in grille
    ])
    s_opt = float(grille[couts.argmin()])
    s_theo = c_fp / (c_fp + c_fn)

    with g:
        seuil = st.slider("Seuil retenu", 0.02, 0.80, s_opt, 0.01)
        S.chiffres([(S.nombre(s_opt, 2), "seuil optimal (validation croisée)"),
                    (S.nombre(s_theo, 2), "seuil théorique : coût d'un refus / (coût d'un refus + coût d'un défaut)")])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grille, y=couts, mode="lines", line=dict(color=S.ENCRE, width=2),
                             hovertemplate="seuil %{x:.2f} : %{y:.1f} kFCFA<extra></extra>"))
    fig.add_vline(x=s_theo, line=dict(color=S.GRIS, width=1, dash="dot"),
                  annotation_text="seuil théorique", annotation_position="top left")
    fig.add_vline(x=seuil, line=dict(color=S.BRIQUE, width=1.5))
    fig.update_layout(height=360, showlegend=False, xaxis_title="seuil de probabilité au-delà duquel on refuse",
                      yaxis_title="coût moyen par demandeur (kFCFA)")
    with d:
        st.plotly_chart(fig, width="stretch")
        st.caption("Courbe calculée sur les prédictions de validation croisée de l'apprentissage : "
                   "le jeu de test ne sert pas à choisir le seuil.")

    st.markdown("## Conséquences sur les 400 dossiers du test")
    y_test, p_test = R["y_test"].to_numpy(), R["p_test"][nom]
    dec = (p_test >= seuil).astype(int)
    m = M.matrice(y_test, dec)
    ind = M.indicateurs_seuil(y_test, dec)
    cout_test = (c_fn * m["FN"] + c_fp * m["FP"]) / len(y_test)

    a, b = st.columns([1.2, 1])
    with a:
        z = [[m["VP"], m["FN"]], [m["FP"], m["VN"]]]
        texte = [[f"{m['VP']}<br>défauts évités", f"{m['FN']}<br>défauts accordés"],
                 [f"{m['FP']}<br>bons clients refusés", f"{m['VN']}<br>bons clients servis"]]
        fig = go.Figure(go.Heatmap(
            z=z, x=["refusé", "accordé"], y=["a fait défaut", "a remboursé"], text=texte,
            texttemplate="%{text}", textfont=dict(size=15),
            colorscale=[[0, "#eff5fc"], [1, "#a9c6ea"]], showscale=False, hoverinfo="skip", xgap=3, ygap=3,
        ))
        fig.update_layout(height=300, yaxis_autorange="reversed", xaxis_side="top",
                          xaxis_showline=False, yaxis_showline=False, xaxis_ticks="", yaxis_ticks="")
        st.plotly_chart(fig, width="stretch")
    with b:
        t = pd.DataFrame({
            "indicateur": ["défauts détectés (rappel)", "précision des refus", "bons clients servis (spécificité)",
                           "exactitude", "F-mesure", "coût par demandeur"],
            "valeur": [S.pct(ind["rappel"]), S.pct(ind["précision"]), S.pct(ind["spécificité"]),
                       S.pct(ind["exactitude"]), S.nombre(ind["F-mesure"], 3), S.nombre(cout_test) + " kFCFA"],
        })
        S.tableau(t, numeriques=("valeur",))
    S.marge("l'exactitude est trompeuse ici : en accordant tous les crédits, la banque aurait raison "
            f"dans {S.pct(1 - y_test.mean(), 1)} des cas sans détecter un seul défaut.", "Piège")


# ---------------------------------------------------------------------------
# V. Réglages
# ---------------------------------------------------------------------------

def section_reglages():
    S.bandeau("Évaluer le modèle", "Régler sans sur-apprendre",
              "Le boosting se construit arbre par arbre : on peut suivre l'erreur après chaque ajout.")

    g, d = st.columns([1, 2.4])
    with g:
        nu = st.select_slider("Taux d'apprentissage ν", [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], value=0.1)
        prof = st.slider("Profondeur des arbres", 1, 6, 3)
        n = st.slider("Nombre maximal d'arbres", 50, 800, 400, step=50)
        sous = st.select_slider("Part des données par arbre", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], value=1.0)
        feuille = st.select_slider("Effectif minimal par feuille", [1, 5, 10, 20, 30, 50], value=1)

    app, val = suivi_pertes(nu, prof, n, sous, feuille)
    k = int(val.argmin())
    x = np.arange(1, len(app) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=app, name="apprentissage", line=dict(color=S.GRIS, width=1.4, dash="dash")))
    fig.add_trace(go.Scatter(x=x, y=val, name="validation", line=dict(color=S.ENCRE, width=2)))
    fig.add_trace(go.Scatter(x=[k + 1], y=[val[k]], mode="markers", name="arrêt conseillé",
                             marker=dict(color=S.BRIQUE, size=10)))
    fig.update_layout(height=420, xaxis_title="nombre d'arbres", yaxis_title="log-loss",
                      yaxis_range=[0, max(0.7, min(val.max(), 1.5) + 0.05)])
    with d:
        st.plotly_chart(fig, width="stretch")

    S.chiffres([
        (str(k + 1), "arbres au minimum de la perte de validation"),
        (S.nombre(val[k], 3), "perte de validation au minimum"),
        (S.nombre(val[-1], 3), f"perte de validation après {n} arbres"),
        (S.nombre(app[-1], 3), f"perte d'apprentissage après {n} arbres"),
    ])
    S.marge("la perte d'apprentissage baisse toujours ; elle ne permet pas de choisir le modèle. "
            "La perte de validation baisse, touche un minimum puis remonte : au-delà, chaque arbre "
            "apprend du bruit. Essayer ν = 0,5 puis ν = 0,02 montre à quel point ce minimum dépend "
            "du pas.", "Lecture")
    st.markdown(
        "Le réglage retenu pour le reste de l'analyse vient d'une recherche sur grille "
        "(108 combinaisons, validation croisée à 5 blocs) : "
        f"ν = {S.nombre(M.PARAMS_GB['learning_rate'], 2)}, {M.PARAMS_GB['n_estimators']} arbres de "
        f"profondeur {M.PARAMS_GB['max_depth']}, au moins {M.PARAMS_GB['min_samples_leaf']} clients "
        f"par feuille, {S.pct(M.PARAMS_GB['subsample'], 0)} des données tirées pour chaque arbre."
    )


# ---------------------------------------------------------------------------
# VI. Lecture du modèle
# ---------------------------------------------------------------------------

def section_lecture():
    R = resultats()
    S.bandeau("Évaluer le modèle", "Ce que le modèle a appris",
              "Importance des variables et effet de chacune sur le risque prédit.")

    imp = importances().rename(index=M.LIBELLES).sort_values("Gradient boosting")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=imp.index, x=imp["Gradient boosting"], orientation="h", name="gradient boosting",
                         marker_color=S.ENCRE))
    fig.add_trace(go.Bar(y=imp.index, x=imp["Régression logistique"], orientation="h",
                         name="régression logistique", marker_color=S.BRIQUE))
    fig.update_layout(height=470, barmode="group", bargap=0.3,
                      xaxis_title="perte d'AUROC quand on brouille la variable (test)")
    st.plotly_chart(fig, width="stretch")

    st.markdown("## Effet d'une variable sur le risque")
    g, d = st.columns([1, 2.4])
    choix = {M.LIBELLES[c]: c for c in M.NUMERIQUES}
    with g:
        lib = st.selectbox("Variable", list(choix), index=list(choix).index("Taux d'endettement"))
    col = choix[lib]
    X_app = R["X_app"]
    if col in ("incidents_paiement_12m", "nb_credits_anterieurs"):
        grille = np.arange(0, int(df[col].max()) + 1)
    elif col == "duree_credit_mois":
        grille = np.array([12, 24, 36, 48, 60])
    else:
        lo, hi = np.nanpercentile(df[col], [1, 99])
        grille = np.linspace(lo, hi, 60)
    gb = M.dependance(R["modeles"]["Gradient boosting"], X_app, col, grille)
    rl = M.dependance(R["modeles"]["Régression logistique"], X_app, col, grille)

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=df[col], yaxis="y2", marker_color="#e3edf8", showlegend=False,
                               hoverinfo="skip", nbinsx=40))
    fig.add_trace(go.Scatter(x=grille, y=gb, name="gradient boosting", line=dict(color=S.ENCRE, width=2)))
    fig.add_trace(go.Scatter(x=grille, y=rl, name="régression logistique",
                             line=dict(color=S.BRIQUE, width=1.5, dash="dash")))
    fig.update_layout(height=400, yaxis_tickformat=".0%", yaxis_title="probabilité moyenne de défaut",
                      xaxis_title=lib,
                      yaxis2=dict(overlaying="y", side="right", showgrid=False, showticklabels=False,
                                  showline=False, ticks="", range=[0, None]))
    with d:
        st.plotly_chart(fig, width="stretch")
    with g:
        st.markdown("<div style='font-size:.92rem;color:#475569'>Dépendance partielle : on fixe la "
                    "variable à chaque valeur pour tous les clients et on fait la moyenne des "
                    "probabilités. En fond, la répartition des clients.</div>", unsafe_allow_html=True)

    if col == "taux_endettement":
        S.marge("la logistique impose une courbe lisse ; le boosting dessine un escalier : risque plat "
                "jusqu'à 39 %, puis une marche nette juste après 40 %. Il retrouve seul le seuil du comité.",
                "Seuil")
    elif col == "incidents_paiement_12m":
        S.marge("au-delà de deux incidents, il n'y a presque plus de clients. Le boosting fige alors sa "
                "prédiction, quand la logistique prolonge sa tendance : un arbre n'extrapole pas.",
                "Extrapolation")


# ---------------------------------------------------------------------------
# VII. Simulateur
# ---------------------------------------------------------------------------

def section_dossier():
    R = resultats()
    S.bandeau("Décider", "Étudier un nouveau dossier",
              "Saisir le profil d'un demandeur, comparer les trois façons de décider, "
              "motiver la décision et chercher un montage acceptable.")

    with st.form("dossier"):
        a, b, c = st.columns(3)
        with a:
            age = st.number_input("Âge", 18, 85, 34)
            statut = st.selectbox("Statut professionnel", M.STATUTS)
            revenu = st.number_input("Revenu mensuel (kFCFA, 0 si non déclaré)", 0, 5000, 250, step=10)
            anciennete = st.number_input("Ancienneté à la banque (années)", 0.0, 40.0, 4.0, step=0.5, format="%.1f")
        with b:
            solde = st.number_input("Solde moyen (kFCFA)", 0, 10000, 300, step=10)
            anterieurs = st.number_input("Crédits antérieurs", 0, 10, 1)
            incidents = st.number_input("Incidents de paiement (12 mois)", 0, 6, 1)
            garantie = st.radio("Garantie", ["Oui", "Non"], index=1, horizontal=True)
        with c:
            montant = st.number_input("Montant demandé (kFCFA)", 100, 15000, 3000, step=50)
            duree = st.select_slider("Durée (mois)", [12, 24, 36, 48, 60], value=36)
            endettement = st.slider("Taux d'endettement", 0.0, 1.3, 0.48, 0.01)
            mobile = st.radio("Mobile banking", ["Oui", "Non"], horizontal=True)
        st.form_submit_button("Évaluer le dossier")

    brut = pd.DataFrame([{
        "age": age, "statut_pro": statut, "revenu_mensuel_kfcfa": revenu if revenu > 0 else np.nan,
        "anciennete_banque_ans": anciennete, "solde_moyen_kfcfa": solde,
        "nb_credits_anterieurs": anterieurs, "incidents_paiement_12m": incidents,
        "montant_credit_kfcfa": montant, "duree_credit_mois": duree, "taux_endettement": endettement,
        "garantie": garantie, "mobile_banking": mobile,
    }])
    X = M.coder(brut)
    tab = R["tab"]
    p_gb = float(R["modeles"]["Gradient boosting"].predict_proba(X)[0, 1])
    p_rl = float(R["modeles"]["Régression logistique"].predict_proba(X)[0, 1])
    s_gb, s_rl = tab.loc["Gradient boosting", "seuil"], tab.loc["Régression logistique", "seuil"]
    refus_comite = bool(M.regle_comite(brut).iloc[0])

    def carte(titre, refus, detail):
        mot = "Refus" if refus else "Accord"
        classe = "refus" if refus else "accord"
        return (f'<div class="verdict v-{classe}"><div class="t">{titre}</div>'
                f'<div class="d {classe}">{mot}</div><div style="color:#475569">{detail}</div></div>')

    a, b, c = st.columns(3)
    a.markdown(carte("Règle du comité", refus_comite,
                     "endettement > 40 % ou au moins 2 incidents"), unsafe_allow_html=True)
    b.markdown(carte("Gradient boosting", p_gb >= s_gb,
                     f"risque estimé {S.pct(p_gb)} · seuil {S.pct(s_gb, 0)}"), unsafe_allow_html=True)
    c.markdown(carte("Régression logistique", p_rl >= s_rl,
                     f"risque estimé {S.pct(p_rl)} · seuil {S.pct(s_rl, 0)}"), unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=R["p_test"]["Gradient boosting"], nbinsx=40, marker_color="#bcd3ee",
                               hovertemplate="%{x}<br>%{y} clients<extra></extra>"))
    fig.add_vline(x=s_gb, line=dict(color=S.GRIS, width=1, dash="dot"),
                  annotation_text="seuil", annotation_position="top")
    fig.add_vline(x=p_gb, line=dict(color=S.BRIQUE, width=2),
                  annotation_text="ce dossier", annotation_position="top right")
    fig.update_layout(height=300, showlegend=False, xaxis_tickformat=".0%",
                      xaxis_title="risque estimé par le gradient boosting (clients du test)",
                      yaxis_title="clients")
    st.plotly_chart(fig, width="stretch")
    INV.bloc_decision(df, R, brut, p_gb, s_gb)
    if revenu == 0:
        S.marge("revenu non déclaré : il est remplacé par la médiane des revenus de l'apprentissage.",
                "Remarque")


# ---------------------------------------------------------------------------

def page_construction():
    INV.section_construction(df, resultats())


def page_chemin():
    INV.section_chemin(df, resultats())


def page_resultat():
    INV.section_resultat(df, resultats())


menu = {
    "": [
        st.Page(section_portefeuille, title="Accueil", url_path="accueil", default=True),
    ],
    "Comprendre le boosting": [
        st.Page(section_main, title="Le boosting à la main", url_path="a-la-main"),
        st.Page(page_construction, title="Le modèle se construit", url_path="construction"),
        st.Page(page_chemin, title="Le chemin d'un dossier", url_path="chemin"),
    ],
    "Évaluer le modèle": [
        st.Page(section_comparaison, title="Comparer les modèles", url_path="comparaison"),
        st.Page(section_seuil, title="Fixer le seuil de refus", url_path="seuil"),
        st.Page(section_reglages, title="Régler sans sur-apprendre", url_path="reglages"),
        st.Page(section_lecture, title="Ce que le modèle a appris", url_path="lecture"),
    ],
    "Décider": [
        st.Page(section_dossier, title="Étudier un dossier", url_path="dossier"),
        st.Page(page_resultat, title="Le compte de résultat", url_path="resultat"),
    ],
}
st.navigation(menu, position="top").run()

st.markdown(
    f"<div class='pied'>Travail pratique de machine learning · ISSEA, ISE 2, année 2026-2027 · "
    f"Enseignant : M. Cedrick DONFACK<br>{AUTEURS}</div>",
    unsafe_allow_html=True,
)
