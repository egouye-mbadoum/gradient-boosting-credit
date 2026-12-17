"""Sections avancées : construction animée, chemin d'un dossier, contre-propositions
et compte de résultat de la décision."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import boosting_maison as BM
import modele as M
import style as S



# ---------------------------------------------------------------------------
# Le modèle se construit
# ---------------------------------------------------------------------------

ETAPES_ANIM = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 35, 45, 60, 80, 100, 130, 160]


@st.cache_data(show_spinner="Construction des 160 arbres…")
def construction(X_app, y_app, taux, profondeur):
    cols = ["taux_endettement", "anciennete_banque_ans"]
    x = X_app[cols].to_numpy()
    mod = BM.Boosting(BM.PerteLogistique(), n_arbres=max(ETAPES_ANIM), taux=taux,
                      profondeur=profondeur, min_feuille=20).fit(x, y_app)
    gx = np.linspace(0.02, 1.0, 90)
    gy = np.linspace(0, 35, 80)
    XX, YY = np.meshgrid(gx, gy)
    grille = np.column_stack([XX.ravel(), YY.ravel()])
    cartes = {m: BM.sigmoide(mod.score(grille, m)).reshape(YY.shape) for m in ETAPES_ANIM}
    return gx, gy, cartes, np.array(mod.historique)


def section_construction(df, R):
    S.bandeau("Comprendre le boosting", "Le modèle se construit sous vos yeux",
              "Deux variables, une carte du risque, et chaque arbre qui vient corriger la précédente.")

    st.markdown(
        "Pour pouvoir **voir** le modèle, on le limite ici à deux variables : le taux d'endettement "
        "et l'ancienneté à la banque. Chaque point de la carte reçoit une probabilité de défaut. "
        "Au départ (0 arbre), la carte est uniforme : c'est F₀, le taux moyen de 14,5 %. "
        "Appuyez sur **Lecture** et regardez les arbres découper l'espace, d'abord grossièrement, "
        "puis de plus en plus finement."
    )
    g, d = st.columns([1, 3.2])
    with g:
        taux = st.select_slider("Taux d'apprentissage ν", [0.05, 0.1, 0.3, 0.6], value=0.1)
        prof = st.radio("Profondeur des arbres", [1, 2, 3], index=1, horizontal=True)
        montrer = st.checkbox("Afficher les clients défaillants", value=True)

    gx, gy, cartes, hist = construction(R["X_app"], R["y_app"], taux, prof)
    X_app, y_app = R["X_app"], R["y_app"].to_numpy()

    def carte(m):
        return go.Heatmap(x=gx, y=gy, z=cartes[m], zmin=0, zmax=0.6, colorscale=S.RISQUE,
                          colorbar=dict(title="risque", tickformat=".0%", thickness=12, len=0.8),
                          hovertemplate="endettement %{x:.0%}<br>ancienneté %{y:.1f} ans"
                                        "<br>risque %{z:.1%}<extra></extra>")

    traces = [carte(0)]
    if montrer:
        dd = X_app[y_app == 1]
        traces.append(go.Scatter(x=dd["taux_endettement"], y=dd["anciennete_banque_ans"], mode="markers",
                                 marker=dict(size=5, color=S.MARINE, opacity=0.6, line=dict(width=0.5, color="white")), name="défaillants",
                                 hoverinfo="skip"))
    titre = lambda m: f"{m} arbre{'s' if m > 1 else ''} · log-loss d'apprentissage {S.nombre(hist[m], 3)}"
    frames = [go.Frame(data=[carte(m)], traces=[0], name=str(m),
                       layout=go.Layout(title_text=titre(m))) for m in ETAPES_ANIM]
    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        height=560, title=dict(text=titre(0), x=0, font=dict(size=15)),
        xaxis=dict(title="taux d'endettement", tickformat=".0%", range=[0.02, 1.0]),
        yaxis=dict(title="ancienneté à la banque (années)", range=[0, 35]),
        showlegend=False, margin=dict(t=70, b=120),
        updatemenus=[dict(
            type="buttons", direction="left", x=1, y=1.1, xanchor="right", yanchor="bottom",
            pad=dict(r=10, t=0), showactive=False, bgcolor=S.PAPIER, bordercolor=S.ENCRE,
            buttons=[
                dict(label="▶ Lecture", method="animate",
                     args=[None, dict(frame=dict(duration=650, redraw=True), transition=dict(duration=0),
                                      fromcurrent=True, mode="immediate")]),
                dict(label="❚❚ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
            ])],
        sliders=[dict(
            x=0, y=-0.13, len=1, xanchor="left", yanchor="top", pad=dict(t=0),
            currentvalue=dict(visible=False), bordercolor=S.FILET,
            steps=[dict(label=str(m), method="animate",
                        args=[[str(m)], dict(frame=dict(duration=0, redraw=True), mode="immediate")])
                   for m in ETAPES_ANIM])],
    )
    with d:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with g:
        S.chiffres([(S.nombre(hist[0], 3), "log-loss avant tout arbre"),
                    (S.nombre(hist[-1], 3), f"log-loss après {max(ETAPES_ANIM)} arbres")])
    S.marge("le premier arbre coupe presque toujours sur l'endettement, vers 40 % : c'est la question "
            "qui sépare le mieux les erreurs de F₀. L'ancienneté n'intervient qu'ensuite, pour "
            "nuancer le risque des clients endettés. Avec ν = 0,6 et des arbres de profondeur 3, la "
            "carte se couvre vite de petites taches : le modèle commence à apprendre le bruit.",
            "Ce qu'on voit")


# ---------------------------------------------------------------------------
# Le chemin d'un dossier dans les arbres
# ---------------------------------------------------------------------------

def _parties(R):
    pipe = R["modeles"]["Gradient boosting"]
    return pipe[0], pipe[-1]


def contributions(R, X):
    imp, gb = _parties(R)
    xi = imp.transform(X)
    contrib = np.array([gb.learning_rate * est[0].predict(xi)[0] for est in gb.estimators_])
    f0 = float(gb.decision_function(xi)[0] - contrib.sum())
    return xi, f0, contrib


def _format_seuil(var, seuil):
    if var == "taux_endettement":
        return f"{seuil:.0%}".replace(".", ",")
    if var.startswith("statut_") or var in ("garantie", "mobile_banking"):
        return None
    return f"{seuil:,.1f}".replace(",", " ").replace(".", ",").replace(",0", "")


def dessin_arbre(arbre, xi, noms, taux):
    t = arbre.tree_
    chemin = set(arbre.decision_path(xi).indices)
    pos, aretes = {}, []

    def placer(n, x, y, l):
        pos[n] = (x, y)
        if t.children_left[n] >= 0:
            for enfant, dx in ((t.children_left[n], -l), (t.children_right[n], l)):
                aretes.append((n, enfant))
                placer(enfant, x + dx, y - 1, l / 2)

    placer(0, 0, 0, 1.0)
    fig = go.Figure()
    for a, b in aretes:
        sur = a in chemin and b in chemin
        fig.add_trace(go.Scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                                 line=dict(color=S.BRIQUE if sur else S.FILET, width=3 if sur else 1.2),
                                 hoverinfo="skip"))
        gauche = b == t.children_left[a]
        fig.add_annotation(x=(pos[a][0] + pos[b][0]) / 2, y=(pos[a][1] + pos[b][1]) / 2,
                           text="oui" if gauche else "non", showarrow=False,
                           font=dict(size=11, color=S.GRIS), xshift=-14 if gauche else 14)
    for n, (x, y) in pos.items():
        feuille = t.children_left[n] < 0
        if feuille:
            v = taux * t.value[n][0][0]
            texte = f"{'+' if v >= 0 else '−'}{abs(v):.3f}".replace(".", ",")
        else:
            var = noms[t.feature[n]]
            s = _format_seuil(var, t.threshold[n])
            lib = M.LIBELLES.get(var, var)
            texte = f"{lib} = non ?" if s is None else f"{lib} ≤ {s} ?"
        actif = n in chemin
        fig.add_annotation(x=x, y=y, text=texte, showarrow=False, font=dict(size=12, color=S.ENCRE),
                           bgcolor="#fde8d7" if actif and feuille else ("#ffffff" if actif else S.PAPIER),
                           bordercolor=S.BRIQUE if actif else S.FILET, borderwidth=1.5 if actif else 1,
                           borderpad=6)
    fig.update_layout(height=300, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False, range=[-1.9, 1.9]),
                      yaxis=dict(visible=False, range=[-2.4, 0.4]))
    return fig


def section_chemin(df, R):
    S.bandeau("Comprendre le boosting", "Le chemin d'un dossier dans les arbres",
              "Un score de gradient boosting n'est qu'une somme : on peut la décomposer arbre par arbre.")

    test = df.loc[R["X_test"].index]
    p = R["p_test"]["Gradient boosting"]
    seuil = R["tab"].loc["Gradient boosting", "seuil"]
    libelles = {
        i: f"{df.loc[i, 'id_client']} · {S.pct(p[k], 0)} de risque · "
           f"{'a fait défaut' if df.loc[i, 'defaut'] == 1 else 'a remboursé'}"
        for k, i in enumerate(test.index)
    }
    ordre = list(test.index[np.argsort(-p)])
    proba_de = dict(zip(test.index, p))
    candidats = [i for i in ordre if df.loc[i, "defaut"] == 1 and seuil < proba_de[i] < 0.5]
    defaut_ex = candidats[0] if candidats else ordre[0]

    g, d = st.columns([1, 2.2])
    with g:
        choix = st.selectbox("Dossier du jeu de test (classés du plus risqué au moins risqué)", ordre,
                             index=ordre.index(defaut_ex), format_func=libelles.get)
    ligne = df.loc[[choix]]
    X = M.coder(ligne)
    xi, f0, contrib = contributions(R, X)
    imp, gb = _parties(R)
    n = len(contrib)
    cumul = f0 + np.cumsum(contrib)
    proba = 1 / (1 + np.exp(-np.concatenate([[f0], cumul])))

    with g:
        S.chiffres([(S.pct(proba[0]), "point de départ F₀"), (S.pct(proba[-1]), f"après {n} arbres")])
        r = ligne.iloc[0]
        st.markdown(
            f"<div style='font-size:.93rem;line-height:1.55'>{r['age']} ans, {r['statut_pro'].lower()}, "
            f"endettement {S.pct(r['taux_endettement'], 0)}, {r['incidents_paiement_12m']} incident(s), "
            f"{S.nombre(r['montant_credit_kfcfa'], 0)} kFCFA sur {r['duree_credit_mois']} mois, "
            f"garantie : {r['garantie'].lower()}.</div>", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(n + 1), y=proba, mode="lines", line=dict(color=S.ENCRE, width=2),
                             hovertemplate="après %{x} arbres : %{y:.1%}<extra></extra>"))
    fig.add_hline(y=seuil, line=dict(color=S.BRIQUE, width=1, dash="dot"),
                  annotation_text=f"seuil de refus ({S.pct(seuil, 0)})", annotation_position="top left")
    fig.update_layout(height=330, showlegend=False, yaxis_tickformat=".0%", xaxis_title="nombre d'arbres",
                      yaxis_title="probabilité de défaut", title=dict(text="Le risque, arbre après arbre", x=0))
    with d:
        st.plotly_chart(fig, width="stretch")

    st.markdown("## La cascade du score")
    bloc = 50
    noms_blocs = [f"arbres {k + 1}-{min(k + bloc, n)}" for k in range(0, n, bloc)]
    valeurs = [contrib[k:k + bloc].sum() for k in range(0, n, bloc)]
    fig = go.Figure(go.Waterfall(
        x=["F₀"] + noms_blocs + ["score final"], measure=["absolute"] + ["relative"] * len(valeurs) + ["total"],
        y=[f0] + valeurs + [0], connector=dict(line=dict(color=S.FILET, width=1)),
        increasing=dict(marker=dict(color=S.BRIQUE)), decreasing=dict(marker=dict(color=S.ARDOISE)),
        totals=dict(marker=dict(color=S.ENCRE)),
        text=[f"{v:+.2f}".replace(".", ",").replace("-", "−") for v in [f0] + valeurs] + [f"{cumul[-1]:+.2f}".replace(".", ",").replace("-", "−")],
        textposition="outside",
    ))
    fig.update_layout(height=380, yaxis_title="score (log-odds)", showlegend=False)
    st.plotly_chart(fig, width="stretch")
    S.marge(f"le score part de F₀ = {S.nombre(f0, 2)}, soit {S.pct(proba[0])}. Chaque groupe de 50 arbres "
            "le pousse vers le haut (orange) ou vers le bas (bleu clair). Le score final se convertit en "
            f"probabilité par la sigmoïde : avec F = {S.nombre(cumul[-1], 2).replace('-', '−')}, "
            f"p = 1 / (1 + exp(−F)) = {S.pct(proba[-1])}. "
            "Les premiers arbres font l'essentiel du travail ; les suivants affinent.", "Lecture")

    st.markdown("## À l'intérieur d'un arbre")
    g, d = st.columns([1, 2.6])
    with g:
        m = st.slider("Arbre n°", 1, n, 1)
        S.chiffres([(f"{contrib[m - 1]:+.4f}".replace(".", ","), f"apport de l'arbre {m} au score")])
        st.markdown("<div style='font-size:.92rem;color:#475569'>En orange, le chemin suivi par le dossier. "
                    "La feuille atteinte donne la correction ajoutée au score, déjà multipliée par ν.</div>",
                    unsafe_allow_html=True)
    with d:
        st.plotly_chart(dessin_arbre(gb.estimators_[m - 1][0], xi, list(X.columns), gb.learning_rate),
                        width="stretch")


# ---------------------------------------------------------------------------
# Motivation du refus et contre-propositions
# ---------------------------------------------------------------------------

FACTEURS = [
    ("taux_endettement", "Taux d'endettement"), ("incidents_paiement_12m", "Incidents de paiement"),
    ("anciennete_banque_ans", "Ancienneté à la banque"), ("statut_pro", "Statut professionnel"),
    ("garantie", "Garantie"), ("solde_moyen_kfcfa", "Solde moyen"), ("age", "Âge"),
    ("revenu_mensuel_kfcfa", "Revenu mensuel"), ("montant_credit_kfcfa", "Montant du crédit"),
    ("duree_credit_mois", "Durée du crédit"), ("nb_credits_anterieurs", "Crédits antérieurs"),
    ("mobile_banking", "Mobile banking"),
]


def references(df):
    bons = df[df["defaut"] == 0]
    ref = {}
    for col, _ in FACTEURS:
        s = bons[col]
        ref[col] = float(s.median()) if pd.api.types.is_numeric_dtype(s) else s.mode().iloc[0]
    return ref


def facteurs(modele, brut, ref):
    """Baisse du risque quand on remplace une variable par celle d'un bon payeur type."""
    p0 = modele.predict_proba(M.coder(brut))[0, 1]
    sortie = []
    for col, lib in FACTEURS:
        z = brut.copy()
        z[col] = ref[col]
        sortie.append((col, lib, p0 - modele.predict_proba(M.coder(z))[0, 1]))
    return p0, sorted(sortie, key=lambda t: -t[2])


def phrase(col, brut, ref):
    v = brut.iloc[0][col]
    r = ref[col]
    if col == "taux_endettement":
        return f"un taux d'endettement de {S.pct(v, 0)}, quand un bon payeur type se situe vers {S.pct(r, 0)}"
    if col == "incidents_paiement_12m":
        return f"{int(v)} incident{'s' if v > 1 else ''} de paiement au cours des douze derniers mois"
    if col == "anciennete_banque_ans":
        return f"une relation récente avec la banque ({S.nombre(v)} an{'s' if v >= 2 else ''}, contre {S.nombre(r)} en médiane)"
    if col == "statut_pro":
        return f"la situation professionnelle déclarée ({str(v).lower()})"
    if col == "garantie":
        return "l'absence de garantie" if v == "Non" else "les conditions de la garantie"
    if col == "solde_moyen_kfcfa":
        return f"un solde moyen de {S.nombre(v, 0)} kFCFA, inférieur à celui d'un bon payeur type ({S.nombre(r, 0)} kFCFA)"
    if col == "montant_credit_kfcfa":
        return f"le montant demandé ({S.nombre(v, 0)} kFCFA)"
    if col == "revenu_mensuel_kfcfa":
        return "un revenu non déclaré" if v != v else f"un revenu mensuel de {S.nombre(v, 0)} kFCFA"
    if col == "age":
        return f"l'âge du demandeur ({int(v)} ans)"
    return f"{dict(FACTEURS)[col].lower()} ({v})"


def contre_propositions(modele, brut, seuil):
    """Plus petits changements du montage du crédit qui font passer le risque sous le seuil."""
    r = brut.iloc[0]
    durees = [d for d in (12, 24, 36, 48, 60) if d >= r["duree_credit_mois"]]
    garanties = ["Oui"] if r["garantie"] == "Oui" else ["Non", "Oui"]
    options = []
    for g in garanties:
        for d in durees:
            for f in np.round(np.arange(1.0, 0.24, -0.05), 2):
                z = brut.copy()
                z["montant_credit_kfcfa"] = round(r["montant_credit_kfcfa"] * f / 50) * 50
                z["duree_credit_mois"] = d
                z["taux_endettement"] = r["taux_endettement"] * f * r["duree_credit_mois"] / d
                z["garantie"] = g
                p = modele.predict_proba(M.coder(z))[0, 1]
                if p < seuil:
                    effort = (1 - f) * 3 + (d - r["duree_credit_mois"]) / 48 + (0.4 if g != r["garantie"] else 0)
                    options.append(dict(montant=z["montant_credit_kfcfa"].iloc[0], duree=d, garantie=g,
                                        endettement=z["taux_endettement"].iloc[0], p=p, effort=effort))
                    break
    options.sort(key=lambda o: o["effort"])
    vus, uniques = set(), []
    for o in options:
        cle = (o["montant"], o["duree"], o["garantie"])
        if cle not in vus:
            vus.add(cle)
            uniques.append(o)
    return uniques[:3]


def bloc_decision(df, R, brut, p_gb, seuil):
    modele = R["modeles"]["Gradient boosting"]
    ref = references(df)
    p0, fac = facteurs(modele, brut, ref)
    poussent = [f for f in fac if f[2] > 0.005]

    st.markdown("## Pourquoi ce score ?")
    g, d = st.columns([1.5, 1])
    with g:
        fac_tri = sorted(fac, key=lambda t: t[2])
        fig = go.Figure(go.Bar(
            y=[f[1] for f in fac_tri], x=[100 * f[2] for f in fac_tri], orientation="h",
            marker_color=[S.BRIQUE if f[2] > 0 else S.ARDOISE for f in fac_tri],
            hovertemplate="%{y} : %{x:+.1f} points<extra></extra>"))
        fig.update_layout(height=400, xaxis_title="points de risque dus à la variable",
                          margin=dict(l=10, t=20))
        st.plotly_chart(fig, width="stretch")
    with d:
        st.markdown("<div style='font-size:.93rem;color:#475569;line-height:1.55'>Pour chaque variable, "
                    "on la remplace par la valeur d'un <i>bon payeur type</i> (médiane ou modalité la plus "
                    "fréquente chez les clients qui ont remboursé) et l'on mesure de combien le risque "
                    "baisse. En orange, ce qui aggrave le dossier ; en bleu, ce qui le protège.</div>",
                    unsafe_allow_html=True)

    refus = p_gb >= seuil
    if refus:
        motifs = "; ".join(phrase(c, brut, ref) for c, _, _ in poussent[:3]) or "l'ensemble du profil"
        st.markdown("## Motivation de la décision")
        st.markdown(
            f"<div class='verdict lettre' style='font-size:1rem;line-height:1.65'>"
            f"<div class='t'>Projet de lettre au demandeur</div>"
            f"Madame, Monsieur,<br><br>Après étude de votre demande de crédit de "
            f"{S.nombre(brut.iloc[0]['montant_credit_kfcfa'], 0)} 000 FCFA sur "
            f"{brut.iloc[0]['duree_credit_mois']} mois, nous ne sommes pas en mesure d'y donner une suite "
            f"favorable en l'état. Notre analyse estime le risque de non-remboursement à {S.pct(p_gb)}, "
            f"au-dessus du niveau de {S.pct(seuil, 0)} que la banque peut accepter. Les éléments qui ont "
            f"le plus pesé sont : {motifs}.<br><br>Nous restons à votre disposition pour étudier un "
            f"montage différent, présenté ci-dessous.</div>", unsafe_allow_html=True)

        st.markdown("## Que faudrait-il changer pour obtenir le crédit ?")
        props = contre_propositions(modele, brut, seuil)
        if not props:
            S.marge("aucun aménagement du montant, de la durée ou de la garantie ne suffit à passer sous "
                    "le seuil : le risque vient du profil du demandeur lui-même (incidents, situation "
                    "professionnelle), pas du montage du crédit.", "Aucune contre-proposition")
        else:
            cols = st.columns(len(props))
            r = brut.iloc[0]
            for c, o, k in zip(cols, props, range(1, 4)):
                changements = []
                if o["montant"] != r["montant_credit_kfcfa"]:
                    changements.append(f"montant ramené à <b>{S.nombre(o['montant'], 0)} kFCFA</b>")
                if o["duree"] != r["duree_credit_mois"]:
                    changements.append(f"durée portée à <b>{o['duree']} mois</b>")
                if o["garantie"] != r["garantie"]:
                    changements.append("<b>apport d'une garantie</b>")
                c.markdown(
                    f"<div class='verdict prop'><div class='t'>Proposition {k}</div>"
                    f"<div style='line-height:1.6'>{'<br>'.join(changements)}</div>"
                    f"<div style='margin-top:.5rem;color:#475569'>endettement {S.pct(o['endettement'], 0)} · "
                    f"risque {S.pct(o['p'])}</div></div>", unsafe_allow_html=True)
            S.marge("la mensualité est supposée proportionnelle au montant et inversement proportionnelle à "
                    "la durée ; le taux d'endettement est recalculé en conséquence. Les autres "
                    "caractéristiques du client ne changent pas.", "Hypothèse")


# ---------------------------------------------------------------------------
# Compte de résultat
# ---------------------------------------------------------------------------

def section_resultat(df, R):
    S.bandeau("Décider", "Le compte de résultat de la décision",
              "Ce que chaque règle coûte ou rapporte à la banque, ramené à son volume annuel de demandes.")

    g, d = st.columns([1, 2.4])
    with g:
        volume = st.number_input("Demandes de crédit par an", 1000, 200000, 10000, step=1000)
        c_fn = st.number_input("Perte moyenne sur un défaut (kFCFA)", 50, 3000, M.COUT_FN, step=50)
        c_fp = st.number_input("Marge perdue sur un bon client refusé (kFCFA)", 10, 1000, M.COUT_FP, step=10)

    y = R["y_test"].to_numpy()
    n = len(y)
    test = df.loc[R["X_test"].index]
    regles = {
        "Tout accorder": np.zeros(n, dtype=int),
        "Règle du comité": M.regle_comite(test).to_numpy(),
    }
    for nom in ("Gradient boosting", "Régression logistique", "Forêt aléatoire"):
        regles[nom] = (R["p_test"][nom] >= R["tab"].loc[nom, "seuil"]).astype(int)

    lignes = []
    for nom, dec in regles.items():
        m = M.matrice(y, dec)
        echelle = volume / n
        pertes = m["FN"] * c_fn * echelle / 1000
        manque = m["FP"] * c_fp * echelle / 1000
        lignes.append(dict(regle=nom, acceptation=(dec == 0).mean(), defauts=m["FN"] * echelle,
                           pertes=pertes, manque=manque, total=pertes + manque))
    t = pd.DataFrame(lignes).set_index("regle")
    ref = t.loc["Règle du comité", "total"]
    meilleur = t["total"].idxmin()

    with g:
        S.chiffres([(S.nombre(ref - t.loc["Gradient boosting", "total"], 0),
                     "millions de FCFA économisés par an avec le boosting, par rapport au comité")])

    fig = go.Figure()
    fig.add_trace(go.Bar(x=t.index, y=t["pertes"], name="pertes sur défauts accordés", marker_color=S.BRIQUE))
    fig.add_trace(go.Bar(x=t.index, y=t["manque"], name="marge perdue sur bons clients refusés",
                         marker_color=S.ARDOISE))
    fig.update_layout(barmode="stack", height=400, yaxis_title="millions de FCFA par an", bargap=0.45)
    for nom, v in t["total"].items():
        fig.add_annotation(x=nom, y=v, text=S.nombre(v, 0), showarrow=False, yshift=12,
                           font=dict(size=13, color=S.ENCRE))
    with d:
        st.plotly_chart(fig, width="stretch")

    tab = pd.DataFrame({
        "règle de décision": t.index,
        "crédits accordés": [S.pct(v, 0) for v in t["acceptation"]],
        "défauts accordés / an": [S.nombre(v, 0) for v in t["defauts"]],
        "pertes (M FCFA)": [S.nombre(v, 0) for v in t["pertes"]],
        "marge perdue (M FCFA)": [S.nombre(v, 0) for v in t["manque"]],
        "coût total (M FCFA)": [S.nombre(v, 0) for v in t["total"]],
        "écart au comité": [("" if k == "Règle du comité" else S.nombre(v - ref, 0)) for k, v in t["total"].items()],
    })
    S.tableau(tab.set_index(tab.index), numeriques=tab.columns[1:], fort=list(t.index).index(meilleur))

    st.markdown("## Accepter plus, ou perdre moins ?")
    seuils = np.round(np.arange(0.03, 0.81, 0.01), 2)
    fig = go.Figure()
    for nom, couleur, style in (("Gradient boosting", S.ENCRE, "solid"),
                                ("Régression logistique", S.BRIQUE, "dash")):
        p = R["p_test"][nom]
        acc = [(p < s).mean() for s in seuils]
        perte = [((p < s) & (y == 1)).sum() * c_fn * volume / n / 1000 for s in seuils]
        fig.add_trace(go.Scatter(x=acc, y=perte, mode="lines", name=nom, line=dict(color=couleur, width=2, dash=style),
                                 customdata=seuils, hovertemplate="seuil %{customdata:.2f}<br>acceptation "
                                 "%{x:.0%}<br>pertes %{y:,.0f} M FCFA<extra></extra>"))
    for nom, symb in (("Règle du comité", "square"), ("Tout accorder", "circle")):
        fig.add_trace(go.Scatter(x=[t.loc[nom, "acceptation"]], y=[t.loc[nom, "pertes"]], mode="markers+text",
                                 text=[nom], textposition="top center", name=nom, showlegend=False,
                                 marker=dict(symbol=symb, size=13, color=S.AMBRE)))
    fig.update_layout(height=430, xaxis_tickformat=".0%", xaxis_title="part des demandes acceptées",
                      yaxis_title="pertes sur défauts (M FCFA par an)")
    st.plotly_chart(fig, width="stretch")
    S.marge("chaque point d'une courbe est un seuil possible. Tout ce qui est sous la règle du comité "
            "fait mieux qu'elle sur les deux plans à la fois : la banque peut accepter autant de "
            "demandes en perdant moins, ou en accepter davantage pour les mêmes pertes.", "Lecture")
    st.caption("Taux d'erreur mesurés sur les 400 dossiers du jeu de test, puis rapportés au volume annuel ; "
               "seuils choisis par validation croisée sur l'apprentissage.")
