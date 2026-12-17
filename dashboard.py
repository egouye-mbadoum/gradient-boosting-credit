"""
Tableau de bord — Risque de défaut de crédit (Gradient Boosting)
=================================================================
Présentation des résultats du TD n°1 (parties 0 à 2).

Le seuil de décision est choisi sur l'apprentissage (validation croisée), en minimisant
le coût 500 × FN + 100 × FP fixé par le TD : le jeu de test ne sert qu'à l'évaluation finale.

Lancement :  streamlit run dashboard.py   (depuis le dossier qui contient ce fichier)
Prérequis :  credit_clients_1.csv, static/fonts/ et .streamlit/config.toml dans le même dossier,
             et les bibliothèques streamlit, plotly, pandas, scikit-learn.
L'application fonctionne sans internet : polices et décor animé sont locaux.
"""
import warnings
warnings.filterwarnings("ignore")

import base64
import re

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve, log_loss)

# =============================================================================
# 1. CONSTANTES ET IDENTITÉ VISUELLE
# =============================================================================
# Noms affichés dans le pied de page (liste officielle du groupe 13)
AUTEURS = ("EGOUYE Mbadoum, BANHORO Bayo Donald, LIMA Christin Dieu Donné, "
           "NKOUA ABAYELE Dosnet Duvacel, ANDRIAMALALA Mendrika Miranto")

FICHIER = "credit_clients_1.csv"
CIBLE, ID, SEED = "defaut", "id_client", 42
# Hyperparamètres retenus par la validation croisée (cf. notebook, étape 3)
PARAMS_GB = dict(n_estimators=500, learning_rate=0.01, max_depth=2, min_samples_leaf=20,
                 subsample=0.7, random_state=SEED)
# Régression logistique de référence : C choisi par validation croisée (TD, Q4.4)
C_LOGIT = 0.0316
# Coûts des erreurs fixés par la direction des risques (TD, Q4.11), en kFCFA
COUT_FN, COUT_FP = 500, 100   # crédit accordé à un futur défaillant / bon client refusé
VAR_NUM = ["age", "revenu_mensuel_kfcfa", "anciennete_banque_ans", "solde_moyen_kfcfa",
           "nb_credits_anterieurs", "incidents_paiement_12m", "montant_credit_kfcfa",
           "duree_credit_mois", "taux_endettement"]

# Noms lisibles des variables, pour les tableaux et les graphiques
LIBELLES = {
    "age": "Âge (ans)", "revenu_mensuel_kfcfa": "Revenu mensuel (kFCFA)",
    "anciennete_banque_ans": "Ancienneté bancaire (ans)", "solde_moyen_kfcfa": "Solde moyen (kFCFA)",
    "nb_credits_anterieurs": "Crédits antérieurs", "incidents_paiement_12m": "Incidents (12 mois)",
    "montant_credit_kfcfa": "Montant du crédit (kFCFA)", "duree_credit_mois": "Durée du crédit (mois)",
    "taux_endettement": "Taux d'endettement", "garantie": "Garantie", "mobile_banking": "Mobile banking",
    "defaut": "Défaut (0 ou 1)", "statut_Indépendant": "Statut : indépendant",
    "statut_Retraité": "Statut : retraité", "statut_Salarié": "Statut : salarié",
    "statut_Sans emploi": "Statut : sans emploi",
}

# Palette limitée : bleu nuit (structure), sarcelle (positif), corail (risque), gris doux (contexte)
NAVY, TEAL, CORAL, GREY = "#14213D", "#0E8074", "#E4572E", "#64748B"
GREY_CLAIR, LIGHT = "#C5CFDD", "#F4F7FB"
ORANGE = "#F2A541"   # réservé au niveau « Risque modéré » du simulateur
POLICE_TEXTE = "Inter, Arial, sans-serif"
POLICE_TITRE = "Space Grotesk, Arial, sans-serif"

# Icône de l'onglet du navigateur : un hexagone dessiné ici (aucun appel externe)
ICONE = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
         '<polygon points="32,3 58,18 58,46 32,61 6,46 6,18" fill="#14213D"/>'
         '<polyline points="19,42 29,30 36,36 46,22" fill="none" stroke="#5FE0CF" stroke-width="5"/></svg>')

st.set_page_config(page_title="Risque de crédit · Gradient Boosting",
                   page_icon=ICONE, layout="wide", initial_sidebar_state="expanded")

LARGEUR_MOTIF, HAUTEUR_MOTIF = 1600, 460   # dimensions du motif répété, en pixels


@st.cache_data(show_spinner=False)
def dessiner_decor():
    """Dessine le décor du bandeau : deux motifs SVG raccordables bord à bord.

    Motif 1 : réseau de neurones et pistes de circuit imprimé.
    Motif 2 : points lumineux (flux de données), qui défilent un peu plus vite.
    Tout élément proche d'un bord est dessiné aussi de l'autre côté : la boucle est sans saut.
    """
    alea = np.random.default_rng(7)   # générateur local : sans effet sur les modèles
    L, H = LARGEUR_MOTIF, HAUTEUR_MOTIF

    def raccord(dessin):
        """Répète un dessin à -L, 0 et +L pour que les bords se prolongent."""
        return "".join(f'<g transform="translate({d} 0)">{dessin}</g>' for d in (-L, 0, L))

    # --- Motif 1 : pistes de circuit (segments droits et coudes à 45°)
    pistes = ""
    for k in range(11):
        x, y = int(alea.integers(0, L)), int(25 + k * (H - 50) / 10)
        a, b, c = (int(v) for v in alea.integers(80, 240, 3))
        e = int(alea.choice([-26, 26]))
        pistes += (f'<path d="M{x} {y}h{a}l26 {e}h{b}l26 {-e}h{c}" fill="none"/>'
                   f'<circle cx="{x}" cy="{y}" r="4" fill="none"/>'
                   f'<circle cx="{x + a + b + c + 52}" cy="{y}" r="4" fill="none"/>')

    # --- Motif 1 : nœuds sur une grille irrégulière, reliés à leurs voisins
    noeuds = [((i + .5) * L / 13 + alea.uniform(-38, 38), (j + .5) * H / 4 + alea.uniform(-36, 36))
              for i in range(13) for j in range(4)]
    liens = ""
    for i, (x1, y1) in enumerate(noeuds):
        for x2, y2 in noeuds[i + 1:]:
            dx = (x2 - x1 + L / 2) % L - L / 2        # distance « en boucle »
            if np.hypot(dx, y2 - y1) < 175:
                liens += f'<path d="M{x1:.0f} {y1:.0f}L{x1 + dx:.0f} {y2:.0f}"/>'
    points = ""
    for i, (x, y) in enumerate(noeuds):
        couleur = "#FF9A7B" if i % 9 == 4 else "#5FE0CF"
        r = 3 + (i % 3) * 1.6
        points += (f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r * 3:.1f}" fill="{couleur}" opacity=".16"/>'
                   f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.1f}" fill="{couleur}"/>')
    reseau = (f'<g stroke="#3D6FA8" stroke-width="1.5" opacity=".55">{raccord(pistes)}</g>'
              f'<g stroke="#8FD8E8" stroke-width="1.1" opacity=".5">{raccord(liens)}</g>'
              f'{raccord(points)}')

    # --- Motif 2 : traînées lumineuses
    flux = ""
    for _ in range(20):
        x, y, t = alea.uniform(0, L), alea.uniform(12, H - 12), alea.uniform(40, 120)
        flux += (f'<path d="M{x:.0f} {y:.0f}h{t:.0f}" stroke="#5FE0CF" stroke-width="1.4" opacity=".35"/>'
                 f'<circle cx="{x:.0f}" cy="{y:.0f}" r="2.4" fill="#FFFFFF" opacity=".9"/>')

    def en_uri(contenu):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{L}" height="{H}" '
               f'viewBox="0 0 {L} {H}">{contenu}</svg>')
        return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()

    return en_uri(reseau), en_uri(raccord(flux))


# Style global. Les mots __ENTRE_TIRETS__ sont remplacés juste après par les valeurs Python.
STYLE = """
<style>
    /* Polices locales (dossier static/fonts) ; Arial prend le relais si un fichier manque */
    @font-face { font-family: 'Inter'; src: url('app/static/fonts/Inter.woff2') format('woff2');
                 font-weight: 100 900; font-style: normal; font-display: swap; }
    @font-face { font-family: 'Space Grotesk'; src: url('app/static/fonts/SpaceGrotesk.woff2') format('woff2');
                 font-weight: 300 700; font-style: normal; font-display: swap; }
    :root { --nuit: __NAVY__; --sarcelle: __TEAL__; --corail: __CORAL__; --gris: __GREY__;
            --bord: #DFE6F0; --rayon: 16px;
            --texte: 'Inter', Arial, sans-serif; --titre: 'Space Grotesk', Arial, sans-serif; }
    html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li,
    .stApp [data-baseweb="select"] { font-family: var(--texte); }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 { font-family: var(--titre); }
    .stApp { background: __LIGHT__; }
    .block-container { padding-top: 5rem; padding-bottom: 2rem; max-width: 1320px; }
    .stAppDeployButton, [data-testid="stMainMenu"], [data-testid="stHeaderActionElements"] { display: none; }

    /* ---------- Menu horizontal ---------- */
    [data-testid="stHeader"] { background: #FFFFFF; border-bottom: 1px solid var(--bord); }
    [data-testid="stTopNavLink"], [data-testid="stTopNavSection"] { border-radius: 10px; padding: 8px 18px; }
    [data-testid="stTopNavLink"] span, [data-testid="stTopNavSection"] span {
        font-family: var(--titre); font-size: 1rem; font-weight: 600; color: var(--nuit); }
    [data-testid="stToolbar"] div:has(> .rc-overflow), [data-testid="stToolbar"] .rc-overflow { flex: 1 1 auto; width: 100%; }
    [data-testid="stToolbar"] .rc-overflow ~ div { flex: 0 0 auto; width: auto; min-width: 0; }
    .rc-overflow-item:has([data-testid="stTopNavSection"]) { margin-left: auto; }
    [data-testid="stTopNavLink"][aria-current="page"] { background: var(--nuit); }
    [data-testid="stTopNavLink"][aria-current="page"] span { color: #FFFFFF; }

    /* ---------- Bandeau animé ---------- */
    .bandeau { position: relative; overflow: hidden; border-radius: 20px; margin-bottom: 18px;
               background: linear-gradient(120deg, #0B1428 0%, var(--nuit) 55%, #12324A 100%); }
    .decor { position: absolute; top: 0; bottom: 0; left: 0; width: calc(100% + __L__px);
             background-repeat: repeat-x; background-position: 0 50%; background-size: __L__px __H__px; }
    .decor.reseau { background-image: url('__RESEAU__'); animation: defile 40s linear infinite; }
    .decor.flux   { background-image: url('__FLUX__');   animation: defile 26s linear infinite; }
    @keyframes defile { from { transform: translate3d(0,0,0); } to { transform: translate3d(-__L__px,0,0); } }
    .bandeau.fixe .decor { animation: none; }
    .voile { position: absolute; inset: 0;
             background: linear-gradient(90deg, rgba(9,16,33,.86) 0%, rgba(9,16,33,.72) 45%, rgba(9,16,33,.22) 100%); }
    .bandeau .contenu { position: relative; display: flex; align-items: center; justify-content: space-between;
                        gap: 32px; padding: 34px 40px; }
    .bandeau .propos { flex: 1 1 320px; max-width: 660px; }
    .stApp .bandeau h1 { color: #FFFFFF; font-size: 2.35rem; font-weight: 700; line-height: 1.12;
                         letter-spacing: -.6px; margin: 0 0 12px 0; padding: 0; }
    .stApp .bandeau .propos p { color: #E3EAF5; margin: 0; font-size: 1.04rem; line-height: 1.55; }

    /* ---------- Hexagones de verre ----------
       L'ombre et le contour sont des calques séparés : clip-path couperait box-shadow et border,
       et un filter posé sur le parent empêcherait backdrop-filter de voir le bandeau.
       Le verre est découpé par un masque, car clip-path laisse déborder le flou d'arrière-plan. */
    .ruche { flex: 0 0 auto; display: flex; flex-direction: column; align-items: center; }
    .rangee { display: flex; gap: 10px; }
    .rangee + .rangee { margin-top: -37px; }
    .hex { position: relative; width: 164px; height: 189px; transition: transform .2s ease;
           --teinte: rgba(255,255,255,.13); --trait: rgba(255,255,255,.55); }
    .hex.corail { --teinte: rgba(228,87,46,.46); --trait: rgba(255,190,168,.95); }
    .hex.vert   { --teinte: rgba(22,163,120,.42); --trait: rgba(150,240,208,.95); }
    .hex.orange { --teinte: rgba(217,125,20,.48); --trait: rgba(255,214,150,.95); }
    .hex.rouge  { --teinte: rgba(214,48,38,.50);  --trait: rgba(255,178,170,.95); }
    .hex .ombre, .hex .verre { position: absolute; inset: 0; }
    .hex .ombre { clip-path: polygon(50% 0, 100% 25%, 100% 75%, 50% 100%, 0 75%, 0 25%); }
    .hex .halo { position: absolute; inset: 0; transform: translateY(9px); filter: blur(11px);
                 opacity: .38; transition: opacity .2s ease, transform .2s ease; }
    .hex .ombre { background: #000814; }
    .hex .verre { background: linear-gradient(150deg, rgba(255,255,255,.18) 0%, rgba(255,255,255,0) 46%),
                              linear-gradient(var(--teinte), var(--teinte));
                  -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px);
                  -webkit-mask: url('__MASQUE__') 0 0 / 100% 100% no-repeat; mask: url('__MASQUE__') 0 0 / 100% 100% no-repeat; }
    .hex .contour { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; }
    .hex .contour polygon { fill: none; stroke: var(--trait); stroke-width: 1.2; stroke-linejoin: round; }
    .hex .inscription { position: absolute; inset: 0; display: flex; flex-direction: column;
                        align-items: center; justify-content: center; text-align: center; padding: 0 12px;
                        color: #FFFFFF; text-shadow: 0 1px 6px rgba(4,10,24,.55); }
    .hex .chiffre { font-family: var(--titre); font-size: 2.1rem; font-weight: 700; line-height: 1; white-space: nowrap; }
    .hex .chiffre small { font-size: .82rem; font-weight: 600; margin-left: 3px; }
    .hex .etiquette { font-size: .84rem; font-weight: 600; line-height: 1.25; margin-top: 8px; }
    .hex .mention { font-size: .78rem; font-weight: 700; margin-top: 6px; white-space: nowrap; }
    .hex:hover { transform: translateY(-6px); z-index: 2; }
    .hex:hover .halo { opacity: .75; transform: translateY(16px); }
    .hex.grand { width: 236px; height: 272px; }
    .hex.grand .chiffre { font-size: 2.9rem; }
    .hex.grand .etiquette { font-size: 1.15rem; font-weight: 700; }

    /* ---------- Cartes et titres ---------- */
    .section { font-family: var(--titre); font-size: 1.3rem; font-weight: 700; color: var(--nuit); margin: 22px 0 4px 0; }
    .carte { padding: 18px 20px; box-sizing: border-box; min-height: 120px; margin-bottom: 16px; }
    .carte .label { color: var(--gris); font-size: .86rem; font-weight: 600; }
    .carte .valeur { font-family: var(--titre); color: var(--c, var(--nuit)); font-size: 1.85rem; font-weight: 700;
                     line-height: 1.2; margin-top: 4px; }
    .carte .sous { color: var(--gris); font-size: .85rem; margin-top: 4px; }
    .stApp .carte h4 { margin: 0 0 6px 0; padding: 0; color: var(--nuit); font-size: 1.06rem; font-weight: 700; }
    .stApp .carte p { margin: 0; color: #3B4A63; font-size: .93rem; line-height: 1.5; }
    .carte.haute { min-height: 220px; }
    .carte .type { display: inline-flex; align-items: center; gap: 7px; font-size: .84rem; font-weight: 700; color: var(--nuit); }
    .carte .type::before { content: ''; width: 11px; height: 11px; border-radius: 3px; background: var(--c); }
    .carte .detail { font-size: .86rem; color: #3B4A63; line-height: 1.6; margin-top: 4px; }

    /* ---------- Cadres en verre bombé : reflets intérieurs, ombre portée en bas à droite ---------- */
    [data-testid="stPlotlyChart"], .carte, .cadre-tableau {
        border: 1px solid #B4C7E3; border-radius: 22px;
        background: linear-gradient(180deg, #F3F8FF 0%, #FFFFFF 22%, #FFFFFF 72%, #EAF3FF 100%);
        box-shadow: inset 0 3px 7px rgba(52,98,168,.20), inset 0 -7px 12px rgba(150,196,255,.30),
                    6px 8px 16px rgba(20,33,61,.15);
        transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease, opacity .25s ease; }
    [data-testid="stPlotlyChart"] { position: relative; overflow: hidden; }
    /* Au survol : le cadre se soulève, son bord s'éclaire et l'ombre s'allonge */
    [data-testid="stPlotlyChart"]:hover, .carte:hover {
        transform: translate(-2px, -4px); border-color: var(--sarcelle);
        box-shadow: inset 0 3px 7px rgba(52,98,168,.16), inset 0 -7px 12px rgba(120,214,202,.34),
                    12px 16px 28px rgba(20,33,61,.22); }
    /* Un reflet traverse le cadre une fois */
    [data-testid="stPlotlyChart"]::after { content: ''; position: absolute; top: 0; bottom: 0; left: 0; width: 45%;
        background: linear-gradient(100deg, rgba(255,255,255,0), rgba(190,220,255,.42), rgba(255,255,255,0));
        transform: translateX(-120%); pointer-events: none; }
    [data-testid="stPlotlyChart"]:hover::after { transform: translateX(340%); transition: transform .9s ease; }
    /* Le graphique voisin s'efface un peu pour concentrer le regard */
    [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]:hover) [data-testid="stPlotlyChart"]:not(:hover) { opacity: .62; }
    /* Les parts de l'anneau réagissent une à une */
    .pielayer .slice path.surface { transition: opacity .2s ease; }
    .pielayer:has(.slice:hover) .slice:not(:hover) path.surface { opacity: .45; }
    [data-testid="stForm"] { background: #FFFFFF; border: 1px solid var(--bord); border-radius: var(--rayon); padding: 22px 24px; }
    .stApp [data-baseweb="select"] > div { background: #FFFFFF; border: 1px solid #C9D4E3; }
    .stApp [data-testid="stCaptionContainer"] { opacity: 1; color: var(--gris); }
    .stApp [data-testid="stCaptionContainer"] p { color: var(--gris); }
    .stApp [data-testid="stNumberInputContainer"] { background: #FFFFFF; border: 1px solid #C9D4E3; }
    .stApp [data-testid="stNumberInputContainer"] * { background-color: transparent; }
    .stApp .source { color: var(--gris); font-size: .8rem; margin: 6px 0 6px 6px; }

    /* ---------- Tableaux ---------- */
    .cadre-tableau { overflow-x: auto; margin-bottom: 14px; }
    .stApp .tableau { width: 100%; border-collapse: collapse; margin: 0; font-family: var(--texte); font-size: .92rem;
                      color: var(--nuit); font-variant-numeric: tabular-nums; }
    .stApp .tableau th { font-weight: 600; color: var(--gris); font-size: .84rem; background: transparent; }
    .stApp .tableau th, .stApp .tableau td { padding: 10px 16px; text-align: right; border: 0;
                                             border-bottom: 1px solid #EBF0F7; white-space: nowrap; }
    .stApp .tableau th:first-child, .stApp .tableau td:first-child { text-align: left; }
    .stApp .tableau tr:last-child td { border-bottom: 0; }
    .stApp .tableau tr.fort td { font-weight: 700; background: rgba(228,87,46,.09); }
    .stApp .texte .tableau th, .stApp .texte .tableau td { text-align: left; }
    .jauge { display: inline-block; vertical-align: middle; width: 76px; height: 7px; border-radius: 4px;
             background: #E6ECF4; margin-right: 10px; overflow: hidden; }
    .jauge i { display: block; height: 100%; border-radius: 4px; background: var(--sarcelle); }

    /* ---------- Sous-onglets, barre latérale, pied de page ---------- */
    .stTabs [data-baseweb="tab"] p { font-family: var(--titre); font-size: 1.02rem; font-weight: 600; }
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--bord); }
    .pied { margin-top: 36px; padding-top: 16px; border-top: 1px solid var(--bord); text-align: center;
            color: var(--gris); font-size: .85rem; }

    /* ---------- Écrans étroits : les hexagones passent sous le titre ---------- */
    @media (max-width: 1500px) { .block-container { padding-left: 2.2rem; padding-right: 2.2rem; } }
    @media (max-width: 1080px) {
        .bandeau .contenu { flex-direction: column; align-items: flex-start; padding: 26px 22px; }
        .bandeau .propos { flex: none; }
        .ruche { align-self: center; }
        .voile { background: rgba(9,16,33,.66); }
    }
    @media (max-width: 620px) {
        .stApp .bandeau h1 { font-size: 1.7rem; }
        .rangee { gap: 5px; }
        .rangee + .rangee { margin-top: -22px; }
        .hex { width: 100px; height: 115px; }
        .hex .inscription { padding: 0 5px; }
        .hex .chiffre { font-size: 1.2rem; }
        .hex .chiffre small { display: block; font-size: .62rem; margin: 0; }
        .hex .etiquette { font-size: .66rem; margin-top: 3px; }
        .hex .mention { font-size: .58rem; margin-top: 2px; }
    }

    /* ---------- Animation coupée si l'utilisateur l'a demandé dans son système ---------- */
    @media (prefers-reduced-motion: reduce) {
        .decor.reseau, .decor.flux { animation: none; }
        .hex, .hex .halo, .carte, [data-testid="stPlotlyChart"] { transition: none; }
        [data-testid="stPlotlyChart"]::after { display: none; }
    }
</style>
"""
_reseau, _flux = dessiner_decor()
# Masque hexagonal qui découpe le verre et son flou
_masque = "data:image/svg+xml;base64," + base64.b64encode(
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 115.2" preserveAspectRatio="none">'
    b'<polygon points="50,0 100,28.8 100,86.4 50,115.2 0,86.4 0,28.8"/></svg>').decode()
for _mot, _valeur in {"__NAVY__": NAVY, "__TEAL__": TEAL, "__CORAL__": CORAL, "__GREY__": GREY, "__LIGHT__": LIGHT,
                      "__L__": str(LARGEUR_MOTIF), "__H__": str(HAUTEUR_MOTIF),
                      "__RESEAU__": _reseau, "__FLUX__": _flux, "__MASQUE__": _masque}.items():
    STYLE = STYLE.replace(_mot, _valeur)
st.html(STYLE)


# =============================================================================
# 2. OUTILS D'AFFICHAGE
# =============================================================================
def pct(x, decimales=1):
    """Pourcentage à la française, arrondi « classique » (14,55 -> 14,6 %)."""
    return f"{round(x * 100 + 1e-9, decimales):.{decimales}f}".replace(".", ",") + "\u00a0%"


def pct0(x, signe=False):
    """Pourcentage entier à la française (64 %), avec signe si demandé (−23 %)."""
    return (f"{x:+.0%}" if signe else f"{x:.0%}").replace("%", "\u00a0%").replace("-", "−")


def dec(x, decimales=2):
    """Décimal à la française (0,19)."""
    return f"{x:.{decimales}f}".replace(".", ",")


def milliers(x, decimales=0):
    """Nombre avec espace pour les milliers et virgule décimale (2 000 ; 1 750,50)."""
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",")


def html(code):
    """Affiche du HTML (retours à la ligne retirés pour que Markdown ne l'interprète pas)."""
    st.markdown(re.sub(r"\s*\n\s*", " ", code.strip()), unsafe_allow_html=True)


def hexagone(chiffre, etiquette, mention="", teinte="", unite=""):
    """Hexagone de verre : ombre, verre flouté, contour SVG, puis texte."""
    return f"""<div class="hex {teinte}">
        <div class="halo"><div class="ombre"></div></div>
        <div class="verre"></div>
        <svg class="contour" viewBox="0 0 100 115.2" preserveAspectRatio="none">
            <polygon points="50,0.6 99.4,29 99.4,86.2 50,114.6 0.6,86.2 0.6,29"></polygon></svg>
        <div class="inscription">
            <div class="chiffre">{chiffre}{f'<small>{unite}</small>' if unite else ''}</div>
            <div class="etiquette">{etiquette}</div>
            {f'<div class="mention">{mention}</div>' if mention else ''}
        </div></div>"""


def bandeau(titre, texte, rangees=(), fixe=False):
    """Bandeau sombre au décor animé ; `rangees` = lignes d'hexagones en nid d'abeille."""
    ruche = "".join(f'<div class="rangee">{"".join(r)}</div>' for r in rangees)
    html(f"""<div class="bandeau {'fixe' if fixe else ''}">
        <div class="decor reseau"></div><div class="decor flux"></div><div class="voile"></div>
        <div class="contenu">
            <div class="propos"><h1>{titre}</h1><p>{texte}</p></div>
            {f'<div class="ruche">{ruche}</div>' if ruche else ''}
        </div></div>""")


def carte(label, valeur, sous="", couleur=NAVY):
    """Carte d'indicateur (libellé, valeur, précision)."""
    html(f"""<div class="carte" style="--c:{couleur}"><div class="label">{label}</div>
        <div class="valeur">{valeur}</div><div class="sous">{sous}</div></div>""")


def message(titre, texte, classe="haute"):
    """Carte de texte."""
    html(f'<div class="carte {classe}"><h4>{titre}</h4><p>{texte}</p></div>')


def titre_section(texte):
    html(f'<div class="section">{texte}</div>')


def source(texte):
    """Ligne de source discrète, sous un graphique ou un tableau."""
    html(f'<p class="source">Source : {texte}</p>')


SOURCE_BASE = "TD1, base complète (2 000 crédits)"
SOURCE_TEST = "TD1, jeu de test (400 dossiers)"
SOURCE_APP = "TD1, jeu d'apprentissage (1 600 dossiers), validation croisée à 5 plis"


def tableau(donnees, forte=None, classe=""):
    """Tableau HTML aux polices et au format français ; `forte` = numéro de la ligne mise en avant."""
    tete = "".join(f"<th>{c}</th>" for c in donnees.columns)
    corps = ""
    for i, ligne in enumerate(donnees.itertuples(index=False)):
        cellules = "".join(f"<td>{v}</td>" for v in ligne)
        corps += f'<tr class="{"fort" if i == forte else ""}">{cellules}</tr>'
    html(f'<div class="cadre-tableau {classe}"><table class="tableau"><thead><tr>{tete}</tr></thead>'
         f'<tbody>{corps}</tbody></table></div>')


def barre(x):
    """Petite jauge horizontale suivie de la valeur (entre 0 et 1)."""
    return f'<span class="jauge"><i style="width:{x * 100:.0f}%"></i></span>{dec(x)}'


def habillage(fig, hauteur=380, bas=20):
    """Applique le style commun à tous les graphiques Plotly."""
    fig.update_layout(
        template="plotly_white", height=hauteur,
        margin=dict(l=20, r=24, t=60, b=bas),
        font=dict(family=POLICE_TEXTE, color=NAVY, size=13),
        title_font=dict(family=POLICE_TITRE, size=16, color=NAVY, weight=600),
        title_x=0, title_xref="container", title_pad=dict(l=20),
        hoverlabel=dict(bgcolor=NAVY, bordercolor=NAVY, font=dict(family=POLICE_TEXTE, size=13, color="white")),
        legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center", font=dict(size=12.5)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",   # laisse voir le cadre
        barcornerradius=6,
        separators=", ",   # virgule décimale, espace pour les milliers
    )
    axes = dict(automargin=True, tickfont=dict(size=12, color=GREY), title_font=dict(size=12.5, color=GREY),
                ticklabelstandoff=6, zeroline=False)
    fig.update_xaxes(showgrid=False, linecolor="#C9D5E5", **axes)
    fig.update_yaxes(gridcolor="#DCE5F1", griddash="dot", **axes)
    return fig


def graphique(fig, texte_source, hauteur=380, bas=20):
    """Affiche un graphique habillé, puis sa source."""
    st.plotly_chart(habillage(fig, hauteur, bas), width="stretch", theme=None, config={"displayModeBar": False})
    source(texte_source)


# Message d'attente pendant le premier entraînement (quelques secondes), effacé ensuite
_attente = st.empty()
_attente.info("Préparation des modèles, quelques secondes…")


def metriques(y_vrai, y_pred, y_proba=None):
    """Indicateurs d'évaluation d'un classifieur (définitions du rapport théorique)."""
    tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
    res = {"Exactitude": accuracy_score(y_vrai, y_pred),
           "Précision": precision_score(y_vrai, y_pred, zero_division=0),
           "Rappel": recall_score(y_vrai, y_pred, zero_division=0),
           "Spécificité": tn / (tn + fp) if (tn + fp) else 0.0,
           "F1": f1_score(y_vrai, y_pred, zero_division=0),
           "VP": int(tp), "VN": int(tn), "FP": int(fp), "FN": int(fn),
           "Coût moyen": (COUT_FN * fn + COUT_FP * fp) / len(y_vrai),
           "Part de refus": (tp + fp) / len(y_vrai)}
    if y_proba is not None:
        res["AUC-ROC"] = roc_auc_score(y_vrai, y_proba)
        res["AUC-PR"] = average_precision_score(y_vrai, y_proba)
    return res


# =============================================================================
# 3. TRAITEMENT DES DONNÉES ET MODÈLES
# =============================================================================
def preparer(data):
    """Oui/Non -> 1/0 ; statut_pro -> indicatrices (one-hot). Renvoie (X, y)."""
    X = data.drop(columns=[ID, CIBLE]).copy()
    for col in ["garantie", "mobile_banking"]:
        X[col] = (X[col] == "Oui").astype(int)
    X = pd.get_dummies(X, columns=["statut_pro"], prefix="statut", dtype=int)
    return X, data[CIBLE].values


def cout_moyen(y_vrai, y_pred):
    """Coût moyen par demandeur (kFCFA) : 500 × FN + 100 × FP, divisé par le nombre de dossiers."""
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    fn = ((y_pred == 0) & (y_vrai == 1)).sum()
    fp = ((y_pred == 1) & (y_vrai == 0)).sum()
    return (COUT_FN * fn + COUT_FP * fp) / len(y_vrai)


GRILLE_SEUILS = np.round(np.arange(0.01, 1.00, 0.01), 2)


def seuil_par_cout(y_vrai, proba):
    """Seuil qui minimise le coût moyen, cherché sur des scores hors-échantillon."""
    couts = [cout_moyen(y_vrai, (proba >= s).astype(int)) for s in GRILLE_SEUILS]
    return float(GRILLE_SEUILS[int(np.argmin(couts))]), np.array(couts)


def regle_comite(data):
    """Règle écrite du comité : défaut si endettement > 40 % ou au moins 2 incidents."""
    return ((data["taux_endettement"] > 0.40) | (data["incidents_paiement_12m"] >= 2)).astype(int).values


def type_probleme(y):
    """Type de problème supervisé selon la règle du TD."""
    y = pd.Series(y)
    n = y.nunique()
    if (not pd.api.types.is_numeric_dtype(y)) or n <= 10:
        return "Classification binaire" if n == 2 else "Classification multi-classe"
    return "Régression"


@st.cache_data(show_spinner=False)
def charger_donnees():
    """Lecture du CSV et découpage apprentissage / test (identique au notebook)."""
    df = pd.read_csv(FICHIER)
    df_tr, df_te = train_test_split(df, test_size=0.2, stratify=df[CIBLE], random_state=SEED)
    return df, df_tr, df_te


def construire_modeles():
    """Pipelines non entraînés : Gradient Boosting et régression logistique de référence."""
    gb = Pipeline([("imputation", SimpleImputer(strategy="median")),
                   ("gb", GradientBoostingClassifier(**PARAMS_GB))])
    # La régression logistique standardise les seules variables quantitatives
    echelle = ColumnTransformer([("num", StandardScaler(), VAR_NUM)], remainder="passthrough")
    logi = Pipeline([("imputation", SimpleImputer(strategy="median").set_output(transform="pandas")),
                     ("echelle", echelle),
                     ("logit", LogisticRegression(C=C_LOGIT, max_iter=5000))])
    return gb, logi


@st.cache_resource(show_spinner=False)
def entrainer():
    """Entraîne le Gradient Boosting et la régression logistique sur l'apprentissage."""
    _, df_tr, _ = charger_donnees()
    X_tr, y_tr = preparer(df_tr)
    gb, logi = construire_modeles()
    return gb.fit(X_tr, y_tr), logi.fit(X_tr, y_tr)


@st.cache_data(show_spinner=False)
def seuils_honnetes():
    """Seuils de décision choisis SANS toucher au jeu de test (TD, Q4.11) :
    scores hors-échantillon par validation croisée à 5 plis sur l'apprentissage,
    puis seuil qui minimise le coût 500 × FN + 100 × FP."""
    _, df_tr, _ = charger_donnees()
    X_tr, y_tr = preparer(df_tr)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    res = {}
    for nom, modele in zip(["gb", "logi"], construire_modeles()):
        oof = cross_val_predict(modele, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        res[nom] = seuil_par_cout(y_tr, oof)
    return res


@st.cache_data(show_spinner=False)
def importance_variables():
    """Importance par permutation sur le jeu de test (baisse d'AUC)."""
    _, _, df_te = charger_donnees()
    X_te, y_te = preparer(df_te)
    gb, _ = entrainer()
    imp = permutation_importance(gb, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                 random_state=SEED, n_jobs=1)
    return pd.DataFrame({"variable": X_te.columns, "baisse": imp.importances_mean,
                         "ecart": imp.importances_std}).sort_values("baisse")


# Chargement global (mis en cache)
df, df_tr, df_te = charger_donnees()
gb, logi = entrainer()
X_te, y_te = preparer(df_te)
proba_gb = gb.predict_proba(X_te)[:, 1]
proba_logi = logi.predict_proba(X_te)[:, 1]
taux_global = df[CIBLE].mean()

# Seuils de décision choisis sur l'apprentissage, par le coût (jamais sur le test)
_seuils = seuils_honnetes()
SEUIL, COUTS_SEUILS = _seuils["gb"]
SEUIL_LOGI = _seuils["logi"][0]
SEUIL_THEORIQUE = COUT_FP / (COUT_FP + COUT_FN)   # 1/6 si les probabilités sont bien calibrées
# Références sur le jeu de test
M_REGLE = metriques(y_te, regle_comite(df_te))
COUT_TOUT_ACCORDER = cout_moyen(y_te, np.zeros(len(y_te), dtype=int))


_attente.empty()


# =============================================================================
# 4. SEUIL DE DÉCISION (barre latérale, commun à tous les onglets)
# =============================================================================
seuil = st.sidebar.select_slider(
    "Seuil de décision", options=[float(s) for s in GRILLE_SEUILS if 0.05 <= s <= 0.90], value=SEUIL,
    format_func=dec, key="seuil",
    help=f"Un dossier est refusé si sa probabilité de défaut atteint ce seuil. Valeur retenue : {dec(SEUIL)}.")

# Indicateurs du Gradient Boosting au seuil choisi, et écart de coût avec la règle du comité
m = metriques(y_te, (proba_gb >= seuil).astype(int), proba_gb)
gain = m["Coût moyen"] / M_REGLE["Coût moyen"] - 1


# =============================================================================
# 5. ANALYSES COMPLÉMENTAIRES (construction, chemin d'un dossier, explication, coût annuel)
#    Toutes utilisent le modèle et le seuil validés ci-dessus ; le jeu de test n'y règle rien.
# =============================================================================
ETAPES_ANIM = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 35, 45, 60, 80, 100, 130, 160]


def signe(x, decimales=2):
    """Nombre signé à la française (+0,25 ; −1,77)."""
    return f"{x:+.{decimales}f}".replace(".", ",").replace("-", "−")


def coder_dossiers(brut):
    """Code un ou plusieurs dossiers bruts avec exactement les colonnes du modèle."""
    X, _ = preparer(brut.assign(**{ID: "DOSSIER", CIBLE: 0}))
    return X.reindex(columns=X_te.columns, fill_value=0)


@st.cache_data(show_spinner="Construction des arbres…")
def construction_2d(taux, profondeur):
    """Petit modèle à deux variables : carte du risque et log-loss après chaque étape."""
    cols = ["taux_endettement", "anciennete_banque_ans"]
    x, y = df_tr[cols].to_numpy(), df_tr[CIBLE].to_numpy()
    mod = GradientBoostingClassifier(n_estimators=max(ETAPES_ANIM), learning_rate=taux, max_depth=profondeur,
                                     min_samples_leaf=20, random_state=SEED).fit(x, y)
    gx, gy = np.linspace(0.02, 1.0, 64), np.linspace(0, 35, 48)
    grille = np.column_stack([v.ravel() for v in np.meshgrid(gx, gy)])
    cartes = {0: np.full((48, 64), y.mean())}
    pertes = {0: log_loss(y, np.full(len(y), y.mean()))}
    for k, (pg, pa) in enumerate(zip(mod.staged_predict_proba(grille), mod.staged_predict_proba(x)), start=1):
        if k in ETAPES_ANIM:
            cartes[k] = pg[:, 1].reshape(48, 64).round(3)
            pertes[k] = log_loss(y, pa[:, 1])
    return gx, gy, cartes, pertes


@st.cache_data(show_spinner="Calcul des courbes…")
def courbes_pertes(taux, profondeur, n_arbres=400):
    """Log-loss après chaque arbre, sur 75 % de l'apprentissage et sur les 25 % mis de côté."""
    X, y = preparer(df_tr)
    X_a, X_v, y_a, y_v = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    imp = SimpleImputer(strategy="median").fit(X_a)
    X_a, X_v = imp.transform(X_a), imp.transform(X_v)
    mod = GradientBoostingClassifier(n_estimators=n_arbres, learning_rate=taux, max_depth=profondeur,
                                     random_state=SEED).fit(X_a, y_a)
    return tuple(np.array([log_loss(yy, p[:, 1]) for p in mod.staged_predict_proba(xx)])
                 for xx, yy in ((X_a, y_a), (X_v, y_v)))


@st.cache_data(show_spinner="Calcul de l'effet de la variable…")
def dependance(variable):
    """Dépendance partielle : risque moyen quand on fixe une variable pour tous les clients."""
    X, _ = preparer(df_tr)
    if X[variable].nunique() <= 10:
        grille = np.sort(X[variable].unique()).astype(float)
    else:
        grille = np.linspace(*np.nanpercentile(X[variable], [1, 99]), 50)
    blocs = pd.concat([X.assign(**{variable: v}) for v in grille], ignore_index=True)
    return (grille,) + tuple(mod.predict_proba(blocs)[:, 1].reshape(len(grille), -1).mean(axis=1)
                             for mod in (gb, logi))


def contributions(X):
    """Décompose le score d'un dossier : départ F0 et apport de chacun des arbres."""
    modele = gb.named_steps["gb"]
    xi = np.asarray(gb.named_steps["imputation"].transform(X), dtype=np.float32)
    apports = np.array([modele.learning_rate * a[0].predict(xi)[0] for a in modele.estimators_])
    return xi, float(modele.decision_function(xi)[0] - apports.sum()), apports


def dessin_arbre(numero, xi):
    """Dessine un arbre du modèle et met en évidence le chemin suivi par le dossier."""
    modele = gb.named_steps["gb"]
    arbre = modele.estimators_[numero - 1][0]
    t, noms = arbre.tree_, list(X_te.columns)
    chemin = set(arbre.decision_path(xi).indices)
    fig, pos, aretes = go.Figure(), {}, []

    def placer(n, x, y, ecart):
        pos[n] = (x, y)
        if t.children_left[n] >= 0:
            for enfant, dx in ((t.children_left[n], -ecart), (t.children_right[n], ecart)):
                aretes.append((n, enfant))
                placer(enfant, x + dx, y - 1, ecart / 2)

    def question(n):
        var, s = noms[t.feature[n]], t.threshold[n]
        if var.startswith("statut_"):
            return f"Statut autre que<br>« {var[7:].lower()} » ?"
        if var in ("garantie", "mobile_banking"):
            return f"Sans {LIBELLES[var].lower()} ?"
        seuil_txt = pct(s) if var == "taux_endettement" else milliers(s, 1)
        return f"{LIBELLES[var]}<br>≤ {seuil_txt} ?"

    placer(0, 0, 0, 1.0)
    for a, b in aretes:
        actif, gauche = a in chemin and b in chemin, b == t.children_left[a]
        fig.add_trace(go.Scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines", hoverinfo="skip",
                                 line=dict(color=CORAL if actif else GREY_CLAIR, width=4 if actif else 1.5)))
        fig.add_annotation(x=(pos[a][0] + pos[b][0]) / 2, y=(pos[a][1] + pos[b][1]) / 2, showarrow=False,
                           text="oui" if gauche else "non", xshift=-18 if gauche else 18, font=dict(size=12, color=GREY))
    for n, (x, y) in pos.items():
        feuille, actif = t.children_left[n] < 0, n in chemin
        texte = f"<b>{signe(modele.learning_rate * t.value[n][0][0], 4)}</b>" if feuille else question(n)
        fig.add_annotation(x=x, y=y, text=texte, showarrow=False, borderpad=7, font=dict(size=12, color=NAVY),
                           bgcolor="#FDE6DE" if actif and feuille else "#FFFFFF",
                           bordercolor=CORAL if actif else GREY_CLAIR, borderwidth=2 if actif else 1)
    fig.update_layout(title=f"Arbre n° {numero} : le chemin du dossier est en corail", showlegend=False)
    fig.update_xaxes(visible=False, range=[-1.95, 1.95])
    fig.update_yaxes(visible=False, range=[-2.3, 0.35])
    return fig


# ----- Explication d'un score et contre-propositions
FACTEURS = ["taux_endettement", "incidents_paiement_12m", "anciennete_banque_ans", "statut_pro", "garantie",
            "solde_moyen_kfcfa", "age", "revenu_mensuel_kfcfa", "montant_credit_kfcfa", "duree_credit_mois",
            "nb_credits_anterieurs", "mobile_banking"]


def nom_court(var):
    return "Statut professionnel" if var == "statut_pro" else re.sub(r" \((ans|mois|kFCFA)\)$", "", LIBELLES[var])


def bon_payeur_type():
    """Profil de référence : médiane ou modalité la plus fréquente des clients qui ont remboursé."""
    bons = df_tr[df_tr[CIBLE] == 0]
    return {v: float(bons[v].median()) if pd.api.types.is_numeric_dtype(bons[v]) else bons[v].mode().iloc[0]
            for v in FACTEURS}


def expliquer(dossier, ref):
    """Points de risque dus à chaque variable : écart quand on la remplace par celle du bon payeur type."""
    variantes = pd.concat([dossier] + [dossier.assign(**{v: ref[v]}) for v in FACTEURS], ignore_index=True)
    p = gb.predict_proba(coder_dossiers(variantes))[:, 1]
    return pd.Series(p[0] - p[1:], index=FACTEURS)


def motif(var, dossier, ref):
    """Formulation d'un motif de refus."""
    v, r = dossier.iloc[0][var], ref[var]
    textes = {
        "taux_endettement": lambda: f"un taux d'endettement de {pct0(v)}, contre {pct0(r)} pour un bon payeur type",
        "incidents_paiement_12m": lambda: f"{int(v)} incident{'s' if v > 1 else ''} de paiement sur les douze derniers mois",
        "anciennete_banque_ans": lambda: f"une ancienneté à la banque de {dec(v, 1)} an{'s' if v >= 2 else ''}",
        "statut_pro": lambda: f"la situation professionnelle déclarée ({v.lower()})",
        "garantie": lambda: "l'absence de garantie" if v == "Non" else "les conditions de la garantie",
        "solde_moyen_kfcfa": lambda: f"un solde moyen de {milliers(v)} kFCFA",
        "age": lambda: f"l'âge du demandeur ({int(v)} ans)",
        "revenu_mensuel_kfcfa": lambda: f"un revenu mensuel de {milliers(v)} kFCFA",
        "montant_credit_kfcfa": lambda: f"le montant demandé ({milliers(v)} kFCFA)",
        "duree_credit_mois": lambda: f"la durée demandée ({int(v)} mois)",
        "nb_credits_anterieurs": lambda: f"le nombre de crédits antérieurs ({int(v)})",
        "mobile_banking": lambda: "l'usage du mobile banking",
    }
    return textes[var]()


def contre_propositions(dossier, seuil_refus):
    """Plus petits changements du montage (montant, durée, garantie) qui font passer sous le seuil.

    Hypothèse : la mensualité, donc l'endettement, varie comme montant / durée.
    """
    r = dossier.iloc[0]
    lignes = []
    for g in (["Oui"] if r["garantie"] == "Oui" else ["Non", "Oui"]):
        for d in [d for d in (12, 24, 36, 48, 60) if d >= r["duree_credit_mois"]]:
            for f in np.round(np.arange(1.0, 0.24, -0.05), 2):
                montant = max(50, round(r["montant_credit_kfcfa"] * f / 50) * 50) if f < 1 else r["montant_credit_kfcfa"]
                part = montant / r["montant_credit_kfcfa"]
                lignes.append({**r.to_dict(), "garantie": g, "duree_credit_mois": d, "montant_credit_kfcfa": montant,
                               "taux_endettement": r["taux_endettement"] * part * r["duree_credit_mois"] / d,
                               "effort": (1 - part) * 3 + (d - r["duree_credit_mois"]) / 48 + .4 * (g != r["garantie"])})
    options = pd.DataFrame(lignes)
    options["p"] = gb.predict_proba(coder_dossiers(options.drop(columns="effort")))[:, 1]
    options = options[options["p"] < seuil_refus].sort_values("effort")
    # une seule proposition (la moins contraignante) par couple durée / garantie
    return options.drop_duplicates(["duree_credit_mois", "garantie"]).head(3)


# =============================================================================
# 6. PAGES
# =============================================================================

# ---------------------------------- Accueil ---------------------------------
def page_accueil():
    bandeau("Risque de défaut de crédit",
            "Anticiper les défauts de remboursement grâce au machine learning, "
            "pour décider plus vite et mieux protéger le portefeuille.",
            rangees=[
                [hexagone(milliers(len(df)), "Crédits analysés"),
                 hexagone(pct(taux_global), "Taux de défaut"),
                 hexagone(pct0(m["Rappel"]), "Défauts détectés")],
                [hexagone(dec(m["Coût moyen"], 1), "Coût moyen", unite="kFCFA", teinte="corail",
                          mention=f"{pct0(gain, signe=True)} vs comité"),
                 hexagone(dec(m["AUC-ROC"]), "AUROC (test)")],
            ])
    source(f"{SOURCE_BASE} ; détection, coût et AUROC : jeu de test (400 dossiers), seuil {dec(seuil)}")

    titre_section("Portrait du portefeuille")
    col_a, col_b = st.columns([1, 1.4])
    with col_a:
        fig = go.Figure(go.Pie(
            labels=["Remboursé", "Défaut"], values=[1 - taux_global, taux_global], hole=.7, sort=False,
            marker=dict(colors=[TEAL, CORAL], line=dict(color="#FFFFFF", width=4)), pull=[0, .05], rotation=85,
            domain=dict(x=[.08, .92], y=[.04, .94]),
            text=[pct(1 - taux_global, 2), pct(taux_global, 2)], texttemplate="<b>%{text}</b><br>%{label}",
            textposition="outside", textfont=dict(size=13, color=NAVY), showlegend=False,
            hovertemplate="<b>%{label}</b><br>%{text} des crédits<extra></extra>"))
        fig.add_annotation(text=f"<b>{pct(taux_global)}</b><br><span style='font-size:13px'>de défauts</span>",
                           x=0.5, y=0.5, showarrow=False, font=dict(family=POLICE_TITRE, size=26, color=NAVY))
        fig.update_layout(title="Répartition des crédits")
        graphique(fig, SOURCE_BASE, 350)
    with col_b:
        par_statut = df.groupby("statut_pro")[CIBLE].mean().sort_values()
        effectifs = df["statut_pro"].value_counts()
        couleurs = [CORAL if v > taux_global else TEAL for v in par_statut.values]
        fin = max(par_statut.values) * 1.08   # longueur des pistes grises
        fig = go.Figure()
        fig.add_trace(go.Bar(x=[fin] * len(par_statut), y=par_statut.index, orientation="h", width=.5,
                             marker=dict(color="#E3EBF5", cornerradius=6), hoverinfo="skip"))
        fig.add_trace(go.Bar(
            x=par_statut.values, y=par_statut.index, orientation="h", width=.5,
            marker=dict(color=couleurs, cornerradius=6),
            customdata=[[pct(v), milliers(effectifs[s])] for s, v in par_statut.items()],
            hovertemplate="<b>%{y}</b><br>Taux de défaut : %{customdata[0]}<br>"
                          "Effectif : %{customdata[1]} crédits<extra></extra>"))
        for (s, v), c in zip(par_statut.items(), couleurs):   # valeurs alignées à droite
            fig.add_annotation(x=fin, y=s, text=f"<b>{pct0(v)}</b>", showarrow=False, xanchor="left", xshift=12,
                               font=dict(family=POLICE_TITRE, size=17, color=c))
        fig.add_vline(x=taux_global, line_dash="dot", line_color=NAVY, line_width=1.5,
                      annotation_text=f"moyenne {pct(taux_global)}", annotation_position="top",
                      annotation_font=dict(size=12, color=GREY))
        fig.update_xaxes(visible=False, range=[0, fin * 1.14])
        fig.update_yaxes(showgrid=False)
        fig.update_layout(barmode="overlay", showlegend=False)
        fig.update_layout(title="Taux de défaut par statut professionnel")
        graphique(fig, SOURCE_BASE, 350)

    titre_section("Points clés")
    i1, i2, i3 = st.columns(3)
    with i1:
        message("Les incidents pèsent lourd",
                "Le défaut passe de 11 % sans incident à plus de 37 % avec deux incidents sur 12 mois.")
    with i2:
        message("Le statut compte",
                "Les demandeurs sans emploi font défaut à plus de 40 %, contre environ 12 % pour les salariés.")
    with i3:
        if gain < 0:
            message("Le modèle coûte moins cher que la règle",
                    f"Au seuil {dec(seuil)}, le Gradient Boosting réduit le coût des erreurs de {pct0(abs(gain))} "
                    "par rapport à la règle du comité. Une régression logistique bien réglée fait aussi bien : "
                    "sur ces données, les effets sont presque additifs.")
        else:
            message("À ce seuil, le modèle perd son avantage",
                    f"Au seuil {dec(seuil)}, le coût des erreurs n'est plus inférieur à celui de la règle du comité "
                    f"({pct0(gain, signe=True)}). Le seuil retenu sur l'apprentissage est {dec(SEUIL)}.")


# ---------------------------------- Données ---------------------------------
def page_donnees():
    bandeau("Exploration des données",
            "Comprendre le portefeuille avant de modéliser : distributions, valeurs manquantes et liens avec le défaut.")

    titre_section("Distribution d'une variable selon l'issue du crédit")
    variables = {
        "Taux d'endettement": "taux_endettement",
        "Âge": "age",
        "Revenu mensuel (kFCFA)": "revenu_mensuel_kfcfa",
        "Montant du crédit (kFCFA)": "montant_credit_kfcfa",
        "Solde moyen (kFCFA)": "solde_moyen_kfcfa",
        "Ancienneté bancaire (ans)": "anciennete_banque_ans",
    }
    choix = st.selectbox("Choisir une variable", list(variables.keys()), label_visibility="collapsed")
    var = variables[choix]
    fig = go.Figure()
    for val, nom, couleur in [(0, "Remboursé", TEAL), (1, "Défaut", CORAL)]:
        fig.add_trace(go.Histogram(x=df.loc[df[CIBLE] == val, var].dropna(), name=nom,
                                   marker=dict(color=couleur, line=dict(color="white", width=1)), opacity=.68,
                                   histnorm="probability density", nbinsx=35,
                                   hovertemplate=f"<b>{nom}</b><br>{choix} : %{{x}}<br>Densité : %{{y:.3~r}}<extra></extra>"))
    fig.update_layout(barmode="overlay", bargap=.04, title=f"{choix} : remboursé contre défaut",
                      xaxis_title=choix, yaxis_title="Densité")
    graphique(fig, SOURCE_BASE, 400)

    titre_section("Effet des incidents de paiement")
    g = df.groupby("incidents_paiement_12m")[CIBLE].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 5]  # on ignore les groupes trop petits pour être fiables
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=g["incidents_paiement_12m"], y=g["count"], name="Effectif",
                         marker_color=GREY_CLAIR, width=.5,
                         hovertemplate="%{x} incident(s)<br>Effectif : <b>%{y}</b> crédits<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=g["incidents_paiement_12m"], y=g["mean"], name="Taux de défaut",
                             mode="lines+markers+text", text=[pct0(v) for v in g["mean"]],
                             textposition="top center", line=dict(color=CORAL, width=3),
                             textfont=dict(family=POLICE_TITRE, size=15, color=CORAL),
                             marker=dict(size=13, color=CORAL, line=dict(color="white", width=3)),
                             hovertemplate="%{x} incident(s)<br>Taux de défaut : <b>%{text}</b><extra></extra>"), secondary_y=True)
    fig.update_xaxes(title="Incidents de paiement sur 12 mois", dtick=1)
    fig.update_yaxes(title="Effectif", secondary_y=False)
    fig.update_yaxes(title="Taux de défaut", secondary_y=True, showgrid=False,
                     tickvals=[0, .2, .4, .6], ticktext=[pct0(v) for v in (0, .2, .4, .6)],
                     range=[0, g["mean"].max() * 1.18])
    fig.update_layout(title="Effectif et taux de défaut selon le nombre d'incidents")
    graphique(fig, f"{SOURCE_BASE} ; groupes d'au moins 5 crédits", 410)

    titre_section("Qualité des données")
    q1, q2 = st.columns([1, 2.2])
    with q1:
        manq = df.isna().sum()
        manq = manq[manq > 0]
        if len(manq):
            message("Valeurs manquantes",
                    f"<b>{int(manq.sum())}</b> valeurs absentes, toutes dans le revenu mensuel "
                    f"({pct(manq.iloc[0] / len(df))} des dossiers). Elles sont remplacées par la médiane.", "")
        else:
            st.success("Aucune valeur manquante.")
    with q2:
        stats = df.describe().T
        titres = {"mean": "Moyenne", "50%": "Médiane", "min": "Minimum", "max": "Maximum"}
        colonnes = {"Variable": [LIBELLES.get(v, v) for v in stats.index]}
        for col, titre in titres.items():
            colonnes[titre] = [milliers(v, 2) for v in stats[col]]
        tableau(pd.DataFrame(colonnes))
        source(SOURCE_BASE)

    titre_section("Nature et traitement des variables")
    tableau(pd.DataFrame([
        ["Défaut", "Qualitative binaire", "Variable à expliquer (classification)"],
        ["Âge, revenu, ancienneté, solde, montant, endettement", "Quantitatives continues", "Gardées telles quelles"],
        ["Crédits antérieurs, incidents", "Comptages", "Gardés tels quels"],
        ["Durée du crédit", "Discrète ordonnée (12 à 60 mois)", "Traitée comme un nombre"],
        ["Statut professionnel", "Nominale à 4 modalités", "Quatre indicatrices 0 / 1"],
        ["Garantie, mobile banking", "Binaires", "Codées 0 / 1"],
        ["Identifiant du client", "Identifiant", "Écarté du modèle"],
    ], columns=["Variables", "Nature", "Traitement"]), classe="texte")
    source(f"{SOURCE_BASE} ; seule la régression logistique standardise les variables quantitatives")


# ---------------------------------- Comprendre ------------------------------
def page_comprendre():
    bandeau("Comprendre le modèle",
            "Le gradient boosting additionne de petits arbres : chacun corrige les erreurs des précédents. "
            "On peut le voir se construire, puis suivre un dossier arbre par arbre.")
    naissance, chemin = st.tabs(["Le modèle se construit", "Le chemin d'un dossier"])

    # ----- Sous-onglet 1 : carte du risque animée
    with naissance:
        titre_section("Chaque arbre affine la carte du risque")
        g, d = st.columns([1, 2.8])
        with g:
            taux = st.select_slider("Taux d'apprentissage ν", [0.05, 0.1, 0.3, 0.6], value=0.1, format_func=lambda v: f"{v:g}".replace(".", ","))
            profondeur = st.radio("Profondeur des arbres", [1, 2, 3], index=1, horizontal=True)
            montrer = st.checkbox("Afficher les clients en défaut", value=True)
        gx, gy, cartes, pertes = construction_2d(taux, profondeur)

        def chaleur(k):
            return go.Heatmap(x=gx, y=gy, z=cartes[k], zmin=0, zmax=.6,
                              colorscale=[[0, "#D5EEEA"], [.25, "#FFF6EE"], [.6, "#F3A183"], [1, CORAL]],
                              colorbar=dict(title="Risque", tickvals=[0, .2, .4, .6], thickness=12,
                                            ticktext=[pct0(v) for v in (0, .2, .4, .6)]),
                              hovertemplate="Endettement : %{x:.2f}<br>Ancienneté : %{y:.1f} ans<br>Risque : %{z:.2f}<extra></extra>")

        def legende(k):
            return f"{k} arbre{'s' if k > 1 else ''} · log-loss d'apprentissage {dec(pertes[k], 3)}"

        traces = [chaleur(0)]
        if montrer:
            defauts = df_tr[df_tr[CIBLE] == 1]
            traces.append(go.Scatter(x=defauts["taux_endettement"], y=defauts["anciennete_banque_ans"], mode="markers",
                                     marker=dict(size=6, color=NAVY, opacity=.6, line=dict(width=.6, color="white")),
                                     hoverinfo="skip"))
        fig = go.Figure(data=traces, frames=[go.Frame(data=[chaleur(k)], traces=[0], name=str(k),
                                                      layout=go.Layout(title_text=legende(k))) for k in ETAPES_ANIM])
        fig.update_layout(
            title=legende(0), showlegend=False,
            xaxis=dict(title="Taux d'endettement", range=[.02, 1]),
            yaxis=dict(title="Ancienneté à la banque (ans)", range=[0, 35]),
            updatemenus=[dict(type="buttons", direction="left", x=1, y=1.03, xanchor="right", yanchor="bottom",
                              showactive=False, bgcolor="white", bordercolor=TEAL, font=dict(color=NAVY), buttons=[
                dict(label="Lecture", method="animate",
                     args=[None, dict(frame=dict(duration=650, redraw=True), transition=dict(duration=0),
                                      fromcurrent=True, mode="immediate")]),
                dict(label="Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
            sliders=[dict(x=0, len=1, y=-.16, yanchor="top", currentvalue=dict(visible=False), activebgcolor=TEAL,
                          font=dict(size=11, color=GREY), steps=[
                dict(label=str(k), method="animate",
                     args=[[str(k)], dict(frame=dict(duration=0, redraw=True), mode="immediate")]) for k in ETAPES_ANIM])])
        with d:
            graphique(fig, "TD1, jeu d'apprentissage (1 600 dossiers), modèle pédagogique à deux variables", 560, bas=110)
        with g:
            carte("Log-loss sans arbre", dec(pertes[0], 3))
            carte("Log-loss après 160 arbres", dec(pertes[160], 3), "", TEAL)
        message("Comment lire cette carte",
                f"Sans arbre, tout le monde a le même risque : {pct(df_tr[CIBLE].mean())}, le taux de défaut de l'apprentissage. "
                "Cliquez sur <b>Lecture</b> : les arbres découpent la carte, d'abord grossièrement, puis finement. "
                "Avec ν = 0,6 et une profondeur de 3, elle se couvre de petites taches : le modèle apprend le bruit. "
                "Cette démonstration n'utilise que deux variables ; le modèle évalué ailleurs les utilise toutes.", "")

    # ----- Sous-onglet 2 : décomposition du score d'un dossier du test
    with chemin:
        titre_section("Un score est une somme de petits apports")
        ordre = np.argsort(-proba_gb)
        exemple = next((i for i, k in enumerate(ordre) if y_te[k] == 1 and SEUIL < proba_gb[k] < .5), 0)
        g, d = st.columns([1, 2.2])
        with g:
            k = st.selectbox("Dossier du jeu de test, du plus au moins risqué", list(ordre), index=exemple,
                             format_func=lambda j: f"{df_te[ID].iloc[j]} · risque {pct0(proba_gb[j])} · "
                                                   f"{'défaut' if y_te[j] else 'remboursé'}")
        xi, f0, apports = contributions(X_te.iloc[[k]])
        cumul = np.concatenate([[f0], f0 + np.cumsum(apports)])
        proba = 1 / (1 + np.exp(-cumul))
        r = df_te.iloc[k]
        with g:
            carte("Départ F₀", pct(proba[0]), "Taux de défaut moyen")
            carte(f"Après {len(apports)} arbres", pct(proba[-1]), "", CORAL if proba[-1] >= seuil else TEAL)
            message("Le dossier", f"{r['age']} ans, {r['statut_pro'].lower()}, endettement {pct0(r['taux_endettement'])}, "
                                  f"{r['incidents_paiement_12m']} incident(s), {milliers(r['montant_credit_kfcfa'])} kFCFA sur "
                                  f"{r['duree_credit_mois']} mois, garantie : {r['garantie'].lower()}.", "")
        with d:
            fig = go.Figure(go.Scatter(x=np.arange(len(proba)), y=proba, mode="lines", line=dict(color=NAVY, width=3),
                                       hovertemplate="Après %{x} arbres : %{y:.3f}<extra></extra>"))
            fig.add_hline(y=seuil, line_dash="dot", line_color=CORAL, annotation_text=f"seuil de refus {dec(seuil)}",
                          annotation_position="top right")
            fig.update_layout(title="Le risque, arbre après arbre", xaxis_title="Nombre d'arbres",
                              yaxis_title="Probabilité de défaut", showlegend=False)
            fig.update_yaxes(range=[0, max(proba.max(), seuil) * 1.2])
            graphique(fig, SOURCE_TEST, 400)

        titre_section("La cascade du score")
        pas = 100
        blocs = [apports[i:i + pas].sum() for i in range(0, len(apports), pas)]
        fig = go.Figure(go.Waterfall(
            x=["Départ F₀"] + [f"Arbres {i + 1} à {i + pas}" for i in range(0, len(apports), pas)] + ["Score final"],
            measure=["absolute"] + ["relative"] * len(blocs) + ["total"], y=[f0] + blocs + [0],
            text=[signe(v) for v in [f0] + blocs + [cumul[-1]]], textposition="outside", hoverinfo="skip",
            connector=dict(line=dict(color=GREY_CLAIR, width=1)), increasing=dict(marker=dict(color=CORAL)),
            decreasing=dict(marker=dict(color=TEAL)), totals=dict(marker=dict(color=NAVY))))
        fig.update_layout(title="Corail : aggrave le risque ; sarcelle : le réduit", yaxis_title="Score (log des cotes)",
                          showlegend=False)
        bas_y, haut_y = min(0, cumul.min()), max(0, cumul.max())
        marge = .16 * (haut_y - bas_y)
        fig.update_yaxes(range=[bas_y - marge, haut_y + marge])
        graphique(fig, SOURCE_TEST, 400)
        message("Du score à la probabilité",
                f"Le score final vaut {signe(cumul[-1])}. La fonction logistique le transforme en probabilité : "
                f"1 / (1 + exp(−score)) = {pct(proba[-1])}.", "")

        titre_section("À l'intérieur d'un arbre")
        g, d = st.columns([1, 2.8])
        with g:
            numero = st.slider("Arbre n°", 1, len(apports), 1)
            carte("Apport au score", signe(apports[numero - 1], 4), "Déjà multiplié par ν",
                  CORAL if apports[numero - 1] > 0 else TEAL)
        with d:
            graphique(dessin_arbre(numero, xi), "modèle Gradient Boosting validé", 360)


# ---------------------------------- Modèle ----------------------------------
def page_modele():
    bandeau("Modèle et performances",
            "Le Gradient Boosting face à la règle du comité et à la régression logistique, "
            "évalués sur des dossiers jamais vus pendant l'apprentissage.")
    m_logi = metriques(y_te, (proba_logi >= SEUIL_LOGI).astype(int), proba_logi)
    m_gb05 = metriques(y_te, (proba_gb >= 0.5).astype(int), proba_gb)
    m_tout = metriques(y_te, np.zeros(len(y_te), dtype=int))

    perf, couts, interpretation, reglage = st.tabs(["Performances", "Seuil et coûts", "Interprétation", "Sur-apprentissage"])

    # ----- Sous-onglet 1 : performances
    with perf:
        titre_section("Comparaison des approches")
        lignes = (m_tout, M_REGLE, m_logi, m_gb05, m)
        tableau(pd.DataFrame({
            "Approche (seuil)": ["Tout accorder", "Règle du comité", f"Régression logistique ({dec(SEUIL_LOGI)})",
                                 "Gradient Boosting (0,50)", f"Gradient Boosting ({dec(seuil)})"],
            "Coût moyen (kFCFA)": [dec(x["Coût moyen"], 1) for x in lignes],
            "Demandes refusées": [barre(x["Part de refus"]) for x in lignes],
            "Rappel": [barre(x["Rappel"]) for x in lignes],
            "Précision": [barre(x["Précision"]) for x in lignes],
            # « — » quand l'AUROC n'existe pas (règles sans score)
            "AUROC": [dec(x["AUC-ROC"], 3) if "AUC-ROC" in x else "—" for x in lignes],
        }), forte=4)
        source(SOURCE_TEST)
        st.caption("Les règles sans score (tout accorder, comité) n'ont pas d'AUROC. La régression logistique est évaluée "
                   "au seuil choisi sur l'apprentissage ; le seuil 0,50 est montré pour rappeler qu'il ne convient pas ici. "
                   "Avec 58 défauts dans le test, un écart de quelques points d'AUROC entre les deux modèles n'est pas significatif.")

        titre_section("Courbes d'évaluation")
        c1, c2 = st.columns(2)
        fpr, tpr, _ = roc_curve(y_te, proba_gb)
        fpr2, tpr2, _ = roc_curve(y_te, proba_logi)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"Gradient Boosting ({dec(m['AUC-ROC'], 3)})",
                                     line=dict(color=CORAL, width=3), fill="tozeroy",
                                     fillgradient=dict(type="vertical", colorscale=[[0, "rgba(228,87,46,0)"],
                                                                                    [1, "rgba(228,87,46,.28)"]]),
                                     hovertemplate="%{x:.2f} ; %{y:.2f}"))
            fig.add_trace(go.Scatter(x=fpr2, y=tpr2, name=f"Régression logistique ({dec(m_logi['AUC-ROC'], 3)})",
                                     line=dict(color=NAVY, width=2, dash="dash")))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Hasard", mode="lines", line=dict(color=GREY, dash="dot")))
            fig.update_layout(title="Courbe ROC", xaxis_title="Faux positifs", yaxis_title="Vrais positifs")
            graphique(fig, SOURCE_TEST, 430)
        with c2:
            prec, rec, _ = precision_recall_curve(y_te, proba_gb)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=rec, y=prec, name=f"Gradient Boosting ({dec(m['AUC-PR'], 3)})",
                                     line=dict(color=CORAL, width=3), fill="tozeroy",
                                     fillgradient=dict(type="vertical", colorscale=[[0, "rgba(228,87,46,0)"],
                                                                                    [1, "rgba(228,87,46,.28)"]]),
                                     hovertemplate="%{x:.2f} ; %{y:.2f}"))
            fig.add_hline(y=y_te.mean(), line_dash="dot", line_color=GREY,
                          annotation_text="Hasard", annotation_position="top left")
            fig.update_layout(title="Courbe précision-rappel", xaxis_title="Rappel", yaxis_title="Précision",
                              showlegend=True)
            fig.update_yaxes(range=[0, 1.02])
            fig.update_xaxes(range=[0, 1.02])
            graphique(fig, SOURCE_TEST, 430)

        titre_section("Matrices de confusion")
        c1, c2 = st.columns(2)
        for col, pred, titre in [(c1, regle_comite(df_te), "Règle du comité"),
                                 (c2, (proba_gb >= seuil).astype(int), f"Gradient Boosting (seuil {dec(seuil)})")]:
            cm = confusion_matrix(y_te, pred)
            fig = go.Figure(go.Heatmap(
                z=cm, x=["Remboursé", "Défaut"], y=["Remboursé", "Défaut"],
                colorscale=[[0, "#EAF0F7"], [1, NAVY]], showscale=False, xgap=6, ygap=6,
                text=cm, texttemplate="<b>%{text}</b>", textfont=dict(family=POLICE_TITRE, size=22),
                hovertemplate="Réel : %{y}<br>Prédit : %{x}<br>Effectif : %{z}<extra></extra>"))
            fig.update_layout(title=titre, xaxis_title="Prédit", yaxis_title="Réel", yaxis_autorange="reversed")
            with col:
                graphique(fig, SOURCE_TEST, 340)

    # ----- Sous-onglet 2 : seuil et coûts
    with couts:
        titre_section(f"Résultats au seuil {dec(seuil)}")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            carte("Coût par demandeur", f"{dec(m['Coût moyen'], 1)} kFCFA",
                  f"Règle du comité : {dec(M_REGLE['Coût moyen'], 1)} kFCFA", CORAL)
        with c2:
            carte("Rappel", pct0(m["Rappel"]), "Part des défauts détectés")
        with c3:
            carte("Précision", pct0(m["Précision"]), "Refus justifiés")
        with c4:
            carte("Demandes refusées", pct0(m["Part de refus"]),
                  f"Règle du comité : {pct0(M_REGLE['Part de refus'])}")
        source(SOURCE_TEST)

        titre_section("Coût des erreurs selon le seuil")
        fig = go.Figure(go.Scatter(x=GRILLE_SEUILS, y=COUTS_SEUILS, mode="lines", name="Gradient Boosting",
                                   line=dict(color=CORAL, width=3),
                                   hovertemplate="Seuil %{x:.2f} : %{y:.1f} kFCFA<extra></extra>"))
        fig.add_hline(y=COUT_TOUT_ACCORDER, line_dash="dot", line_color=GREY,
                      annotation_text="Tout accorder", annotation_position="top right")
        fig.add_vline(x=SEUIL, line_dash="dash", line_color=NAVY,
                      annotation_text=f"Seuil retenu {dec(SEUIL)}", annotation_position="top right")
        if seuil != SEUIL:   # position actuelle du curseur, si elle diffère du seuil retenu
            fig.add_vline(x=seuil, line_dash="dot", line_color=TEAL,
                          annotation_text=f"Curseur {dec(seuil)}", annotation_position="bottom right")
        fig.update_layout(title="Coût moyen par demandeur (kFCFA), scores hors-échantillon de l'apprentissage",
                          xaxis_title="Seuil de décision", yaxis_title="kFCFA", showlegend=False)
        graphique(fig, SOURCE_APP, 390)
        message("Comment le seuil a été choisi",
                f"Le seuil fixe à partir de quelle probabilité un dossier est refusé. Le seuil opérationnel "
                f"({dec(SEUIL)}) a été choisi sur l'apprentissage, par validation croisée, pour minimiser le coût "
                f"{COUT_FN} × FN + {COUT_FP} × FP : le jeu de test n'a servi qu'à l'évaluation finale. "
                f"Seuil théorique si les probabilités sont bien calibrées : {COUT_FP} / ({COUT_FP} + {COUT_FN}) "
                f"≈ {dec(SEUIL_THEORIQUE)}. Déplacez le curseur de la barre latérale pour voir l'effet d'un autre seuil.", "")

        titre_section("Ce que chaque règle coûte à la banque en un an")
        g, d = st.columns([1, 2.4])
        with g:
            volume = st.number_input("Demandes de crédit par an", 1000, 200000, 10000, step=1000)
        noms = ["Tout accorder", "Règle du comité", "Gradient Boosting", "Régression logistique"]
        regles = [m_tout, M_REGLE, m, m_logi]
        # effectifs du test (FN, FP) ramenés au volume annuel, en millions de FCFA
        pertes = [x["FN"] * COUT_FN * volume / len(y_te) / 1000 for x in regles]
        marges = [x["FP"] * COUT_FP * volume / len(y_te) / 1000 for x in regles]
        totaux = [a + b for a, b in zip(pertes, marges)]
        ecart = totaux[1] - totaux[2]
        with g:
            carte("Économie annuelle" if ecart >= 0 else "Surcoût annuel", f"{milliers(abs(ecart))} M FCFA",
                  f"Gradient Boosting au seuil {dec(seuil)}, face au comité", TEAL if ecart >= 0 else CORAL)
        with d:
            fig = go.Figure()
            for valeurs, nom, c in [(pertes, "Pertes sur défauts accordés", CORAL),
                                    (marges, "Marge perdue sur bons clients refusés", GREY_CLAIR)]:
                fig.add_trace(go.Bar(x=noms, y=valeurs, name=nom, width=.5, marker=dict(color=c),
                                     hovertemplate=f"<b>%{{x}}</b><br>{nom} : %{{y:,.0f}} M FCFA<extra></extra>"))
            for nom, v in zip(noms, totaux):
                fig.add_annotation(x=nom, y=v, text=f"<b>{milliers(v)}</b>", showarrow=False, yshift=13,
                                   font=dict(family=POLICE_TITRE, size=15, color=NAVY))
            fig.update_layout(barmode="stack", title="Coût annuel des erreurs (millions de FCFA)")
            fig.update_yaxes(range=[0, max(totaux) * 1.15])
            graphique(fig, f"{SOURCE_TEST}, rapporté à {milliers(volume)} demandes par an", 400)
        st.caption("Projection : elle suppose que les futurs demandeurs ressemblent à ceux du jeu de test, qui ne compte "
                   "que 58 défauts. C'est un ordre de grandeur, pas une prévision.")

    # ----- Sous-onglet 3 : interprétation
    with interpretation:
        titre_section("Variables les plus influentes")
        imp = importance_variables().tail(10)
        fig = go.Figure(go.Bar(
            x=imp["baisse"], y=[LIBELLES.get(v, v) for v in imp["variable"]], orientation="h",
            error_x=dict(type="data", array=imp["ecart"], color=GREY),
            width=.55, marker=dict(color=[TEAL if v == imp["baisse"].max() else "#7DBDB5" for v in imp["baisse"]]),
            hovertemplate="<b>%{y}</b><br>Baisse d'AUROC : %{x:.3f}<extra></extra>"))
        fig.update_layout(title="Importance par permutation",
                          xaxis_title="Baisse d'AUROC quand la variable est brouillée")
        graphique(fig, f"{SOURCE_TEST}, 10 permutations par variable", 460)

        titre_section("Effet d'une variable sur le risque")
        g, d = st.columns([1, 2.4])
        with g:
            variable = st.selectbox("Variable étudiée", VAR_NUM, index=VAR_NUM.index("taux_endettement"),
                                    format_func=LIBELLES.get)
        grille, effet_gb, effet_logi = dependance(variable)
        with g:
            message("Lecture", "On fixe la variable à une même valeur pour tous les clients, puis on calcule le risque moyen. "
                               "La régression logistique impose une courbe lisse ; le Gradient Boosting avance par paliers "
                               "et peut donc repérer un effet de seuil.", "")
        with d:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=grille, y=effet_gb, name="Gradient Boosting", line=dict(color=CORAL, width=3),
                                     hovertemplate="%{x:.2f} : %{y:.3f}"))
            fig.add_trace(go.Scatter(x=grille, y=effet_logi, name="Régression logistique",
                                     line=dict(color=NAVY, width=2, dash="dash"), hovertemplate="%{x:.2f} : %{y:.3f}"))
            if variable == "taux_endettement":
                fig.add_vline(x=.40, line_dash="dot", line_color=GREY, annotation_text="seuil du comité : 40 %",
                              annotation_position="top left")
            fig.update_layout(title=f"Risque moyen selon : {LIBELLES[variable].lower()}", xaxis_title=LIBELLES[variable],
                              yaxis_title="Probabilité moyenne de défaut")
            fig.update_yaxes(rangemode="tozero")
            graphique(fig, "TD1, jeu d'apprentissage (1 600 dossiers), dépendance partielle", 420)

    # ----- Sous-onglet 4 : sur-apprentissage
    with reglage:
        titre_section("Combien d'arbres faut-il ?")
        g, d = st.columns([1, 2.4])
        with g:
            nu = st.select_slider("Taux d'apprentissage ν", [0.01, 0.05, 0.1, 0.2, 0.5], value=0.1, key="nu_pertes",
                                  format_func=lambda v: f"{v:g}".replace(".", ","))
            prof = st.select_slider("Profondeur des arbres", [1, 2, 3, 4, 5], value=3, key="prof_pertes")
        app, val = courbes_pertes(nu, prof)
        arret = int(val.argmin()) + 1
        with g:
            carte("Meilleur nombre d'arbres", str(arret), f"Perte de validation : {dec(val.min(), 3)}", TEAL)
            carte("Après 400 arbres", dec(val[-1], 3), f"Perte d'apprentissage : {dec(app[-1], 3)}", CORAL)
        with d:
            fig = go.Figure()
            x = np.arange(1, len(app) + 1)
            fig.add_trace(go.Scatter(x=x, y=app, name="Apprentissage", line=dict(color=GREY, width=2, dash="dash"),
                                     hovertemplate="%{x} arbres : %{y:.3f}"))
            fig.add_trace(go.Scatter(x=x, y=val, name="Validation", line=dict(color=CORAL, width=3),
                                     hovertemplate="%{x} arbres : %{y:.3f}"))
            fig.add_trace(go.Scatter(x=[arret], y=[val.min()], mode="markers", name="Minimum de validation",
                                     marker=dict(size=14, color=TEAL, line=dict(color="white", width=3)), hoverinfo="skip"))
            fig.update_layout(title="Perte (log-loss) après chaque arbre", xaxis_title="Nombre d'arbres", yaxis_title="Log-loss")
            graphique(fig, "TD1, jeu d'apprentissage : 1 200 dossiers pour apprendre, 400 pour valider", 430)
        message("Pourquoi ne pas ajouter toujours plus d'arbres ?",
                "La perte d'apprentissage baisse sans cesse : elle ne permet pas de choisir. La perte de validation finit "
                "par remonter quand les nouveaux arbres apprennent du bruit. Le modèle retenu avance à petits pas : "
                f"ν = {dec(PARAMS_GB['learning_rate'])}, {PARAMS_GB['n_estimators']} arbres de profondeur "
                f"{PARAMS_GB['max_depth']}, au moins {PARAMS_GB['min_samples_leaf']} clients par feuille.", "")


# ---------------------------------- Annexe : types d'apprentissage ----------
def page_types():
    bandeau("Types d'apprentissage",
            "Chaque question métier relève d'un type d'apprentissage précis. Choisir le bon cadre conditionne la méthode.")

    cartes = [
        ("a", "Prédire si un demandeur fera défaut", "Supervisé", "Classification binaire", "defaut", NAVY),
        ("b", "Estimer le solde moyen d'un client", "Supervisé", "Régression", "solde_moyen_kfcfa", NAVY),
        ("c", "Prédire la durée de crédit choisie", "Supervisé", "Classification multi-classe", "duree_credit_mois", NAVY),
        ("d", "Regrouper les clients en profils", "Non supervisé", "Clustering", "Aucune", TEAL),
        ("e", "Résumer la clientèle en deux axes", "Non supervisé", "Réduction de dimension", "Aucune", TEAL),
        ("f", "Repérer des opérations atypiques", "Non supervisé", "Détection d'anomalies", "Aucune", TEAL),
        ("g", "Détecter la fraude avec peu de cas confirmés", "Semi-supervisé", "Détection de fraude", "Cas étiquetés", GREY),
        ("h", "Ajuster l'offre de taux selon les réponses", "Par renforcement", "Décision séquentielle", "Récompense", CORAL),
    ]
    titre_section("Huit questions, quatre types d'apprentissage")
    for debut in (0, 4):
        for col, (q, probleme, type_, sous, y, couleur) in zip(st.columns(4), cartes[debut:debut + 4]):
            with col:
                html(f"""<div class="carte" style="--c:{couleur}; min-height:216px">
                    <div class="label">Question {q}</div><h4>{probleme}</h4><span class="type">{type_}</span>
                    <div class="detail"><b>Sous-problème :</b> {sous}<br><b>Variable y :</b> {y}</div></div>""")

    titre_section("Test de la fonction de détection du type de problème")
    cibles = {"defaut": df[CIBLE], "solde_moyen_kfcfa": df["solde_moyen_kfcfa"],
              "duree_credit_mois": df["duree_credit_mois"], "statut_pro": df["statut_pro"]}
    c1, c2 = st.columns(2)
    with c1:
        choix = st.selectbox("Cible à analyser", list(cibles.keys()))
    with c2:
        carte(f"Résultat pour la cible {choix}", type_probleme(cibles[choix]),
              f"{milliers(cibles[choix].nunique())} valeurs distinctes", TEAL)

    titre_section("Âge et solde moyen : sans étiquette, puis par statut")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(x=df["age"], y=df["solde_moyen_kfcfa"], mode="markers",
                                   marker=dict(color=GREY, size=7, opacity=.42, line=dict(color="white", width=.6)),
                                   hovertemplate="%{x} ans<br>Solde : %{y} kFCFA<extra></extra>"))
        fig.update_layout(title="Sans étiquette : structure non supervisée",
                          xaxis_title="Âge", yaxis_title="Solde moyen (kFCFA)")
        graphique(fig, SOURCE_BASE, 430)
    with c2:
        fig = go.Figure()
        palette = {"Salarié": NAVY, "Indépendant": "#94A3B8", "Retraité": TEAL, "Sans emploi": CORAL}
        for statut, couleur in palette.items():
            s = df[df["statut_pro"] == statut]
            fig.add_trace(go.Scatter(x=s["age"], y=s["solde_moyen_kfcfa"], mode="markers", name=statut,
                                     marker=dict(color=couleur, size=7, opacity=.6, line=dict(color="white", width=.6)),
                                     hovertemplate=f"<b>{statut}</b><br>%{{x}} ans<br>Solde : %{{y}} kFCFA<extra></extra>"))
        fig.update_layout(title="Coloré par statut professionnel",
                          xaxis_title="Âge", yaxis_title="Solde moyen (kFCFA)")
        graphique(fig, SOURCE_BASE, 430)


# ---------------------------------- Simulateur ------------------------------
def page_simulateur():
    bandeau("Simulateur de risque",
            "Renseignez le dossier d'un demandeur : le modèle estime sa probabilité de défaut en temps réel.")

    with st.form("dossier"):
        st.markdown("##### Profil du demandeur")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Âge", 18, 90, 35)
        statut = c2.selectbox("Statut professionnel", ["Salarié", "Indépendant", "Retraité", "Sans emploi"])
        revenu = c3.number_input("Revenu mensuel (kFCFA)", 0.0, 3000.0, 250.0, step=10.0, format="%.0f")
        anc = c1.number_input("Ancienneté bancaire (ans)", 0.0, 40.0, 5.0, step=0.5, format="%.1f")
        solde = c2.number_input("Solde moyen (kFCFA)", 0.0, 5000.0, 400.0, step=10.0, format="%.0f")
        mobile = c3.radio("Utilise le mobile banking ?", ["Oui", "Non"], horizontal=True)

        st.markdown("##### Historique et crédit demandé")
        d1, d2, d3 = st.columns(3)
        nbc = d1.number_input("Crédits antérieurs", 0, 10, 1)
        inc = d2.number_input("Incidents de paiement (12 mois)", 0, 10, 0)
        endet = d3.number_input("Taux d'endettement (0,35 = 35 %)", 0.0, 1.5, 0.30, step=0.01)
        montant = d1.number_input("Montant du crédit (kFCFA)", 100.0, 15000.0, 1500.0, step=50.0, format="%.0f")
        duree = d2.selectbox("Durée (mois)", [12, 24, 36, 48, 60], index=1)
        garantie = d3.radio("Crédit garanti ?", ["Oui", "Non"], horizontal=True)
        ok = st.form_submit_button("Calculer le risque", type="primary", width="stretch")

    if ok:
        nouveau = pd.DataFrame([{"id_client": "NOUVEAU", "age": age, "statut_pro": statut,
                                 "revenu_mensuel_kfcfa": revenu, "anciennete_banque_ans": anc,
                                 "solde_moyen_kfcfa": solde, "nb_credits_anterieurs": nbc,
                                 "incidents_paiement_12m": inc, "montant_credit_kfcfa": montant,
                                 "duree_credit_mois": duree, "taux_endettement": endet,
                                 "garantie": garantie, "mobile_banking": mobile, "defaut": 0}])
        Xn, _ = preparer(nouveau)
        Xn = Xn.reindex(columns=X_te.columns, fill_value=0)
        # Mémorisée : le verdict reste affiché et se met à jour quand on bouge le curseur du seuil
        st.session_state["proba_dossier"] = float(gb.predict_proba(Xn)[:, 1][0])
        st.session_state["dossier_saisi"] = nouveau

    if "proba_dossier" not in st.session_state:
        st.info("Renseignez le dossier puis cliquez sur **Calculer le risque**.")
        return
    p = st.session_state["proba_dossier"]

    if p >= seuil:
        couleur, teinte, verdict, texte = CORAL, "rouge", "Risque élevé", "Un examen approfondi par le comité est recommandé."
    elif p >= taux_global:
        couleur, teinte, verdict, texte = ORANGE, "orange", "Risque modéré", "Risque supérieur à la moyenne du portefeuille."
    else:
        couleur, teinte, verdict, texte = TEAL, "vert", "Risque faible", "Risque inférieur à la moyenne du portefeuille."

    titre_section("Résultat")
    bandeau("Probabilité de défaut estimée", texte,
            rangees=[[hexagone(pct(p), verdict, teinte=f"grand {teinte}")]], fixe=True)
    g1, g2 = st.columns([1.7, 1])
    with g1:
        borne = min(taux_global, seuil) * 100   # fin de la zone « faible »
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, domain=dict(x=[.05, .95], y=[0, 1]),
            number=dict(suffix=" %", valueformat=".1f", font=dict(family=POLICE_TITRE, size=46, color=NAVY)),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=GREY),
                bar=dict(color=couleur, thickness=.28),
                bgcolor="white", borderwidth=0,
                steps=[dict(range=[0, borne], color="#DDF0ED"),
                       dict(range=[borne, seuil * 100], color="#FDF1DC"),
                       dict(range=[seuil * 100, 100], color="#FBE3DA")],
                threshold=dict(line=dict(color=NAVY, width=3), thickness=.8, value=seuil * 100))))
        fig.update_layout(title="Position du dossier par rapport au seuil")
        graphique(fig, "Gradient Boosting entraîné sur les 1 600 dossiers d'apprentissage du TD1", 392)
    with g2:
        carte("Taux moyen du portefeuille", pct(taux_global))
        carte("Seuil de décision", pct0(seuil))
        carte("Profil", f"{dec(p / taux_global, 1)}× la moyenne" if taux_global else "—")
    st.caption("Estimation statistique indicative : elle complète, sans remplacer, le jugement du comité de crédit.")

    dossier = st.session_state["dossier_saisi"]
    demande = dossier.iloc[0]
    titre_section("Trois façons de décider")
    p_logi = float(logi.predict_proba(coder_dossiers(dossier))[0, 1])
    decisions = [("Règle du comité", bool(regle_comite(dossier)[0]), "Refus si endettement > 40 % ou au moins 2 incidents"),
                 ("Gradient Boosting", p >= seuil, f"Risque {pct(p)}, seuil {pct0(seuil)}"),
                 ("Régression logistique", p_logi >= SEUIL_LOGI, f"Risque {pct(p_logi)}, seuil {pct0(SEUIL_LOGI)}")]
    for col, (nom, refus, detail) in zip(st.columns(3), decisions):
        with col:
            carte(nom, "Refus" if refus else "Accord", detail, CORAL if refus else TEAL)

    titre_section("Pourquoi ce score ?")
    ref = bon_payeur_type()
    effets = expliquer(dossier, ref).sort_values()
    g, d = st.columns([1.9, 1])
    with g:
        fig = go.Figure(go.Bar(
            x=effets.values * 100, y=[nom_court(v) for v in effets.index], orientation="h", width=.55,
            marker=dict(color=[CORAL if v > 0 else TEAL for v in effets.values]),
            hovertemplate="<b>%{y}</b> : %{x:+.1f} points de risque<extra></extra>"))
        fig.add_vline(x=0, line_color=GREY, line_width=1)
        fig.update_layout(title="Points de risque dus à chaque variable", showlegend=False)
        graphique(fig, "Gradient Boosting ; comparaison au bon payeur type de l'apprentissage", 430)
    with d:
        message("Lecture", "Chaque caractéristique est remplacée, une par une, par celle d'un <b>bon payeur type</b> "
                           "(médiane ou cas le plus fréquent des clients qui ont remboursé). L'écart de risque mesure son poids. "
                           "Corail : elle aggrave le dossier. Sarcelle : elle le protège. "
                           "Ces effets ne s'additionnent pas exactement.", "")

    if p >= seuil:
        titre_section("Que changer pour obtenir le crédit ?")
        propositions = contre_propositions(dossier, seuil)
        if propositions.empty:
            message("Aucun montage ne suffit", "Réduire le montant, allonger la durée ou apporter une garantie ne fait pas passer "
                    "le risque sous le seuil : il vient du profil du demandeur, pas du montage du crédit.", "")
        for col, (i, o) in zip(st.columns(3), enumerate(propositions.to_dict("records"), start=1)):
            changements = []
            if o["montant_credit_kfcfa"] != demande["montant_credit_kfcfa"]:
                changements.append(f"montant ramené à <b>{milliers(o['montant_credit_kfcfa'])} kFCFA</b>")
            if o["duree_credit_mois"] != demande["duree_credit_mois"]:
                changements.append(f"durée portée à <b>{o['duree_credit_mois']} mois</b>")
            if o["garantie"] != demande["garantie"]:
                changements.append("<b>apport d'une garantie</b>")
            with col:
                message(f"Proposition {i}", f"{'<br>'.join(changements)}<br><br>"
                        f"Endettement {pct0(o['taux_endettement'])}, risque <b>{pct(o['p'])}</b>", "")
        st.caption("Hypothèse : le taux d'endettement varie comme la mensualité du crédit demandé (montant divisé par durée). "
                   "Les autres caractéristiques du client ne changent pas.")
        with st.expander("Projet de lettre au demandeur"):
            motifs = " ; ".join(motif(v, dossier, ref) for v in effets[::-1].index[:3] if effets[v] > .005) or "l'ensemble du profil"
            st.markdown(f"""Madame, Monsieur,

Après étude de votre demande de crédit de {milliers(demande['montant_credit_kfcfa'] * 1000)} FCFA sur {demande['duree_credit_mois']} mois, nous ne pouvons pas y donner une suite favorable en l'état. Le risque de non-remboursement est estimé à {pct(p)}, au-dessus du niveau de {pct0(seuil)} retenu par la banque. Les éléments qui ont le plus pesé sont : {motifs}.

Nous restons à votre disposition pour étudier un montage différent.""")


# ---------------------------------- Annexe : export -------------------------
def page_export():
    bandeau("Export des résultats",
            "Téléchargez les scores de risque et les indicateurs pour les intégrer à vos outils de décision.")

    scores = pd.DataFrame({
        "id_client": df_te[ID].values,
        "defaut_reel": y_te,
        "probabilite_defaut": np.round(proba_gb, 4),
        "alerte_au_seuil": (proba_gb >= seuil).astype(int),
        "niveau_risque": np.select([proba_gb >= seuil, proba_gb >= taux_global],
                                   ["Élevé", "Modéré"], default="Faible"),
    }).sort_values("probabilite_defaut", ascending=False)

    gardes = ["Exactitude", "Précision", "Rappel", "F1", "AUC-ROC", "AUC-PR", "Coût moyen", "Part de refus"]
    indic = pd.DataFrame([{k: v for k, v in m.items() if k in gardes}])
    indic.insert(0, "seuil", seuil)

    titre_section(f"Synthèse au seuil {dec(seuil)}")
    eleve = scores["niveau_risque"] == "Élevé"
    c1, c2, c3 = st.columns(3)
    with c1:
        carte("Dossiers scorés", milliers(len(scores)), "Jeu de test")
    with c2:
        carte("Dossiers à risque élevé", f"{eleve.sum()}", f"Probabilité d'au moins {dec(seuil)}", CORAL)
    with c3:
        carte("Défauts réels parmi eux", f"{int(scores.loc[eleve, 'defaut_reel'].sum())}",
              "Validation a posteriori", TEAL)

    titre_section("Télécharger")
    d1, d2 = st.columns(2)
    d1.download_button("Scores de risque (CSV)",
                       scores.to_csv(index=False).encode("utf-8-sig"),
                       file_name="scores_risque_credit.csv", mime="text/csv",
                       width="stretch", type="primary")
    d2.download_button("Indicateurs du modèle (CSV)",
                       indic.round(4).to_csv(index=False).encode("utf-8-sig"),
                       file_name="indicateurs_modele.csv", mime="text/csv",
                       width="stretch")

    titre_section("Les 20 dossiers les plus risqués")
    haut = scores.head(20)
    tableau(pd.DataFrame({
        "Client": haut["id_client"],
        "Probabilité de défaut": [barre(v) for v in haut["probabilite_defaut"]],
        "Niveau de risque": haut["niveau_risque"],
        "Alerte au seuil": haut["alerte_au_seuil"].map({1: "Oui", 0: "Non"}),
        "Défaut réel": haut["defaut_reel"].map({1: "Oui", 0: "Non"}),
    }))
    source(SOURCE_TEST)


# =============================================================================
# 7. NAVIGATION (menu horizontal) ET PIED DE PAGE
# =============================================================================
page = st.navigation({
    "": [st.Page(page_accueil, title="Accueil", url_path="accueil", default=True),
         st.Page(page_donnees, title="Données", url_path="donnees"),
         st.Page(page_comprendre, title="Comprendre", url_path="comprendre"),
         st.Page(page_modele, title="Modèle", url_path="modele"),
         st.Page(page_simulateur, title="Simulateur", url_path="simulateur")],
    "Annexes": [st.Page(page_types, title="Types d'apprentissage", url_path="types-apprentissage"),
                st.Page(page_export, title="Export", url_path="export")],
}, position="top")

# En changeant d'onglet, on oublie le dernier dossier simulé (le formulaire est remis à zéro)
if st.session_state.get("page_courante") != page.title:
    st.session_state["page_courante"] = page.title
    st.session_state.pop("proba_dossier", None)
    st.session_state.pop("dossier_saisi", None)

if page.url_path in ("types-apprentissage", "export"):   # l'entrée « Annexes » est marquée comme active
    st.html('<style>[data-testid="stTopNavSection"] { background: #14213D; } '
            '[data-testid="stTopNavSection"] span, [data-testid="stTopNavSection"] svg { color: #FFFFFF; }</style>')

page.run()
html(f'<div class="pied">ISSEA – ISE 2 – Machine learning – 2026-2027 · {AUTEURS}</div>')
