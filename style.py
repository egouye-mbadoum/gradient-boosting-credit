"""Mise en page : feuille de style, gabarit des graphiques et petits blocs HTML."""

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

# Palette : un bleu, un orange d'accent, des gris
TEXTE = "#13233a"
PAGE = "#f5f7fa"
PAPIER = "#ffffff"
MARINE = "#14365d"
ENCRE = "#1f5fa8"     # bleu : gradient boosting, série principale
BRIQUE = "#e8752a"    # orange : alerte, régression logistique, refus
ARDOISE = "#8fb3dd"   # bleu clair
VERT = "#2e8b6e"      # accord
AMBRE = "#9aa6b5"     # gris bleuté : séries secondaires
VIOLET = MARINE
GRIS = "#6b7a8c"
FILET = "#e3e8ef"

RISQUE = [[0, "#eef4fb"], [0.3, "#f9dcc4"], [0.6, "#f0a36b"], [1, "#b5501a"]]

POLICE = "'Plus Jakarta Sans', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
OMBRE = "0 1px 2px rgba(19,35,58,.06), 0 6px 18px -10px rgba(19,35,58,.18)"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html {{ scroll-behavior: smooth; }}
html, body, [class*="css"], .stMarkdown, p, li, label, input, textarea, select, button {{ font-family: {POLICE}; }}
.stApp {{ background: {PAGE}; color: {TEXTE}; }}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stSidebarCollapsedControl"],
section[data-testid="stSidebar"] {{ display: none !important; }}
.block-container {{ padding: 4.6rem 3rem 2rem; max-width: 1360px; }}
@media (max-width: 900px) {{ .block-container {{ padding: 4.2rem 1rem 1.5rem; }} }}
[data-testid="stMainBlockContainer"] {{ animation: apparition .35s ease-out both; }}
iframe[height="0"] {{ display: block; }}
[data-testid="stElementContainer"]:has(iframe[height="0"]) {{ display: none; }}
@keyframes apparition {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}

/* Menu du haut */
header[data-testid="stHeader"] {{ background: rgba(255,255,255,.92); backdrop-filter: blur(8px);
  border-bottom: 1px solid {FILET}; height: 3.6rem; }}
header[data-testid="stHeader"] a, header[data-testid="stHeader"] button {{ font-weight: 600; color: {TEXTE}; border-radius: 8px; transition: background .15s, color .15s; }}
header[data-testid="stHeader"] a:hover, header[data-testid="stHeader"] button:hover {{ background: #eef4fb; color: {ENCRE}; }}

h1, h2, h3, h4 {{ font-family: {POLICE}; color: {MARINE}; font-weight: 800; letter-spacing: -0.02em; }}
h2 {{ font-size: 1.4rem; margin-top: 1.8rem; padding-bottom: .4rem; border-bottom: 2px solid {FILET}; }}
h3 {{ font-size: 1.1rem; }}
p, li {{ font-size: 1rem; line-height: 1.65; }}

/* Bandeau de page */
.bandeau {{ background: linear-gradient(115deg, {MARINE} 0%, {ENCRE} 100%); color: #fff; border-radius: 16px;
  padding: 1.5rem 1.8rem 1.4rem; margin-bottom: 1.4rem; box-shadow: {OMBRE}; }}
.bandeau .sur {{ text-transform: uppercase; letter-spacing: .14em; font-size: .75rem; font-weight: 700; color: #f4b384; }}
.bandeau .titre {{ font-size: 2rem; font-weight: 800; line-height: 1.15; margin: .35rem 0 .3rem; letter-spacing: -0.02em; }}
.bandeau .sous {{ opacity: .88; font-size: 1rem; }}

/* Chiffres clés */
.chiffres {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .8rem; margin: .6rem 0 1.3rem; }}
.chiffres > div {{ background: #fff; border-radius: 14px; padding: .9rem 1.05rem; box-shadow: {OMBRE}; border-top: 3px solid {ENCRE}; }}
.chiffres > div:nth-child(2n) {{ border-top-color: {BRIQUE}; }}
.chiffres .v {{ font-size: 1.7rem; font-weight: 800; color: {MARINE}; letter-spacing: -0.02em; }}
.chiffres .l {{ font-size: .83rem; color: {GRIS}; line-height: 1.35; margin-top: .15rem; }}

/* Encadrés */
.marge {{ background: #eef4fb; border-left: 4px solid {ENCRE}; border-radius: 10px; padding: .8rem 1rem;
  margin: .9rem 0 1.1rem; color: #22384f; font-size: .97rem; }}
.marge b {{ color: {ENCRE}; text-transform: uppercase; font-size: .78rem; letter-spacing: .08em; margin-right: .2rem; }}
.verdict {{ background: #fff; border-radius: 14px; padding: 1rem 1.2rem; margin: .6rem 0; border-top: 4px solid {ENCRE}; box-shadow: {OMBRE}; }}
.verdict .t {{ text-transform: uppercase; letter-spacing: .1em; color: {GRIS}; font-size: .75rem; font-weight: 700; }}
.verdict .d {{ font-size: 1.5rem; font-weight: 800; margin: .15rem 0 .2rem; }}
.verdict .d.refus {{ color: {BRIQUE}; }}
.verdict .d.accord {{ color: {VERT}; }}
.verdict.v-refus {{ border-top-color: {BRIQUE}; }}
.verdict.v-accord {{ border-top-color: {VERT}; }}
.verdict.lettre {{ border-top-color: {MARINE}; }}
.verdict.prop {{ border-top-color: {VERT}; }}

/* Tableaux */
table.sobre {{ border-collapse: separate; border-spacing: 0; width: 100%; font-size: .93rem; margin: .4rem 0 1.2rem;
  background: #fff; border-radius: 14px; overflow: hidden; box-shadow: {OMBRE}; border: none !important; }}
table.sobre th {{ text-align: left; font-weight: 700; color: #fff; background: {MARINE}; padding: .6rem .75rem; border: none !important; }}
table.sobre td {{ padding: .5rem .75rem; border: none !important; border-bottom: 1px solid #edf1f6 !important; }}
table.sobre tbody tr:nth-child(even) td {{ background: #f8fafc; }}
table.sobre tbody tr:hover td {{ background: #eef4fb; }}
table.sobre td.n, table.sobre th.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.sobre tr.fort td {{ font-weight: 700; color: {MARINE}; background: #e3eefa !important; }}

/* Graphiques et composants */
[data-testid="stPlotlyChart"] {{ background: #fff; border-radius: 14px; padding: .6rem .6rem .2rem; box-shadow: {OMBRE}; }}
[data-testid="stForm"] {{ background: #fff; border-radius: 14px; border: none; box-shadow: {OMBRE}; }}
div[data-testid="stTabs"] button p {{ font-weight: 600; font-size: 1rem; }}
div[data-testid="stTabs"] button[aria-selected="true"] p {{ color: {ENCRE}; }}
.stButton > button, [data-testid="stFormSubmitButton"] > button {{ border-radius: 10px; border: none;
  background: {ENCRE}; color: #fff; font-weight: 700; padding: .5rem 1.3rem; transition: background .15s; }}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {{ background: {MARINE}; color: #fff; }}

.pied {{ margin-top: 3rem; padding: 1rem 0; border-top: 1px solid {FILET}; font-size: .85rem; color: {GRIS}; }}
</style>
"""


BLOQUER_TRADUCTION = """
<script>
  const doc = window.parent.document;
  const racine = doc.documentElement;
  racine.setAttribute("lang", "fr");
  racine.setAttribute("translate", "no");
  racine.classList.add("notranslate");
  if (!doc.querySelector('meta[name="google"]')) {
    const m = doc.createElement("meta");
    m.name = "google";
    m.content = "notranslate";
    doc.head.appendChild(m);
  }
</script>
"""


def appliquer():
    # La page est déjà en français : la traduction automatique du navigateur
    # modifie le DOM et casse l'affichage (erreur « removeChild »).
    components.html(BLOQUER_TRADUCTION, height=0)
    st.markdown(CSS, unsafe_allow_html=True)
    gabarit = go.layout.Template()
    gabarit.layout = go.Layout(
        font=dict(family=POLICE, color=TEXTE, size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        colorway=[ENCRE, BRIQUE, ARDOISE, AMBRE, MARINE],
        xaxis=dict(showline=False, ticks="", showgrid=True, gridcolor="#eef2f7", zeroline=False),
        yaxis=dict(showline=False, ticks="", gridcolor="#eef2f7", zeroline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.1, x=0),
        margin=dict(l=60, r=20, t=40, b=50),
        separators=", ",
        hoverlabel=dict(font_family=POLICE, bgcolor="white", bordercolor=ENCRE),
        title=dict(font=dict(size=15, color=TEXTE)),
    )
    pio.templates["couleurs"] = gabarit
    pio.templates.default = "couleurs"


def bandeau(sur, titre, sous=""):
    st.markdown(
        f'<div class="bandeau"><div class="sur">{sur}</div>'
        f'<div class="titre">{titre}</div><div class="sous">{sous}</div></div>',
        unsafe_allow_html=True,
    )


def chiffres(elements):
    cases = "".join(f'<div><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in elements)
    st.markdown(f'<div class="chiffres">{cases}</div>', unsafe_allow_html=True)


def marge(texte, titre=None):
    tete = f"<b>{titre}</b> " if titre else ""
    st.markdown(f'<div class="marge">{tete}{texte}</div>', unsafe_allow_html=True)


def tableau(df, numeriques=(), formats=None, fort=None):
    """Tableau HTML coloré."""
    formats = formats or {}
    tete = "".join(f'<th class="{"n" if c in numeriques else ""}">{c}</th>' for c in df.columns)
    lignes = []
    for idx, ligne in df.iterrows():
        cellules = []
        for c in df.columns:
            v = ligne[c]
            if c in formats and v == v and v is not None and v != "":
                v = formats[c](v)
            cellules.append(f'<td class="{"n" if c in numeriques else ""}">{v}</td>')
        classe = ' class="fort"' if fort is not None and idx == fort else ""
        lignes.append(f"<tr{classe}>{''.join(cellules)}</tr>")
    st.markdown(
        f'<table class="sobre"><thead><tr>{tete}</tr></thead><tbody>{"".join(lignes)}</tbody></table>',
        unsafe_allow_html=True,
    )


def nombre(x, d=1):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def pct(x, d=1):
    return nombre(100 * x, d) + " %"
