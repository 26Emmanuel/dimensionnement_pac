"""
Interface web (Dash) : dimensionnement pile à combustible + batterie d'un bateau.

Le module ne contient aucun modèle : les fonctions de calcul sont passées à lancer() (voir main.py).

    pip install "dash>=4" pandas plotly

Cinq étapes (bouton en haut à droite : étape suivante ; les étapes faites restent cliquables) :
  1. bateau type, paramètres, profil de vitesse (.csv : t [s], v [m/s])  -> simulation_puissance
  2. méthode de la pile ; la courbe de la pile se met à jour             -> methodes_pile, besoins_pile
  3. choix de la pile sur un graphique                                    -> evaluer_pile
  4. choix de la batterie sur un graphique                                -> simulation_batterie, evaluer_batterie
  5. bilan : pile, batterie, masse de l'ensemble, courbes du cycle        -> resume

Signatures attendues (t [s], V [m/s], puissances en W, tableaux numpy de même taille) :
  simulation_puissance(p, t, V)        -> P(t) demandée au bus ; p : valeurs des champs de l'étape 1
                                          et valeurs sans champ du bateau type (ex. appendages)
  methodes_pile = {nom: f}             f(t, P, ...) -> P_pile(t) vue du bus (tableau ou constante)
  besoins_pile(t, P, P_pile)           -> {besoin: valeur}
  evaluer_pile(pile, besoins)          -> {colonne: valeur} du pack ; pile : une ligne du catalogue
  simulation_batterie(t, P, P_pile, pile, ...)
                                       -> (besoins_bat, P_pile, P_bat, E) ; P_bat > 0 en décharge,
                                          E [kWh] : énergie déchargée cumulée
  evaluer_batterie(bat, besoins_bat)   -> {colonne: valeur} du pack
  resume(r, pile, bat)                 -> texte du bilan ; r : dictionnaire de tous les résultats
evaluer_pile, evaluer_batterie et resume sont facultatifs. « ... » : les arguments à valeur par défaut
numérique (ex. fenetre=60) deviennent des champs ; la docstring de la fonction s'affiche au-dessus.

Graphiques des étapes 3 et 4 : chaque pile (batterie) du catalogue est placée aux valeurs de son
pack, calculées par evaluer_pile (evaluer_batterie). L'étoile est placée aux besoins calculés :
une colonne d'evaluer_* qui porte le nom d'un besoin (ex. « P max [kW] ») donne la coordonnée de
l'étoile sur cet axe. Par défaut, les axes sont les deux premières colonnes de ce type.
La première colonne d'evaluer_* dont le nom contient « masse » est la masse du pack.
"""
import base64
import inspect
import io
import socket
import threading
import traceback
import webbrowser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from plotly.subplots import make_subplots

# Colonnes des catalogues affichées dans la fiche de l'élément choisi : colonne du CSV -> titre
COLONNES_PILES = {"modele": "Modèle", "constructeur": "Constructeur", "puissance_nom_kW": "P nom [kW]",
                  "puissance_min_kW": "P min [kW]", "rendement_pct": "η [%]", "masse_kg": "Masse [kg]",
                  "volume_L": "Volume [L]"}
COLONNES_BATTERIES = {"modele": "Modèle", "constructeur": "Constructeur", "chimie": "Chimie",
                      "capacite_Ah": "Q [Ah]", "tension_nom_V": "U [V]", "masse_kg": "Masse [kg]",
                      "C_dech": "C déch", "C_ch": "C ch"}


def lancer(parametres, simulation_puissance, methodes_pile, besoins_pile, simulation_batterie,
           piles="piles.csv", batteries="batteries.csv", evaluer_pile=None, evaluer_batterie=None,
           resume=None, bateaux=None, categories=None, colonnes_piles=COLONNES_PILES,
           colonnes_batteries=COLONNES_BATTERIES, profil=None, pas=1.0, port=8060):
    """Ouvre l'interface dans le navigateur, sur le premier port libre à partir de port.

    parametres : {groupe: {clé: (libellé, défaut)}}, champs de l'étape 1 (int si le défaut est entier, sinon float)
    bateaux : {nom: {clé: valeur}} ; categories : {nom: catégorie}, qui choisit le schéma (clés de SCHEMAS)
    piles, batteries : catalogues (chemin d'un CSV ou DataFrame) ; colonnes_* : {colonne: titre} de la fiche
    profil : CSV de vitesse chargé au démarrage ; pas : pas de rééchantillonnage du profil [s]
    """
    app = App(SimpleNamespace(**locals())).app
    while socket.socket().connect_ex(("127.0.0.1", port)) == 0:
        port += 1
    print(f"Interface : http://127.0.0.1:{port}/  (Ctrl+C pour arrêter)")
    threading.Timer(1.0, webbrowser.open, [f"http://127.0.0.1:{port}/"]).start()
    app.run(port=port)


# ── Outils ────────────────────────────────────────────────────────────────────────────────────────
def options(f):
    """Arguments de f à valeur par défaut numérique : {nom: (libellé, défaut)}, saisis dans l'interface."""
    return {q.name: (q.name, q.default) for q in inspect.signature(f).parameters.values()
            if isinstance(q.default, (int, float)) and not isinstance(q.default, bool)}


def lire_profil(source, pas):
    """CSV à deux colonnes t [s], v [m/s] ; en-tête facultatif, séparateur , ; ou tabulation.
    Renvoie t, V rééchantillonnés au pas donné (interpolation linéaire)."""
    df = pd.read_csv(source, sep=None, engine="python", header=None, dtype=str)
    df = df.iloc[:, :2].apply(lambda c: pd.to_numeric(c.str.strip().str.replace(",", "."), errors="coerce"))
    df = df.dropna()   # retire l'en-tête et les lignes illisibles
    if df.shape[1] < 2 or len(df) < 2:
        raise ValueError("Le fichier doit contenir deux colonnes numériques : t [s] et v [m/s].")
    t, V = df.to_numpy(float).T
    if np.any(np.diff(t) <= 0):
        raise ValueError("Les temps t doivent être strictement croissants.")
    t_u = np.arange(t[0], t[-1], pas)
    return t_u, np.interp(t_u, t, V)


def fmt(v):
    """Affichage : 1 234 ; 12,3 ; 0,045 ; — si absent."""
    if isinstance(v, str):
        return v
    if pd.isna(v):
        return "—"
    v = 0.0 if abs(v) < 1e-9 else v
    return f"{v:,.0f}".replace(",", "\xa0") if abs(v) >= 1000 else f"{v:.3g}".replace(".", ",")


def texte(v):
    """Valeur écrite dans un champ : 213.84 plutôt que 213.84000000000003."""
    return f"{v:.10g}" if isinstance(v, float) else str(v)


def nombre(s):
    """'1,5' ou '1 234.5' -> float ; vide ou illisible -> None."""
    try:
        return float("".join(str(s).split()).replace(",", "."))
    except ValueError:
        return None


def decrire(v):
    """Valeur du bateau type sans champ, en texte (appendice : nom et surface)."""
    if isinstance(v, (list, tuple)):
        return ", ".join(map(decrire, v)) or "aucun"
    return f"{v.name} {fmt(v.area)} m²" if hasattr(v, "area") else fmt(v) if isinstance(v, (int, float)) else str(v)


def doc(f):
    return [html.P(inspect.getdoc(f), className="aide")] if inspect.getdoc(f) else []


def sec(titre, classe=""):
    return html.Div(titre, className=f"sec {classe}")


def tuiles(d):
    return html.Div([html.Div([html.Small(k), html.B(fmt(v))], className="spec") for k, v in d.items()],
                    className="specs")


def bandeau(e):
    traceback.print_exc()
    return html.Div(f"{type(e).__name__} : {e}  (détail dans la console)", className="erreur")


def style(fig, **kw):
    """Mise en page commune à tous les graphiques."""
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="'Plus Jakarta Sans', 'Segoe UI', sans-serif", color="#5b6478", size=12.5),
                      margin=dict(l=8, r=12, t=8, b=8), separators=",\xa0", hoverlabel=dict(bgcolor="white"),
                      colorway=["#0e91aa", "#2f6fe0", "#18884f", "#7c3aed", "#f4895a"],
                      legend=dict(orientation="h", x=0, y=1, yanchor="bottom"), **kw)
    fig.update_xaxes(gridcolor="#e9eef3", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#e9eef3", zeroline=False, automargin=True)
    return fig


def courbes(t, panneaux):
    """panneaux : [(ordonnée, [(y, légende), ...]), ...], tracés en fonction de t."""
    fig = make_subplots(rows=len(panneaux), cols=1, shared_xaxes=True, vertical_spacing=0.08)
    for i, (ylabel, series) in enumerate(panneaux, 1):
        for y, legende in series:
            fig.add_scatter(x=t / 60, y=y, name=legende, mode="lines", row=i, col=1)
        fig.update_yaxes(title_text=ylabel, row=i, col=1)
    fig.update_xaxes(title_text="t [min]", row=len(panneaux), col=1)
    return style(fig, hovermode="x unified")


def graphe(fig, hauteur, **kw):
    return dcc.Graph(figure=fig, style={"height": hauteur}, config={"displaylogo": False}, **kw)


# ── Schémas des bateaux, par catégorie (profil 240 × 96, flottaison à y = 58) ─────────────────────
_CONTENEURS = "".join(
    f"<rect x='{50 + c * 11.3:.1f}' y='{36 - r * 7}' width='10.3' height='6.2' rx='.8' "
    f"fill='{['#2bb3c0', '#f3d9a4', '#ef5d6b', '#9be7d8', '#1d6fa5', '#3b3fb0'][(c * 7 + r * 3) % 6]}'/>"
    for r in range(4) for c in range(14))
SCHEMAS = {
    "Cargo de Holtrop": """
      <path d='M12 42 L212 42 L226 37 L215 60 C224 61 226 71 213 73 L44 75 C30 75 22 69 18 61 L12 50 Z' fill='url(#coque)'/>
      <path d='M22 42 V19 H48 V42 Z' fill='url(#super)'/><rect x='29' y='10' width='9' height='10' rx='1.5' fill='#ef5d6b'/>
      <g fill='#fff' opacity='.75'><rect x='60' y='36' width='30' height='6' rx='1'/><rect x='96' y='36' width='30' height='6' rx='1'/>
      <rect x='132' y='36' width='30' height='6' rx='1'/><rect x='168' y='36' width='30' height='6' rx='1'/></g>
      <path d='M93 36 V18 L110 26 M165 36 V18 L182 26' stroke='#fff' stroke-width='1.4' fill='none' opacity='.8'/>""",
    "Ferry": """
      <path d='M26 54 L206 54 Q216 53 222 46 L213 63 Q203 70 182 70 L50 70 Q34 70 30 63 Z' fill='url(#coque)'/>
      <path d='M56 54 V35 Q58 30 65 30 H168 Q182 30 192 40 L200 54 Z' fill='url(#super)'/>
      <g fill='#1d6fa5' opacity='.75'><rect x='66' y='36' width='16' height='11' rx='2'/><rect x='88' y='36' width='16' height='11' rx='2'/>
      <rect x='110' y='36' width='16' height='11' rx='2'/><rect x='132' y='36' width='16' height='11' rx='2'/><path d='M154 36 H172 L184 47 H154 Z'/></g>
      <path d='M62 27 H170' stroke='#2bb3c0' stroke-width='3' stroke-linecap='round'/>
      <path d='M70 27 V24 M90 27 V24 M110 27 V24 M130 27 V24 M150 27 V24' stroke='#f3d9a4' stroke-width='1.5'/>""",
    "Péniche Freycinet": """
      <path d='M6 50 H224 L232 54 L226 66 H12 L6 60 Z' fill='url(#coque)'/>
      <path d='M14 50 V33 H38 V50 Z' fill='url(#super)'/><rect x='18' y='37' width='16' height='6' rx='1' fill='#1d6fa5' opacity='.7'/>
      <path d='M46 50 V43 H220 V50' fill='#f3d9a4' opacity='.85'/>
      <path d='M70 43 V50 M100 43 V50 M130 43 V50 M160 43 V50 M190 43 V50' stroke='#0b1433' opacity='.35'/>""",
    "Chalutier": """
      <path d='M18 46 L150 47 L208 33 L216 33 L204 63 Q196 72 170 72 L46 72 Q30 72 24 64 Z' fill='url(#coque)'/>
      <path d='M136 47 V24 H174 V44 Z' fill='url(#super)'/><rect x='141' y='28' width='28' height='7' rx='1.5' fill='#1d6fa5' opacity='.75'/>
      <path d='M24 46 V16 M24 16 H52 V46 M155 24 V8' stroke='#fff' stroke-width='2' fill='none' opacity='.85'/>
      <path d='M52 16 L96 44' stroke='#f3d9a4' opacity='.7'/>""",
    "Remorqueur": """
      <path d='M40 46 L190 46 L206 39 L198 66 Q190 74 160 74 L66 74 Q48 74 44 64 Z' fill='url(#coque)'/>
      <path d='M40 46 H200' stroke='#0b1433' stroke-width='4' opacity='.5' stroke-linecap='round'/>
      <path d='M104 46 V30 H152 V46 Z' fill='url(#super)'/><path d='M112 30 V16 H146 V30 Z' fill='url(#super)'/>
      <rect x='116' y='19' width='26' height='6' rx='1.5' fill='#1d6fa5' opacity='.8'/>
      <path d='M129 16 V4' stroke='#fff' stroke-width='2'/><rect x='62' y='36' width='10' height='10' rx='2' fill='#ef5d6b'/>""",
    "Frégate": """
      <path d='M10 44 L214 44 L231 39 L221 60 Q215 66 200 66 L40 66 Q22 66 16 60 L10 52 Z' fill='url(#coque)'/>
      <ellipse cx='196' cy='68' rx='11' ry='4.5' fill='#3b3fb0'/>
      <path d='M66 44 L74 25 H140 L150 44 Z' fill='url(#super)'/><path d='M98 25 L101 12 H112 L114 25 Z' fill='url(#super)'/>
      <path d='M106 12 V2' stroke='#fff' stroke-width='1.8'/>
      <path d='M170 44 V39 H182 V44 Z M182 40.5 H200' fill='#fff' stroke='#fff' stroke-width='1.6'/>""",
    "Porte-conteneurs": """
      <path d='M10 44 L212 44 L227 39 L217 61 C226 62 228 72 215 74 L40 76 C24 76 16 68 14 60 Z' fill='url(#coque)'/>
      <path d='M20 44 V8 H40 V44 Z' fill='url(#super)'/>""" + _CONTENEURS,
    "Pétrolier": """
      <path d='M10 40 H212 L225 38 L216 62 C225 63 227 73 214 75 H38 C22 75 16 67 14 58 Z' fill='url(#coque)'/>
      <path d='M18 40 V14 H42 V40 Z' fill='url(#super)'/><rect x='24' y='5' width='10' height='10' rx='1.5' fill='#ef5d6b'/>
      <path d='M50 37 H206' stroke='#f3d9a4' stroke-width='2.2'/><path d='M120 37 V30 H132 V37' stroke='#fff' stroke-width='1.6' fill='none'/>""",
}
_DEGRADES = """<defs>
  <linearGradient id='coque' x2='0' y2='1'><stop offset='0' stop-color='#f3d9a4'/><stop offset='.38' stop-color='#2bb3c0'/>
    <stop offset='.62' stop-color='#1d6fa5'/><stop offset='1' stop-color='#3b3fb0'/></linearGradient>
  <linearGradient id='super' x2='0' y2='1'><stop offset='0' stop-color='#fff'/><stop offset='1' stop-color='#bfe3ea'/></linearGradient>
  <linearGradient id='mer' x2='0' y2='1'><stop offset='0' stop-color='#9be7d8' stop-opacity='.35'/>
    <stop offset='1' stop-color='#1d6fa5' stop-opacity='0'/></linearGradient></defs>"""


def schema(categorie):
    """Profil du bateau en image SVG (data URI) ; catégorie inconnue : cargo."""
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 240 96'>{_DEGRADES}"
           f"<rect y='58' width='240' height='38' fill='url(#mer)'/>{SCHEMAS.get(categorie, SCHEMAS['Cargo de Holtrop'])}"
           f"<path d='M0 58 H240' stroke='#fff' stroke-opacity='.55' stroke-dasharray='3 3'/></svg>")
    return "data:image/svg+xml;charset=utf-8," + quote(" ".join(svg.split()))


# ── Application ───────────────────────────────────────────────────────────────────────────────────
ETAPES = [  # (thème, titre, mot coloré, sous-titre, bouton vers l'étape suivante)
    ("mer", "Bateau et ", "profil", "Choisissez un bateau type, ajustez ses paramètres et chargez un profil de "
     "vitesse.", "Lancer la simulation"),
    ("violet", "Puissance ", "demandée", "Choisissez la méthode de dimensionnement : la courbe et le besoin de la "
     "pile se mettent à jour.", "Choisir la pile"),
    ("bleu", "Choix de la ", "pile", "Chaque point est un pack de piles du catalogue, l'étoile est le besoin. "
     "Restreignez la liste avec les filtres, puis cliquez sur un point.", "Valider cette pile"),
    ("vert", "Choix de la ", "batterie", "Chaque point est un pack de batteries du catalogue, l'étoile est le besoin. "
     "Restreignez la liste avec les filtres, puis cliquez sur un point.", "Valider cette batterie"),
    ("ambre", "", "Bilan", "Pile et batterie retenues, et leur fonctionnement sur le cycle.", None),
]
CHAMP = {"t": "champ", "k": ALL}   # tous les champs de la page affichée


def champ(k):
    return {"t": "champ", "k": k}


class App:
    def __init__(self, c):
        self.c = c               # arguments de lancer()
        self.saisie = {}         # valeurs des champs, gardées d'une page à l'autre
        self.r = {}              # résultats transmis d'une page à l'autre
        self.etape = self.faite = 1
        self.champs = {k: v for groupe in c.parametres.values() for k, v in groupe.items()}
        self.cat = {s: (x if isinstance(x, pd.DataFrame) else pd.read_csv(x)).reset_index(drop=True)
                    for s, x in (("pile", c.piles), ("bat", c.batteries))}
        for df in self.cat.values():
            for col in ("modele", "constructeur"):
                df[col] = df[col].fillna("").astype(str) if col in df else ""
        self.choix = {  # (mot, couleur des points, couleur de l'étoile, colonnes de la fiche)
            "pile": ("pile", "#5b8def", "#1d4ed8", c.colonnes_piles),
            "bat": ("batterie", "#1fb99a", "#15803d", c.colonnes_batteries)}
        if c.profil:
            self.charger_profil(c.profil, Path(c.profil).name)
        self.app = Dash(__name__, title="Dimensionnement pile + batterie", update_title=None,
                        suppress_callback_exceptions=True)
        self.app.index_string = INDEX
        onglets = [html.Button([html.Span(i, className="num"), debut, html.Span(mot, className=f"mot mot-{th}")],
                               id=f"onglet-{i}", className="onglet") for i, (th, debut, mot, *_) in enumerate(ETAPES, 1)]
        self.app.layout = html.Div(id="app", className="app", children=html.Div(className="contenu", children=[
            html.Header([html.Div([html.Nav(onglets, className="nav"),
                                   html.Button(id="suivant", className="btn primaire")], className="entete"),
                         html.P(id="sous-titre"), html.Div(id="erreur")]),
            html.Div(id="page")]))
        self.callbacks()

    # ── briques communes ──────────────────────────────────────────────────────────────────────────
    def noter(self, valeurs, ids):
        self.saisie.update({i["k"]: v for i, v in zip(ids, valeurs)})

    def grille(self, params, prefixe=""):
        """Lignes libellé + champ."""
        return [html.Div([html.Label(lib), dcc.Input(
            id=champ(prefixe + k), value=self.saisie.get(prefixe + k, texte(defaut)), type="text",
            inputMode="decimal", autoComplete="off", className="inp")], className="champ")
            for k, (lib, defaut) in params.items()]

    def lire(self, params, prefixe=""):
        """Valeurs des champs, au type de leur valeur par défaut (int ou float)."""
        valeurs = {}
        for k, (lib, defaut) in params.items():
            x = nombre(s := self.saisie.get(prefixe + k, texte(defaut)))
            if x is None:
                raise ValueError(f"Valeur illisible pour « {lib} » : « {s} »")
            valeurs[k] = int(x) if isinstance(defaut, int) else x
        return valeurs

    def evaluer(self, s, f, besoins):
        """Catalogue + colonnes du pack calculées par f(ligne, besoins) ; ligne en erreur : vide."""
        erreurs = []

        def calcul(ligne):
            try:
                return pd.Series(f(ligne, besoins), dtype=object)
            except Exception as e:
                erreurs.append(f"{ligne.get('modele', ligne.name)} : {type(e).__name__} {e}")
                return pd.Series(dtype=object)
        calc = self.cat[s].apply(calcul, axis=1).infer_objects() if f else pd.DataFrame(index=self.cat[s].index)
        if erreurs:
            print(f"{f.__name__} : {len(erreurs)} ligne(s) sans résultat\n  " + "\n  ".join(erreurs))
        self.r[f"df_{s}"], self.r[f"cols_{s}"] = self.cat[s].join(calc), list(calc.columns)

    def choisi(self, s):
        df, i = self.r[f"df_{s}"], self.r.get(f"sel_{s}")
        if i not in df.index:
            raise ValueError(f"Choisissez d'abord une {self.choix[s][0]} : cliquez sur un point du graphique.")
        return df.loc[i]

    def col_masse(self, s):
        return next((c for c in self.r[f"cols_{s}"] if "masse" in c.lower()), None)

    def masse(self, s, ligne):
        return ligne[c] if (c := self.col_masse(s)) else np.nan

    # ── navigation et callbacks ───────────────────────────────────────────────────────────────────
    def callbacks(self):
        app, n = self.app, range(1, len(ETAPES) + 1)

        @app.callback(Output("page", "children"), Output("app", "className"), Output("sous-titre", "children"),
                      Output("suivant", "children"), Output("suivant", "className"), Output("erreur", "children"),
                      *[Output(f"onglet-{i}", "className") for i in n],
                      Input("suivant", "n_clicks"), *[Input(f"onglet-{i}", "n_clicks") for i in n],
                      State(CHAMP, "value"), State(CHAMP, "id"))
        def naviguer(*args):
            self.noter(*args[-2:])
            t, etape = ctx.triggered_id, self.etape
            try:
                if t == "suivant":   # calcul de l'étape affichée -> étape suivante
                    etape = [self.lancer1, self.lancer2, self.lancer3, self.lancer4][etape - 1]()
                elif t and int(t[-1]) <= self.faite:
                    etape = int(t[-1])
                page = [self.page1, self.page2, self.page3, self.page4, self.page5][etape - 1]()
            except Exception as e:   # bandeau d'erreur, détail dans la console
                return (no_update,) * 5 + (bandeau(e),) + (no_update,) * len(n)
            self.etape, self.faite = etape, etape if t == "suivant" else self.faite
            th, *_, sous_titre, bouton = ETAPES[etape - 1]
            return (page, f"app theme-{th}", sous_titre, f"{bouton}  →", "btn primaire" + " cache" * (not bouton), None,
                    *["onglet actif" if i == etape else "onglet fait" if i <= self.faite else "onglet" for i in n])

        @app.callback(Output(CHAMP, "value"), Output({"t": "carte", "nom": ALL}, "className"),
                      Output("extras", "children"), Input({"t": "carte", "nom": ALL}, "n_clicks"),
                      prevent_initial_call=True)
        def choisir_bateau(_):
            if not ctx.triggered[0]["value"]:
                raise PreventUpdate
            self.appliquer_bateau(ctx.triggered_id["nom"])
            return ([self.saisie[o["id"]["k"]] for o in ctx.outputs_list[0]],
                    [self.classe_carte(o["id"]["nom"]) for o in ctx.outputs_list[1]], self.texte_extras())

        @app.callback(Output("profil-zone", "children"), Output("erreur", "children", allow_duplicate=True),
                      Input("upload", "contents"), State("upload", "filename"), prevent_initial_call=True)
        def televerser(contenu, nom):
            if not contenu:
                raise PreventUpdate
            try:
                self.charger_profil(io.StringIO(base64.b64decode(contenu.split(",")[1]).decode("utf-8", "replace")), nom)
            except Exception as e:
                return html.Div(f"{nom} : {e}", className="erreur"), None
            return self.vue_profil(), None

        @app.callback(Output("methode-zone", "children"), Input(champ("methode"), "value"), prevent_initial_call=True)
        def changer_methode(nom):
            return self.vue_methode(nom)

        @app.callback(Output("p2-graphe", "figure"), Output("p2-besoins", "children"),
                      Input(CHAMP, "value"), State(CHAMP, "id"), prevent_initial_call=True)
        def apercu(valeurs, ids):   # la méthode ou une option change : courbe et besoin de la pile
            self.noter(valeurs, ids)
            return self.apercu()

        @app.callback(Output("bat-besoins", "children"), Output("bat-maj", "data"),
                      Output("erreur", "children", allow_duplicate=True), Input("recalculer", "n_clicks"),
                      State(CHAMP, "value"), State(CHAMP, "id"), prevent_initial_call=True)
        def recalculer(clics, valeurs, ids):   # paramètres de la batterie modifiés
            if not clics:
                raise PreventUpdate
            self.noter(valeurs, ids)
            try:
                self.calcul_batterie()
            except Exception as e:
                return no_update, no_update, bandeau(e)
            return tuiles(self.r["besoins_bat"]), clics, None

        for s in self.choix:
            self.callbacks_choix(s)

    def callbacks_choix(self, s):
        @self.app.callback(Output(f"{s}-sel", "data"), Output("erreur", "children", allow_duplicate=True),
                           Input(f"{s}-graphe", "clickData"), Input({"t": "choisir", "s": s, "i": ALL}, "n_clicks"),
                           prevent_initial_call=True)
        def choisir(clic, _):
            t = ctx.triggered_id
            if t == f"{s}-graphe":
                i = clic["points"][0].get("customdata") if clic else None
            else:
                i = t["i"] if t and ctx.triggered[0]["value"] else None
            if i is None:   # clic sur l'étoile, ou bouton qui vient d'apparaître
                raise PreventUpdate
            self.r[f"sel_{s}"] = i
            return i, None

        @self.app.callback(Output(f"{s}-graphe", "figure"), Output(f"{s}-voisins", "children"),
                           Output(f"{s}-fiche", "children"), Output(f"{s}-compte", "children"),
                           Output(f"{s}-n-filtres", "children"), Input(CHAMP, "value"), Input(f"{s}-sel", "data"),
                           Input(f"{s}-maj", "data"), State(CHAMP, "id"))
        def vue(valeurs, sel, _, ids):   # axes, filtres, choix ou besoin modifiés
            self.noter(valeurs, ids)
            return self.vue_choix(s, sel)

        @self.app.callback(Output(f"{s}-filtres", "children"), Input(f"{s}-raz", "n_clicks"),
                           prevent_initial_call=True)
        def effacer(clics):
            if not clics:
                raise PreventUpdate
            for k in [k for k in self.saisie if k.startswith((f"{s}.min.", f"{s}.max."))]:
                del self.saisie[k]
            return self.filtres(s)

    # ── étape 1 : bateau, paramètres et profil de vitesse ─────────────────────────────────────────
    def page1(self):
        c = self.c
        if c.bateaux and "bateau" not in self.r:   # premier affichage : premier bateau type
            self.appliquer_bateau(next(iter(c.bateaux)))
        bandeau_bateaux = html.Div(className="card bandeau", children=[
            sec("Bateau type"), html.Div([self.carte(nom) for nom in c.bateaux], className="bt-liste"),
            html.Div(self.texte_extras(), id="extras")]) if c.bateaux else None
        groupes = [html.Details([html.Summary(groupe), *self.grille(params)], className="groupe")
                   for groupe, params in c.parametres.items()]
        return [bandeau_bateaux, html.Div(className="grille-2", children=[
            html.Div([sec("Paramètres (cliquer pour ajuster)"), *groupes], className="card"),
            html.Div([sec("Profil de vitesse"),
                      dcc.Upload(["Glisser un fichier .csv (t [s], v [m/s]) ou ", html.A("parcourir")],
                                 id="upload", accept=".csv", className="upload"),
                      html.Div(self.vue_profil(), id="profil-zone")], className="card")])]

    def carte(self, nom):
        v, categorie = self.c.bateaux[nom], (self.c.categories or {}).get(nom, "")
        dims = " × ".join(fmt(v[k]) for k in ("L", "B", "T_A") if k in v)
        return html.Button(id={"t": "carte", "nom": nom}, className=self.classe_carte(nom), children=[
            html.Img(src=schema(categorie)), html.B(nom), html.Small(categorie),
            html.Span(f"{dims} m" if dims else "", className="dims")])

    def classe_carte(self, nom):
        return "bt-carte actif" if nom == self.r.get("bateau") else "bt-carte"

    def appliquer_bateau(self, nom):
        """Bateau type : remplit les champs ; ses valeurs sans champ (ex. appendages) iront dans p."""
        v = self.c.bateaux[nom]
        self.saisie.update({k: texte(v.get(k, defaut)) for k, (_, defaut) in self.champs.items()})
        self.r.update(bateau=nom, extras={k: x for k, x in v.items() if k not in self.champs})

    def texte_extras(self):
        extras = self.r.get("extras")
        return html.P([html.B("Repris du bateau type, sans champ, et pris en compte dans le calcul : "),
                       " · ".join(f"{k} : {decrire(v)}" for k, v in extras.items())], className="aide") if extras else None

    def charger_profil(self, source, nom):
        t, V = lire_profil(source, self.c.pas)
        self.r.update(fichier=nom, t=t, V=V)

    def vue_profil(self):
        if "V" not in self.r:
            return html.P("Aucun profil chargé.", className="vide")
        t, V = self.r["t"], self.r["V"]
        return [html.P(f"{self.r['fichier']} : {fmt(len(t) * self.c.pas / 60)} min, V max {fmt(V.max())} m/s",
                       className="note"), graphe(courbes(t, [("V [m/s]", [(V, "vitesse du bateau")])]), 420)]

    def lancer1(self):
        if "V" not in self.r:
            raise ValueError("Chargez d'abord un profil de vitesse (.csv).")
        p = {**self.r.get("extras", {}), **self.lire(self.champs)}
        P = self.c.simulation_puissance(p, self.r["t"], self.r["V"])
        self.r.update(p=p, P=np.asarray(P, dtype=float))
        return 2

    # ── étape 2 : méthode de la pile, avec aperçu de sa courbe ────────────────────────────────────
    def methode(self):
        noms = list(self.c.methodes_pile)
        return self.saisie.get("methode") if self.saisie.get("methode") in noms else noms[0]

    def page2(self):
        t, P, pas = self.r["t"], self.r["P"], self.c.pas
        fig, besoin = self.apercu()
        gauche = html.Div(className="card", children=[
            sec("Résultat de la simulation"),
            tuiles({"P max [kW]": P.max() / 1e3, "P moyenne [kW]": P.mean() / 1e3, "P min [kW]": P.min() / 1e3,
                    "Énergie du cycle [kWh]": P.sum() * pas / 3.6e6, "Durée [min]": len(t) * pas / 60}),
            sec("Méthode de dimensionnement de la pile", "sep"),
            dcc.Dropdown(list(self.c.methodes_pile), self.methode(), id=champ("methode"), clearable=False,
                         searchable=False),
            html.Div(self.vue_methode(self.methode()), id="methode-zone"),
            sec("Besoin de la pile", "sep"), html.Div(besoin, id="p2-besoins")])
        droite = html.Div([sec("Puissance demandée au bus et puissance de la pile"),
                           graphe(fig, 560, id="p2-graphe")], className="card")
        return html.Div([gauche, droite], className="grille-g")

    def vue_methode(self, nom):
        f = self.c.methodes_pile[nom]
        return doc(f) + self.grille(options(f), prefixe=nom + ".")

    def calcul_pile(self):
        t, P, nom = self.r["t"], self.r["P"], self.methode()
        opts = self.lire(options(self.c.methodes_pile[nom]), prefixe=nom + ".")
        P_pile = self.c.methodes_pile[nom](t, P, **opts)
        if P_pile is None:
            raise ValueError(f"La méthode « {nom} » ne renvoie aucune valeur.")
        P_pile = np.broadcast_to(np.asarray(P_pile, dtype=float), P.shape).copy()   # constante -> tableau
        self.r.update(methode_txt=nom + "".join(f", {k} = {texte(v)}" for k, v in opts.items()),
                      P_pile=P_pile, besoins_pile=self.c.besoins_pile(t, P, P_pile))

    def apercu(self):
        """Courbe de la pile et besoin pour la méthode choisie ; en cas d'erreur, le message à la place."""
        r = self.r
        try:
            self.calcul_pile()
            besoin = tuiles(r["besoins_pile"])
        except Exception as e:
            r.pop("P_pile", None)
            besoin = html.Div(f"{type(e).__name__} : {e}", className="erreur")
        pile = [(r["P_pile"] / 1e3, "pile (vue du bus)")] if "P_pile" in r else []
        return courbes(r["t"], [("P [kW]", [(r["P"] / 1e3, "demande au bus"), *pile])]), besoin

    def lancer2(self):
        self.calcul_pile()
        self.evaluer("pile", self.c.evaluer_pile, self.r["besoins_pile"])
        return 3

    # ── étapes 3 et 4 : choix sur un graphique ────────────────────────────────────────────────────
    def page3(self):
        return self.page_choix("pile", [sec(f"Besoin ({self.r['methode_txt']})"), tuiles(self.r["besoins_pile"])])

    def lancer3(self):
        self.r["pile"] = self.choisi("pile")
        self.calcul_batterie()
        return 4

    def calcul_batterie(self):
        r = self.r
        opts = self.lire(options(self.c.simulation_batterie), prefixe="batterie.")
        besoins, *series = self.c.simulation_batterie(r["t"], r["P"], r["P_pile"], r["pile"], **opts)
        r.update(besoins_bat=besoins, **dict(zip(("P_pile_reel", "P_bat", "E"), (np.asarray(x, float) for x in series))))
        self.evaluer("bat", self.c.evaluer_batterie, besoins)

    def page4(self):
        f, pile = self.c.simulation_batterie, self.r["pile"]
        gauche = [sec("Pile retenue"), html.P([html.B(pile["modele"]), f" · {pile['constructeur']} · pack de "
                                               f"{fmt(self.masse('pile', pile))} kg"], className="vide")]
        if options(f):
            gauche.append(html.Details([html.Summary("Paramètres de la batterie"), *doc(f),
                                        *self.grille(options(f), prefixe="batterie."),
                                        html.Button("Recalculer le besoin", id="recalculer", className="btn petit large")],
                                       className="groupe sep"))
        return self.page_choix("bat", gauche + [sec("Besoin de la batterie", "sep"),
                                                html.Div(tuiles(self.r["besoins_bat"]), id="bat-besoins")])

    def lancer4(self):
        r = self.r
        r["batterie"] = self.choisi("bat")
        r["resume"] = self.c.resume(r, r["pile"], r["batterie"]) if self.c.resume else None
        return 5

    def axes(self, s):
        """Colonnes numériques (pack puis catalogue) ; axes par défaut : d'abord celles qui ont un besoin."""
        df, besoins = self.r[f"df_{s}"], self.r[f"besoins_{s}"]
        num = [c for c in dict.fromkeys([*self.r[f"cols_{s}"], *self.choix[s][3]])
               if c in df and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
        defaut = sorted(num, key=lambda c: c not in besoins) * 2
        x, y = (self.saisie.get(f"{s}.{a}") for a in "xy")
        return num, x if x in num else defaut[0], y if y in num else defaut[1]

    def titre(self, s, c):
        """Colonne du pack : son nom ; colonne du catalogue : son titre, marqué (catalogue)."""
        return c if c in self.r[f"cols_{s}"] else f"{self.choix[s][3].get(c, c)} (catalogue)"

    def filtres(self, s):
        """Une ligne min / max par colonne numérique ; l'indication grise est l'étendue du catalogue."""
        df = self.r[f"df_{s}"]
        return [html.Div([html.Span(), html.Span("min"), html.Span("max")], className="filtre tete")] + [
            html.Div([html.Span(self.titre(s, c)), *[dcc.Input(
                id=champ(f"{s}.{b}.{c}"), value=self.saisie.get(f"{s}.{b}.{c}", ""), placeholder=fmt(f(df[c])),
                type="text", inputMode="decimal", autoComplete="off", debounce=True, className="inp mini")
                for b, f in (("min", np.nanmin), ("max", np.nanmax))]], className="filtre")
            for c in self.axes(s)[0]]

    def page_choix(self, s, gauche):
        mot, (num, x, y) = self.choix[s][0], self.axes(s)
        liste = [{"label": self.titre(s, c), "value": c} for c in num]
        menu = html.Div(className="card", children=[
            *gauche, html.Div([sec("Filtres"), html.Span(id=f"{s}-n-filtres", className="pill")], className="row sep"),
            html.Div(self.filtres(s), id=f"{s}-filtres"),
            html.Button("Effacer les filtres", id=f"{s}-raz", className="lien")])
        centre = html.Div(className="card", children=[
            html.Div([html.H2(f"Packs de {mot}s du catalogue"), html.Span(id=f"{s}-compte", className="pill")],
                     className="row"),
            html.Div(className="axes", children=[
                html.Label("Abscisse"), dcc.Dropdown(liste, x, id=champ(f"{s}.x"), clearable=False, searchable=False),
                html.Label("Ordonnée"), dcc.Dropdown(liste, y, id=champ(f"{s}.y"), clearable=False, searchable=False),
                dcc.Checklist([{"label": "x log", "value": "x"}, {"label": "y log", "value": "y"}],
                              self.saisie.get(f"{s}.log", []), id=champ(f"{s}.log"), inline=True, className="chips")]),
            dcc.Graph(id=f"{s}-graphe", className="choix", config={"displaylogo": False})])
        droite = html.Div(className="card", children=[
            sec("Plus proches du besoin"), html.Div(id=f"{s}-voisins"),
            sec(f"{mot.capitalize()} choisie", "sep"), html.Div(id=f"{s}-fiche", className="fiche")])
        return html.Div([dcc.Store(id=f"{s}-sel", data=self.r.get(f"sel_{s}")), dcc.Store(id=f"{s}-maj"),
                         menu, centre, droite], className="grille-3")

    def vue_choix(self, s, sel):
        """Graphique, plus proches de l'étoile, fiche de l'élément choisi, compte et nombre de filtres."""
        mot, couleur, etoile, colonnes = self.choix[s]
        df, cols, (num, x, y) = self.r[f"df_{s}"], self.r[f"cols_{s}"], self.axes(s)
        logs, garde, actifs = self.saisie.get(f"{s}.log") or [], pd.Series(True, index=df.index), set()
        for c in num:
            for b, garder in (("min", df[c].ge), ("max", df[c].le)):
                if (v := nombre(self.saisie.get(f"{s}.{b}.{c}"))) is not None:
                    garde &= garder(v)
                    actifs.add(c)
        d = df[garde].dropna(subset=[x, y])
        d = d[((d[x] > 0) | ("x" not in logs)) & ((d[y] > 0) | ("y" not in logs))]
        cible = {c: v for c, v in self.r[f"besoins_{s}"].items() if c in (x, y)}
        m_pile = self.masse("pile", self.r["pile"]) if s == "bat" else None

        def survol(i):   # info-bulle : valeurs du pack, masses en gras
            lignes = [f"<b>{d.at[i, 'modele']}</b> · {d.at[i, 'constructeur']}"]
            for c in dict.fromkeys([x, y, *cols]):
                t = f"{self.titre(s, c)} : {fmt(d.at[i, c])}"
                lignes.append(f"<b>{t}</b>" if "masse" in c.lower() else t)
            if m_pile is not None:
                lignes.append(f"<b>masse pile + batterie : {fmt(m_pile + self.masse(s, d.loc[i]))} kg</b>")
            return "<br>".join(lignes)
        fig = go.Figure(go.Scatter(
            x=d[x], y=d[y], mode="markers", name=f"packs de {mot}s", customdata=list(d.index),
            text=[survol(i) for i in d.index], hovertemplate="%{text}<extra></extra>",
            marker=dict(size=15, color=couleur, opacity=.9, line=dict(width=2, color="white"))))
        if sel in d.index:
            fig.add_scatter(x=[d.at[sel, x]], y=[d.at[sel, y]], customdata=[sel], mode="markers", name="choix",
                            hoverinfo="skip", marker=dict(size=32, symbol="circle-open", color="#1e2a3f",
                                                          line=dict(width=2.5)))
        if x in cible and y in cible:   # l'étoile : besoin calculé
            fig.add_scatter(x=[cible[x]], y=[cible[y]], mode="markers", hoverinfo="skip", showlegend=False,
                            marker=dict(size=46, color=etoile, opacity=.15))
            fig.add_scatter(x=[cible[x]], y=[cible[y]], mode="markers", name="besoin",
                            hovertemplate="besoin<br>%{x:.4g} ; %{y:.4g}<extra></extra>",
                            marker=dict(size=24, symbol="star", color=etoile, line=dict(width=2, color="white")))
        else:   # un seul axe a un besoin : une droite
            for c, v in cible.items():
                (fig.add_vline if c == x else fig.add_hline)(v, line=dict(color=etoile, width=2, dash="dash"))
        style(fig, hovermode="closest", uirevision=f"{x}|{y}|{logs}",
              xaxis=dict(title=self.titre(s, x), type="log" if "x" in logs else "linear"),
              yaxis=dict(title=self.titre(s, y), type="log" if "y" in logs else "linear"))

        montrees = list(dict.fromkeys(c for c in (x, y, self.col_masse(s)) if c))
        voisins = [html.Div(className="nb" + " sel" * (i == sel), children=[
            html.Span(rang, className="rang"),
            html.Div([html.B(df.at[i, "modele"]), html.Small(" · ".join(
                f"{self.titre(s, c)} {fmt(d.at[i, c])}" for c in montrees))], className="nb-txt"),
            html.Button("✓" if i == sel else "Choisir", id={"t": "choisir", "s": s, "i": int(i)}, className="btn petit")])
            for rang, i in enumerate(self.proches(d, x, y, cible, logs), 1)] or html.P(
            "Aucun besoin sur ces axes, ou aucun élément après filtrage.", className="vide")
        if sel in df.index:
            ligne = df.loc[sel]
            pack = {c: ligne[c] for c in cols}
            if m_pile is not None:
                pack["masse pile + batterie [kg]"] = m_pile + self.masse(s, ligne)
            fiche = [html.Small(ligne["constructeur"]), html.H3(ligne["modele"]), sec("Pack"), tuiles(pack),
                     sec("Catalogue", "sep"), tuiles({t: ligne.get(c) for c, t in colonnes.items()
                                                      if c not in ("modele", "constructeur")})]
        else:
            fiche = html.P("Cliquez sur un point du graphique ou sur « Choisir ».", className="vide")
        return (fig, voisins, fiche, f"{len(d)} / {len(df)} {mot}s",
                f"{len(actifs)} actif{'s' * (len(actifs) > 1)}" if actifs else "")

    @staticmethod
    def proches(d, x, y, cible, logs, n=5):
        """Les n éléments les plus proches de l'étoile, chaque axe ramené à son étendue (log si l'axe l'est)."""
        if d.empty or not cible:
            return []
        dist = np.zeros(len(d))
        for c, a in ((x, "x"), (y, "y")):
            if c in cible:
                v, t = d[c].to_numpy(float), cible[c]
                if a in logs:
                    v, t = np.log10(v), np.log10(max(t, 1e-12))
                dist += ((v - t) / (np.ptp(np.append(v, t)) or 1.0)) ** 2
        return list(d.index[np.argsort(dist)[:n]])

    # ── étape 5 : bilan ───────────────────────────────────────────────────────────────────────────
    def page5(self):
        r, blocs = self.r, []
        for s, ligne in (("pile", r["pile"]), ("bat", r["batterie"])):
            blocs += [sec(f"{self.choix[s][0].capitalize()} retenue", "sep" * bool(blocs)),
                      html.H3(ligne["modele"]), tuiles({c: ligne[c] for c in r[f"cols_{s}"]})]
        blocs += [sec("Ensemble", "sep"), tuiles({"Masse pile + batterie [kg]": self.masse("pile", r["pile"]) +
                                                  self.masse("bat", r["batterie"])})]
        if r.get("resume"):
            blocs.append(html.Pre(r["resume"], className="resume"))
        fig = courbes(r["t"], [("P [kW]", [(r["P"] / 1e3, "demande"), (r["P_pile_reel"] / 1e3, "pile"),
                                           (r["P_bat"] / 1e3, "batterie (> 0 : décharge)")]),
                               ("E [kWh]", [(r["E"], "énergie déchargée cumulée")])])
        return html.Div([html.Div(blocs, className="card"),
                         html.Div([sec("Fonctionnement sur le cycle"), graphe(fig, 620)], className="card")],
                        className="grille-g")


# ── Style ─────────────────────────────────────────────────────────────────────────────────────────
def theme(nom, acc, clair, bord, g1, g2, fonds, focus, ombre):
    return (f".theme-{nom}{{--acc:{acc};--acc-clair:{clair};--acc-bord:{bord};--g1:{g1};--g2:{g2};--f1:{fonds[0]};"
            f"--f2:{fonds[1]};--f3:{fonds[2]};--focus:{focus};--ombre-acc:{ombre};--Dash-Fill-Interactive-Strong:{acc};"
            f"--Dash-Fill-Interactive-Weak:{focus};--Dash-Fill-Primary-Hover:{focus};--Dash-Stroke-Strong:{bord}}}\n")


CSS = (theme("mer", "#0e7490", "#e3f7f9", "#8fd8e3", "#22c3d6", "#0e7490", ("#d7f3f6", "#dcf1fb", "#e2f7ef"),
             "rgba(14,145,170,.12)", "rgba(14,116,144,.85)")
       + theme("violet", "#6d28d9", "#f1ebfe", "#c4b0f7", "#a78bfa", "#6d28d9", ("#ece4fe", "#f3e8ff", "#e8ecfd"),
               "rgba(124,58,237,.1)", "rgba(109,40,217,.85)")
       + theme("bleu", "#2f6fe0", "#eaf3ff", "#93c0f7", "#4ea6f5", "#2462e0", ("#dcebff", "#dff4ff", "#e3f6f4"),
               "rgba(59,130,246,.1)", "rgba(36,98,224,.9)")
       + theme("vert", "#18884f", "#e6f6ed", "#9fdcbc", "#52cf8f", "#178a52", ("#d6f4e4", "#e0f6ee", "#eef8de"),
               "rgba(34,160,90,.1)", "rgba(23,138,82,.85)")
       + theme("ambre", "#b45309", "#fef3e2", "#f5c98b", "#f59e0b", "#b45309", ("#fdf0dc", "#fef6e7", "#f3f6e4"),
               "rgba(217,119,6,.12)", "rgba(180,83,9,.85)")
       + """
:root{--ink:#1e2a3f;--ink2:#5b6478;--ink3:#97a3b6;--ligne:#e8edf3;--neutre:#f4f7fa;
  --ombre:0 16px 36px -22px rgba(30,60,90,.32),0 2px 8px rgba(30,60,90,.05);
  --Dash-Stroke-Weak:#e3e9f0;--Dash-Text-Strong:#1e2a3f;--Dash-Text-Primary:#2c3a52;--Dash-Text-Weak:#6b778c}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);font-family:'Plus Jakarta Sans','Segoe UI',system-ui,sans-serif;-webkit-font-smoothing:antialiased}
.app{min-height:100vh;transition:background .3s;background:radial-gradient(900px 520px at 0% -10%,var(--f1),transparent 60%),
  radial-gradient(800px 520px at 100% 0%,var(--f2),transparent 60%),radial-gradient(900px 600px at 50% 120%,var(--f3),transparent 60%),#f7f9fb}
.contenu{max-width:1680px;margin:0 auto;padding:18px 24px 20px}
.cache{display:none!important}

/* En-tête : les étapes */
.entete{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.nav{display:flex;align-items:center;gap:20px;flex-wrap:wrap}
.onglet{font:inherit;font-size:18px;font-weight:800;letter-spacing:-.02em;color:var(--ink);background:none;border:0;
  border-bottom:3px solid transparent;padding:0 0 4px;opacity:.3;cursor:default;transition:opacity .15s}
.onglet.fait{opacity:.6;cursor:pointer}
.onglet.fait:hover{opacity:.85}
.onglet.actif{opacity:1;border-image:linear-gradient(90deg,var(--g1),var(--g2)) 1}
.num{display:inline-grid;place-items:center;width:26px;height:26px;margin-right:9px;vertical-align:3px;border-radius:50%;
  background:#e3e9f0;color:var(--ink2);font-size:12.5px}
.onglet.actif .num{background:linear-gradient(135deg,var(--g1),var(--g2));color:#fff}
.onglet.fait .num{background:var(--acc-clair);color:var(--acc)}
.mot{-webkit-background-clip:text;background-clip:text;color:transparent}
.mot-mer{background-image:linear-gradient(90deg,#0e7490,#22d3ee)}
.mot-violet{background-image:linear-gradient(90deg,#6d28d9,#c084fc)}
.mot-bleu{background-image:linear-gradient(90deg,#2f6fe0,#38bdf8)}
.mot-vert{background-image:linear-gradient(90deg,#15803d,#34d399)}
.mot-ambre{background-image:linear-gradient(90deg,#b45309,#fbbf24)}
header p{margin:6px 0 16px;color:var(--ink2);font-size:13.5px}
.erreur{white-space:pre-wrap;font-size:12.5px;background:#fff4f2;color:#9f2d20;border:1px solid #fbd5cd;border-radius:12px;
  padding:10px 14px;margin-bottom:14px}

/* Cartes, grilles et éléments communs */
.card{background:linear-gradient(180deg,rgba(255,255,255,.95),rgba(255,255,255,.8));border:1px solid #fff;border-radius:24px;
  box-shadow:var(--ombre);padding:18px;min-width:0}
.card h2{margin:2px 4px;font-size:16px;font-weight:800}
.card h3{margin:1px 0 8px;font-size:16px}
.sec{font-size:11px;font-weight:750;letter-spacing:.08em;text-transform:uppercase;color:var(--ink3);margin-bottom:10px}
.row .sec{margin:0}
.sep{border-top:1px solid var(--ligne);margin-top:14px;padding-top:14px}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px}
.note{margin:8px 0 0;font-size:11.5px;color:var(--ink3)}
.vide{margin:4px 0;font-size:12.5px;line-height:1.5;color:var(--ink2)}
.aide{font-size:11.5px;line-height:1.45;color:var(--ink2);margin:10px 0 0;padding:7px 10px;border-radius:10px;background:var(--acc-clair);white-space:pre-line}
.pill{font-size:11.5px;font-weight:700;color:var(--acc);background:var(--acc-clair);padding:3px 9px;border-radius:99px}
.pill:empty{display:none}
.specs{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.spec{background:var(--neutre);border-radius:11px;padding:6px 9px;min-width:0}
.spec small{display:block;font-size:10.5px;color:var(--ink2)}
.spec b{font-size:13px}
.spec:last-child:nth-child(odd){grid-column:1/-1}
.resume{white-space:pre-wrap;font:inherit;font-size:12.5px;line-height:1.5;background:var(--acc-clair);border-radius:12px;padding:10px 12px;margin:12px 0 0}
.grille-2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:18px;align-items:start}
.grille-g{display:grid;grid-template-columns:360px minmax(0,1fr);gap:18px;align-items:start}
.grille-3{display:grid;grid-template-columns:300px minmax(0,1fr) 320px;gap:18px;align-items:start}

/* Saisies, listes, boutons */
.champ{display:grid;grid-template-columns:minmax(0,1fr) 118px;gap:10px;align-items:center;margin:4px 0}
.champ label,.axes label{font-size:12.5px;color:var(--ink2)}
.inp{display:flex;align-items:center;height:32px!important;border-radius:10px!important;border:1px solid #e1e7ee!important;
  background:var(--neutre)!important;padding:0 10px!important;box-shadow:none!important}
.inp input{width:100%;border:0!important;outline:0!important;background:transparent!important;padding:0!important;
  box-shadow:none!important;font:inherit;font-size:13.5px;font-weight:700;color:var(--ink)}
.inp input::placeholder{color:#b3bdca;font-weight:500}
.inp:focus-within{background:#fff!important;border-color:var(--acc-bord)!important;box-shadow:0 0 0 3px var(--focus)!important}
.mini{height:28px!important;padding:0 7px!important;border-radius:8px!important}
.mini input{font-size:12px}
.mini:has(input:not(:placeholder-shown)){background:#fff!important;border-color:var(--acc-bord)!important}
.dash-dropdown{border-radius:12px!important;border:1px solid #e1e7ee!important;background:var(--neutre)!important;
  min-height:38px;font-size:13.5px;box-shadow:none!important}
.dash-dropdown-content{border-radius:14px!important;border:1px solid #e3e9f0!important;box-shadow:0 18px 36px -18px rgba(30,60,90,.35)!important;overflow:hidden}
.chips{display:flex;flex-wrap:nowrap;gap:6px}
.chips input,.chips .dash-options-list-option-wrapper{display:none!important}
.chips label{padding:0!important;margin:0!important;background:none!important;border:0!important;min-height:0!important;cursor:pointer}
.chips .dash-options-list-option-text{display:inline-flex;padding:4px 10px;border-radius:99px;background:var(--neutre);
  border:1px solid #e6ebf1;font-size:12px;font-weight:600;color:var(--ink3);white-space:nowrap}
.chips label:has(input:checked) .dash-options-list-option-text{background:#fff;color:var(--acc);border-color:var(--acc-bord)}
.btn{border:0;border-radius:12px;height:40px;padding:0 18px;font:inherit;font-size:13px;font-weight:700;cursor:pointer;
  background:#eef2f6;color:var(--ink2);transition:all .15s}
.primaire{color:#fff;background:linear-gradient(135deg,var(--g1),var(--g2));box-shadow:0 10px 22px -12px var(--ombre-acc)}
.primaire:hover{filter:brightness(.94)}
.petit{height:30px;padding:0 11px;font-size:12px;border-radius:10px;background:var(--acc-clair);color:var(--acc)}
.large{width:100%;margin:8px 0 4px}
.lien{background:none;border:0;padding:0;margin-top:6px;font:inherit;font-size:12px;font-weight:650;color:var(--acc);cursor:pointer}
details.groupe{border-top:1px solid var(--ligne);padding:4px 0}
details summary{display:flex;align-items:center;gap:8px;padding:8px 0;cursor:pointer;list-style:none;font-size:13px;font-weight:700}
details summary::-webkit-details-marker{display:none}
details summary::before{content:'›';font-size:17px;color:var(--ink3);transition:transform .15s}
details[open] summary::before{transform:rotate(90deg)}
.upload{border:1.5px dashed var(--acc-bord);border-radius:14px;padding:14px;text-align:center;font-size:13px;color:var(--ink2);
  background:var(--acc-clair);cursor:pointer}
.upload a{color:var(--acc);font-weight:700}

/* Étape 1 : bateaux types */
.bandeau{margin-bottom:18px;padding:14px 18px}
.bt-liste{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px}
.bt-carte{display:flex;flex-direction:column;align-items:flex-start;text-align:left;cursor:pointer;font:inherit;color:var(--ink);
  background:#fff;border:1px solid #e6ebf1;border-radius:16px;padding:8px 8px 10px;transition:transform .2s,border-color .2s,box-shadow .2s}
.bt-carte:hover{transform:translateY(-2px);border-color:var(--acc-bord)}
.bt-carte.actif{border-color:var(--acc);box-shadow:0 0 0 1px var(--acc),0 12px 26px -14px var(--ombre-acc)}
.bt-carte img{width:100%;aspect-ratio:240/96;border-radius:11px;margin-bottom:6px;
  background:linear-gradient(180deg,#123a63 0%,#1a5c86 52%,#0b2447 60.4%,#071833 100%)}
.bt-carte b{font-size:13.5px;padding:0 4px}
.bt-carte small{font-size:11.5px;color:var(--ink2);padding:0 4px}
.bt-carte .dims{margin-top:3px;padding:0 4px;font-size:11px;font-weight:700;color:var(--acc)}

/* Étapes 3 et 4 : choix */
.axes{display:grid;grid-template-columns:auto minmax(0,1fr) auto minmax(0,1fr) auto;gap:8px 10px;align-items:center;margin-bottom:6px}
.choix{height:calc(100vh - 250px);min-height:440px}
.filtre{display:grid;grid-template-columns:minmax(0,1fr) 70px 70px;gap:6px;align-items:center;margin-bottom:5px;font-size:12px}
.filtre.tete span{font-size:10px;letter-spacing:.07em;text-transform:uppercase;color:var(--ink3);text-align:center}
.nb{display:grid;grid-template-columns:14px minmax(0,1fr) auto;gap:10px;align-items:center;padding:8px;border-radius:14px}
.nb:hover{background:var(--neutre)}
.nb.sel{background:linear-gradient(135deg,var(--acc-clair),#fff)}
.nb.sel .petit{background:linear-gradient(135deg,var(--g1),var(--g2));color:#fff}
.rang{font-size:12px;font-weight:800;color:var(--ink3)}
.nb-txt b{display:block;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.nb-txt small{display:block;font-size:11px;color:var(--ink2)}
.fiche>small{font-size:10.5px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--ink3)}
@media(max-width:1250px){.grille-3{grid-template-columns:280px minmax(0,1fr)}.grille-3>:last-child{grid-column:1/-1}}
@media(max-width:1000px){.grille-2,.grille-g{grid-template-columns:1fr}}
""")

INDEX = """<!DOCTYPE html><html lang="fr"><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>""" + CSS + """</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""


if __name__ == "__main__":
    print("Ce module ne contient que l'interface : lancez main.py.")
