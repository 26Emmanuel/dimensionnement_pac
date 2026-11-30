"""
Point d'entrée : relie vos scripts de simulation à l'interface.

    python main.py

Les calculs restent dans vos scripts ; les fonctions ci-dessous ne font que les adapter
aux signatures attendues par l'interface (liste en tête de interface_v1.py).
Sur les graphiques de choix, l'étoile (le besoin) est placée grâce aux colonnes d'evaluer_pile et
d'evaluer_batterie qui portent le même nom qu'un besoin : « P max [kW] », « E_nom [kWh] »...
"""
import math
from pathlib import Path

import numpy as np

from bateaux_test import BATEAUX, TYPES
from chaine_puissance import puissance_tot
from dimensionnement_batterie import batterie, decharge
from dimensionnement_pile import METHODES, besoin_pile
from interface_v3 import lancer

DOSSIER = Path(__file__).resolve().parent

# ═══ Page 1 : champs = arguments de Boatgeo et de Boatprop ═════════════════════
# clé -> (libellé, valeur par défaut). La valeur par défaut sert quand le bateau type
# n'a pas la clé ; son type (int ou float) est celui transmis à vos fonctions.
GEO = {
    "L": ("Longueur à la flottaison L [m]", 24.0),
    "B": ("Largeur B [m]", 6.0),
    "T_A": ("Tirant d'eau arrière T_A [m]", 3.0),
    "T_F": ("Tirant d'eau avant T_F [m]", 2.4),
    "volume": ("Volume de carène ∇ [m³]", 213.84),
    "lcb": ("lcb [% de L]", -2.5),
    "C_M": ("Coefficient de maître-couple C_M", 0.87),
    "C_WP": ("Coefficient de flottaison C_WP", 0.78),
    "A_BT": ("Section du bulbe A_BT [m²]", 0.0),
    "h_B": ("Hauteur du bulbe h_B [m]", 0.0),
    "A_T": ("Tableau immergé A_T [m²]", 0.8),
    "C_stern": ("Forme de l'arrière C_stern", 0),
    "d_thruster": ("Propulseur d'étrave d [m] (0 : aucun)", 0.0),
}
PROP = {
    "P_n": ("Puissance nominale par moteur P_n [W]", 500e3),
    "n_helices": ("Nombre d'hélices", 1),
    "eta_O": ("Rendement en eau libre η_O", 0.55),
    "AE_A0": ("Surface développée A_E/A_0", 0.55),
    "p_sur_D": ("Rapport pas / diamètre P/D", 1.0),
    "eta_pal": ("Rendement des paliers η_pal", 0.98),
    "n_red": ("Étages de réduction n_red", 1),
    "eta_n": ("Rendement nominal moteur η_n", 0.95),
    "eta_ond_n": ("Rendement nominal onduleur", 0.97),
}

# Bateaux types de bateaux_test.py, proposés en haut de la page 1. « appendages » n'a pas de champ : il est repris tel quel du bateau type choisi.
BATEAUX_TYPES = {nom: {**geo, **prop} for nom, (geo, prop) in BATEAUX.items()}

# ═══ Page 2 : méthodes de dimensionnement_pile ═════════════════════════════════
# Sans « fourier » (pas encore écrite) ni « pente limitee » (demande la pile choisie).
# Leurs arguments par défaut (fenetre, tau) deviennent des champs.
METHODES_PILE = {nom: f for nom, f in METHODES.items() if nom not in ("Fourier", "Pente limitee")}


# ═══ Adaptateurs ═══════════════════════════════════════════════════════════════
def simulation_puissance(p, t, V):
    """chaine_puissance.puissance_tot pour chaque vitesse distincte (arrondie au cm/s)."""
    geo = {k: p[k] for k in GEO} | {"appendages": p.get("appendages", [])}
    if not geo["d_thruster"]:
        del geo["d_thruster"]                       # pas de propulseur d'étrave
    prop = {k: p[k] for k in PROP}
    Vu, k = np.unique(np.round(V, 2), return_inverse=True)
    # À l'arrêt, P_E(0) n'est pas défini par Holtrop : on prend 0 W (à affiner).
    P = [puissance_tot(geo, prop, v) if v > 0 else 0.0 for v in Vu]
    return np.array(P)[k]


def besoins_pile(t, P, P_pile):
    """dimensionnement_pile.besoin_pile (déjà en kW), avec des libellés."""
    b = besoin_pile(t, P_pile)
    return {"P max [kW]": b["p_max"], "P min [kW]": b["p_min"], "P moyenne [kW]": b["p_moy"],
            "Rampe max [kW/s]": b["rampe"]}


def evaluer_pile(pile, b):
    """Provisoire : n modules du catalogue pour fournir P max ; valeurs du pack (P min : tous les modules en marche)."""
    n = math.ceil(b["P max [kW]"] / pile["puissance_nom_kW"])
    return {"P max [kW]": n * pile["puissance_nom_kW"], "P min [kW]": n * pile["puissance_min_kW"],
            "nb": n, "masse tot. [kg]": n * pile["masse_kg"]}


def simulation_batterie(t, P, P_pile, pile, E_res=0.0, mu_c=1.0, mu_d=1.0,
                        SoC_min=0.15, SoC_max=0.85, SoH_FdV=0.8):
    """dimensionnement_batterie.batterie sur P_bat = P - P_pile.
    E_res : réserve [Wh] ; mu_c, mu_d : rendements de charge et de décharge."""
    p_bat = P - P_pile
    r = batterie(t, p_bat, E_res, mu_c=mu_c, mu_d=mu_d, SoC_min=SoC_min, SoC_max=SoC_max, SoH_FdV=SoH_FdV)
    E = decharge(t, p_bat, 0, mu_c, mu_d)[0] / 1e3          # énergie déchargée cumulée, Wh -> kWh
    besoins = {"E_u [kWh]": r["E_u"] / 1e3, "E_nom [kWh]": r["E_nom"] / 1e3,
               "P_max_d [kW]": r["P_max_d"] / 1e3, "C_d [1/h]": r["C_d"],
               "P_max_c [kW]": r["P_max_c"] / 1e3, "C_c [1/h]": r["C_c"]}
    return besoins, P_pile, p_bat, E


def evaluer_batterie(bat, b):
    """Provisoire (sans série / parallèle) : éléments du catalogue pour tenir E_nom, P_max_d et P_max_c."""
    E_el = bat["capacite_Ah"] * bat["tension_nom_V"] / 1e3                 # kWh par élément
    criteres = {"énergie": b["E_nom [kWh]"],
                "décharge": b["P_max_d [kW]"] / bat["C_dech"],
                "charge": b["P_max_c [kW]"] / bat["C_ch"]}
    if any(math.isnan(v) for v in criteres.values()):
        raise ValueError("donnée manquante dans le catalogue")
    critere = max(criteres, key=criteres.get)
    N = math.ceil(criteres[critere] / E_el)
    E = N * E_el                                                            # énergie du pack [kWh]
    return {"E_nom [kWh]": E, "P_max_d [kW]": E * bat["C_dech"], "P_max_c [kW]": E * bat["C_ch"],
            "N": N, "critère": critere, "masse pack [kg]": N * bat["masse_kg"]}


if __name__ == "__main__":
    lancer(
        parametres={"Géométrie (Boatgeo)": GEO, "Propulsion (Boatprop)": PROP},
        bateaux=BATEAUX_TYPES,
        categories=TYPES,               # catégorie de chaque bateau type : choisit son schéma
        simulation_puissance=simulation_puissance,
        methodes_pile=METHODES_PILE,
        besoins_pile=besoins_pile,
        evaluer_pile=evaluer_pile,
        simulation_batterie=simulation_batterie,
        evaluer_batterie=evaluer_batterie,
        piles=DOSSIER / "piles.csv",
        batteries=DOSSIER / "batteries.csv",
        profil=None,   # ou DOSSIER / "profil_vitesse_aleatoire.csv" pour le charger au démarrage
    )