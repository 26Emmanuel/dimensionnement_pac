"""
Donne en première approximation, à partir de la puissance demandée par le bus, le dimensionnement de la pile avec plusieurs simulations et de la batterie
L'idée est de lisser la courbe (en première approche avec fenetre = intervale total pour avoir la moyenne), ce qui permet d'avoir une idée de ce que doit fournir la pile avec P_min et P_max qui lui sera demandé ainsi que les variations.

On peut dimensionner avec trois méthodes pour la puissance de la pile : Fenetre, Passe bas et Fourier

Sortie :
- Puissance moyenne requise
- Puissance maximale requise
- Puissance minimale requise
- Rampe requise

(
- Heures de fonctionnement
- % de puissance
- Énergie fournie
)

Ce code renvoie également P_bat demandée à la batterie pour pouvoir la dimensionner

LES UNITES SONT DES SECONDES ET DES WATTS
"""
import numpy as np
from scipy.integrate import trapezoid

# =================================================================
# DIFFERENTS PROFILES POUR LA PILE
# =================================================================

def p_moy(t, p_dc):
    return trapezoid(x=t, y=p_dc) / (t[-1] - t[0])

def p_moyg(t, p_dc, fenetre=60):
    """
    fenetre en secondes
    """
    p = np.empty(len(t))
    for i in range(len(t)):
        dans_fenetre = t >= t[i] - fenetre
        dans_fenetre[i + 1:] = False
        p[i] = p_dc[dans_fenetre].mean()
    return np.clip(p, 0.0, None)


def p_pb(t, p_dc, tau=60):
    """Filtre passe-bas du 1er ordre, constante de temps tau en s."""
    p = np.empty(len(t))
    p[0] = max(p_dc[0], 0.0)
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        p[i] = max(p[i - 1] + dt / (tau + dt) * (p_dc[i] - p[i - 1]), 0.0)
    return p


def p_f(t, p_dc):
    return

def p_pl(t, p_dc, pente_max=10):
    """Suit la demande avec une variation limitée à pente_max W/s.
    ATTENTION : LORS DU DIMENSIONNEMENT DE LA PILE, CETTE FONCTION NE PEUT PAS SERVIR CAR IL FAUT AVOIR CHOISI LA PILE
    EN REVANCHE, ELLE PEUT ÊTRE APPELÉE ENSUITE
    A VOIR COMMENT CECI EST MIS EN PLACE"""
    p = np.empty(len(t))
    p[0] = max(p_dc[0], 0.0)
    for i in range(1, len(t)):
        dp_max = pente_max * (t[i] - t[i - 1])
        p[i] = max(p[i - 1] + np.clip(p_dc[i] - p[i - 1], -dp_max, dp_max), 0.0)
    return p

METHODES = {
    "Moyenne" : p_moy,
    "Moyenne glissante": p_moyg,
    "Passe-bas" : p_pb,
    "Fourier" : p_f,
    "Pente limitee" : p_pl,
}


# =================================================================
# MISE EN PLACE DU CAHIER DES CHARGES
# =================================================================

def besoin_pile(t, p_pile):
    """Besoins de la pile en kW"""
    return {"p_moy" : p_moy(t, p_pile) / 1e3,
            "p_min" : min(p_pile) / 1e3,
            "p_max" : max(p_pile) / 1e3,
            "rampe" : max([abs( (p_pile[i+1] - p_pile[i]) / (t[i+1] - t[i]) ) for i in range(len(t) - 1)]) / 1e3
            }


# =================================================================
# SIMULATION
# =================================================================

def pac(t, p_dc, method, **params):
    """
    Chaque element de t est en secondes

    POUR LA METHODE MOYENNE : t, p_dc
    POUR LA MOYENNE GLISSANTE : t, p_dc, fenetre
    POUR LA METHODE PASSE-BAS : t, p_dc, tau
    """
    if method == "pente limitee": # LIGNE TEMPORAIRE
        raise NotImplementedError

    if method not in METHODES:
        raise ValueError(f"Méthode inconnue : {method}. Choix possibles : {list(METHODES)}")
    if len(t) != len(p_dc):
        raise ValueError("Les longueurs de t et de p_dc sont différentes")
    p_pile = METHODES[method](t=t, p_dc=p_dc, **params)
    return cahier_des_charges(t, p_pile), p_dc - p_pile