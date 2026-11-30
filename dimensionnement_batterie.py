"""
LES UNITES SONT DES SECONDES ET DES WATTS

Après avoir selectionné la pile, on arrive dans ce programme avec t et p_batterie qui permettent de dimension la batterie selon les paramètres suivants :

- E_u = decharge(t=t, p_batterie=p_batterie, decharge_initiale=0, mu_c=mu_c, mu_d=mu_d)[1]
- E_nom = (E_u + E_res) / SoH_FdV / (SoC_max - SoC_min)
- P_max_d = p_max_decharge(p_batterie=p_batterie)
- C_d = P_max_d / E_nom
- P_max_c = p_max_charge(p_batterie=p_batterie)
- C_c = P_max_c/ E_nom

ATTENTION : IL FAUT ENCORE IMPLEMENTER LE FAIT QUE LES BATTERIES PEUVENT ETRE MISES EN SÉRIE
"""

import numpy as np

# =================================================================
# PROFILES EN ENERGIE DE LA BATTERIE (on a déjà celui en puissance)
# =================================================================

def decharge(t, p_batterie, decharge_initiale, mu_c, mu_d):
    """Méthode des trapèzes. Renvoie la charge et la decharge en Wh !!!!"""
    decharge = [decharge_initiale]
    for i in range(len(t) - 1):
        dt = (t[i + 1] - t[i]) # EN SECONDES
        p_pas = (p_batterie[i] + p_batterie[i + 1]) / 2 # EN WATTS

        if p_pas > 0 : # Lorsque l'on decharge la batterie
            decharge.append(decharge[-1] + p_pas / mu_d * dt)
        else : # Lorsque l'on charge la batterie
            decharge.append(decharge[-1] + p_pas * mu_c * dt)

    return np.array(decharge) / 3600 , (max(decharge)-min(decharge)) / 3600 # Ws -> Wh


# =================================================================
# MISE EN PLACE DU CAHIER DES CHARGES ET SIMULATION
# =================================================================

def p_max_decharge(p_batterie):
    return max(0.0, max(p_batterie))

def p_max_charge(p_batterie):
    return max(0.0, -min(p_batterie))

def batterie(t, p_batterie, E_res, mu_c=1, mu_d=1, SoC_min=0.15, SoC_max=0.85, SoH_FdV=0.8, **params_methode):

    """
    E_res doit être donné en Wh

    Les resultats sont :
    - E_u en Wh
    - E_nom en Wh
    - P_max_d en W
    - C_d en 1/h
    - P_max_c en W
    - C_c en 1/h

    ATTENTION ON N'A PAS ENCORE CHOISI LA BATTERIE DONC ON NE PEUT PAS CONNAITRE mu_c et mu_d
    """

    E_u = decharge(t=t, p_batterie=p_batterie, decharge_initiale=0, mu_c=mu_c, mu_d=mu_d)[1]
    E_nom = (E_u + E_res) / SoH_FdV / (SoC_max - SoC_min)

    P_max_d = p_max_decharge(p_batterie=p_batterie)
    P_max_c = p_max_charge(p_batterie=p_batterie)

    return {"E_u": E_u,
            "E_nom": E_nom,
            "P_max_d": P_max_d,
            "C_d": P_max_d / E_nom,
            "P_max_c": P_max_c,
            "C_c": P_max_c/ E_nom,
            }
