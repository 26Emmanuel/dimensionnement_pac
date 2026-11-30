import numpy as np
from resistance_geo import Boatgeo, Appendage
from resistance_prop import Boatprop
from bateaux_test import BATEAUX


# ---------------------------------------------------------------------
# Obtention de la courbe de puissance
# ---------------------------------------------------------------------

def puissance_dc(geo, prop, V):
    boatgeo = Boatgeo(**geo)
    boat = Boatprop.from_boatgeo(boatgeo, **prop)
    return boat.p_dc(boatgeo.P_E(V))

def puissance_tot(geo, prop, V:float, p_aux=0):
    return puissance_dc(geo, prop, V) * 1.1 # EN PREMIERE APPROCHE ON PREND P_AUX = 10 % de P_DC

def puissance_tot_tab(geo, prop, V:list, p_aux=0):
    tab = np.empty()
    for v in V:
        tab.append(puissance_dc(geo, prop, v, p_aux))
    return tab

if __name__=='__main__':
    for nom, (geo, prop, V) in BATEAUX.items():
        print(f"{nom} utilise {puissance_tot(geo, prop, V)/10**3:.2f}kW à 10 noeuds")