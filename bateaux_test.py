"""Bateaux types pour la chaîne de puissance, lus dans bateaux_test.csv.

Une ligne par bateau. Colonnes du CSV :
    nom            nom générique du bateau (clé de BATEAUX)
    type_bateau    une des valeurs de TYPES_BATEAU
    L … d_thruster arguments de Boatgeo (m, m², m³ ; lcb en % de L)
    app_<type>     surface mouillée [m²] d'un appendice,
                   passée à typical_appendage("<type>", surface)
    P_n … eta_ond_n
                   arguments de Boatprop (sans C_B, C_P ni lcb, tirés de la
                   géométrie) ; P_n en W, par moteur
    remarque       texte libre, ignoré par les calculs

Case vide : l'argument n'est pas transmis, la valeur par défaut de Boatgeo
ou de Boatprop s'applique. Appendice vide ou nul : pas d'appendice.
Pour ajouter un appendice, ajouter une colonne app_<type> avec un type
connu de typical_appendage.

Utilisation (comme avant) :
    from bateaux_test import BATEAUX
    geo, prop = BATEAUX["Ferry moyen"]
    b = Boatgeo(**geo)
    p = Boatprop.from_boatgeo(b, **prop)
    P_DC = p.calc_P_DC(b.P_E(V))      # V [m/s] : vitesse choisie par l'appelant

En plus :
    TYPES    {nom: type de bateau}
    FICHES   {nom: {"type", "geo", "prop", "remarque"}}
    charger_bateaux(chemin)  pour lire un autre fichier au même format

Les valeurs du CSV sont des hypothèses ou des ordres de grandeur (H),
à remplacer par des données quand on en a.
"""

import csv
from pathlib import Path

from resistance_geo import typical_appendage

FICHIER = Path(__file__).resolve().with_name("bateaux.csv")

TYPES_BATEAU = (
    "Ferry",
    "Péniche Freycinet",
    "Chalutier",
    "Remorqueur",
    "Frégate",
    "Cargo de Holtrop",
    "Porte-conteneurs",
    "Pétrolier",
)

COLONNES_GEO = ("L", "B", "T_A", "T_F", "volume", "lcb", "C_M", "C_WP",
                "A_BT", "h_B", "A_T", "C_stern", "d_thruster")
COLONNES_PROP = ("P_n", "n_helices", "eta_O", "AE_A0", "p_sur_D",
                 "eta_pal", "n_red", "eta_n", "eta_ond_n")
COLONNES_AUTRES = ("nom", "type_bateau", "remarque")
PREFIXE_APP = "app_"
ENTIERS = {"C_stern", "n_helices", "n_red"}


def _nombre(texte, colonne, ou):
    """Nombre lu dans une case ; accepte la virgule décimale."""
    try:
        x = float(texte.replace(",", "."))
    except ValueError:
        raise ValueError(f"{ou}, colonne {colonne} : « {texte} » n'est pas un nombre") from None
    if colonne in ENTIERS:
        if not x.is_integer():
            raise ValueError(f"{ou}, colonne {colonne} : un entier est attendu, pas « {texte} »")
        return int(x)
    return x


def charger_bateaux(chemin=FICHIER):
    """Lit le CSV et renvoie {nom: {"type", "geo", "prop", "remarque"}}."""
    chemin = Path(chemin)
    fiches = {}
    with open(chemin, newline="", encoding="utf-8-sig") as f:
        lecteur = csv.DictReader(f)
        connues = set(COLONNES_GEO) | set(COLONNES_PROP) | set(COLONNES_AUTRES)
        inconnues = [c for c in lecteur.fieldnames
                     if c not in connues and not c.startswith(PREFIXE_APP)]
        if inconnues:
            raise ValueError(f"{chemin.name} : colonnes inconnues {inconnues}")

        for n, brute in enumerate(lecteur, start=2):        # ligne 1 : en-têtes
            ligne = {k: (v or "").strip() for k, v in brute.items() if k is not None}
            ou = f"{chemin.name}, ligne {n}"

            nom = ligne["nom"]
            if not nom:
                raise ValueError(f"{ou} : nom manquant")
            if nom in fiches:
                raise ValueError(f"{ou} : le nom « {nom} » existe déjà")
            type_bateau = ligne["type_bateau"]
            if type_bateau not in TYPES_BATEAU:
                raise ValueError(f"{ou} : type « {type_bateau} » inconnu, "
                                 f"choisir parmi {list(TYPES_BATEAU)}")

            geo = {k: _nombre(ligne[k], k, ou) for k in COLONNES_GEO if ligne.get(k)}
            geo["appendages"] = []
            for col, val in ligne.items():
                if col.startswith(PREFIXE_APP) and val:
                    surface = _nombre(val, col, ou)
                    if surface > 0:
                        geo["appendages"].append(
                            typical_appendage(col[len(PREFIXE_APP):], surface))
            prop = {k: _nombre(ligne[k], k, ou) for k in COLONNES_PROP if ligne.get(k)}

            fiches[nom] = {
                "type": type_bateau,
                "geo": geo,
                "prop": prop,
                "remarque": ligne.get("remarque", ""),
            }
    return fiches


FICHES = charger_bateaux()
BATEAUX = {nom: (f["geo"], f["prop"]) for nom, f in FICHES.items()}
TYPES = {nom: f["type"] for nom, f in FICHES.items()}


if __name__ == "__main__":
    print(f"{len(FICHES)} bateaux lus dans {FICHIER.name}\n")
    print(f"{'nom':30} {'type':18} {'L [m]':>7} {'P_n [kW]':>9} {'hélices':>8}")
    for nom, f in FICHES.items():
        print(f"{nom:30} {f['type']:18} {f['geo']['L']:7.1f} "
              f"{f['prop']['P_n'] / 1e3:9.0f} {f['prop'].get('n_helices', 1):8d}")
