"""CHAINE DE PROPULSION de P_E à P_DC

    P_E --eta_H--> P_T --eta_O.eta_R--> P_D --eta_S--> P_B --eta_m--> P_el --eta_ond--> P_DC

Première approche simple :
  - w, t : Taylor et Danckwardt (à partir de C_B), ou donnés directement
  - eta_R : Holtrop (à partir de C_P et lcb), ou donné, ou 1
  - eta_O : valeur fixe
  - moteur et onduleur : modèles de pertes calés sur la fiche technique,
    le point de fonctionnement suivant la loi d'hélice (P_B = c P_n x^3)

Unités SI : puissances en W.
"""

class Boatprop:
    """Propulsion électrique : calcule P_DC [W] à partir de P_E [W]."""

    def __init__(self, P_n, n_helices=1, C_B=None, w=None, t=None, eta_O=0.60, C_P=None, lcb=None, AE_A0=0.55, p_sur_D=1.0, eta_R=None, eta_pal=0.98, eta_red=0.975, n_red=0, eta_n=0.95, part_joule=0.5, alpha=1.5, c=1.0, eta_ond_n=0.97, p0=0.005, beta=0.5,):
        # -------------------------------------------------------------
        # 2. Interaction coque - hélice (sillage, succion)
        # -------------------------------------------------------------
        self.n_helices = n_helices  # nombre d'hélices = nombre de moteurs
        self.C_B = C_B  # coefficient de bloc
        self.w = w if w is not None else self.calc_w()  # sillage
        self.t = t if t is not None else self.calc_t()  # succion
        self.eta_H = self.calc_eta_H()  # rendement de coque

        # -------------------------------------------------------------
        # 3. Hélice
        # -------------------------------------------------------------
        self.eta_O = eta_O  # rendement en eau libre
        self.C_P = C_P  # coefficient prismatique
        self.lcb = lcb  # centre de carène, % de L vers l'avant du milieu
        self.AE_A0 = AE_A0  # fraction de surface développée
        self.p_sur_D = p_sur_D  # rapport pas / diamètre
        self.eta_R = eta_R if eta_R is not None else self.calc_eta_R()  # rendement relatif de rotation
        self.eta_D = self.eta_H * self.eta_O * self.eta_R  # coefficient propulsif

        # -------------------------------------------------------------
        # 4. Ligne d'arbre
        # -------------------------------------------------------------
        self.eta_pal = eta_pal  # paliers, presse-étoupe
        self.eta_red = eta_red  # rendement d'un étage de réduction
        self.n_red = n_red  # nombre d'étages (0 = entraînement direct)
        self.eta_S = self.calc_eta_S()  # rendement de transmission

        # -------------------------------------------------------------
        # 5. Moteur électrique (par moteur)
        # -------------------------------------------------------------
        self.P_n = P_n  # puissance mécanique nominale [W]
        self.eta_n = eta_n  # rendement nominal
        self.part_joule = part_joule  # part des pertes nominales due au cuivre
        self.alpha = alpha  # exposant des pertes fer et mécaniques
        self.c = c  # couple hélice au régime nominal / couple nominal
        self.lam_J, self.lam_f = self.calc_lambdas()  # pertes nominales rapportées à P_n
        self.P_el_n = self.P_n / self.eta_n  # puissance électrique nominale [W]

        # -------------------------------------------------------------
        # 6. Onduleur (par onduleur)
        # -------------------------------------------------------------
        self.eta_ond_n = eta_ond_n  # rendement nominal
        self.p0 = p0  # consommation à vide / P_el nominale
        self.beta = beta  # part linéaire des pertes
        self.P_ond_n = self.P_el_n * (1 / self.eta_ond_n - 1)  # pertes nominales [W]
        self.P_0 = self.p0 * self.P_el_n  # consommation à vide [W]


    @classmethod
    def from_boatgeo(cls, boat, P_n, **kwargs):
        return cls(P_n, C_B=boat.C_B, C_P=boat.C_P, lcb=boat.lcb, **kwargs)

    # =================================================================
    # 2. Interaction coque - hélice
    # =================================================================
    def calc_w(self):
        """Sillage (Taylor), borné à 0 pour les carènes fines."""
        self._verifier_C_B()
        if self.n_helices == 1:
            return max(0.50 * self.C_B - 0.05, 0.0)
        return max(0.55 * self.C_B - 0.20, 0.0)

    def calc_t(self):
        """Succion (Danckwardt), bornée à 0 pour les carènes fines."""
        self._verifier_C_B()
        if self.n_helices == 1:
            return max(0.50 * self.C_B - 0.15, 0.0)
        return max(0.52 * self.C_B - 0.18, 0.0)

    def calc_eta_H(self):
        return (1 - self.t) / (1 - self.w)

    def _verifier_C_B(self):
        if self.C_B is None:
            raise ValueError("Donner C_B, ou bien w et t directement.")

    # =================================================================
    # 3. Hélice
    # =================================================================
    def calc_eta_R(self):
        """Rendement relatif de rotation (Holtrop) ; 1 si C_P ou lcb manque."""
        if self.C_P is None or self.lcb is None:
            return 1.0
        if self.n_helices == 1:
            return 0.9922 - 0.05908 * self.AE_A0 + 0.07424 * (self.C_P - 0.0225 * self.lcb)
        return 0.9737 + 0.111 * (self.C_P - 0.0225 * self.lcb) - 0.06325 * self.p_sur_D

    # =================================================================
    # 4. Ligne d'arbre
    # =================================================================
    def calc_eta_S(self):
        return self.eta_pal * self.eta_red ** self.n_red

    # =================================================================
    # 5. Moteur électrique
    # =================================================================
    def calc_lambdas(self):
        """Pertes Joule et fer + méca au nominal, rapportées à P_n."""
        lam_p = 1 / self.eta_n - 1
        return self.part_joule * lam_p, (1 - self.part_joule) * lam_p

    def point_moteur(self, P_B_moteur):
        """Régime réduit x et couple réduit q sur la courbe d'hélice (P_B = c P_n x^3)."""
        if P_B_moteur <= 0:
            return 0.0, 0.0
        x = (P_B_moteur / (self.c * self.P_n)) ** (1 / 3)
        return x, self.c * x ** 2

    def pertes_moteur(self, x, q):
        """Pertes Joule (en q^2) + fer et méca (en x^alpha) [W]."""
        return self.P_n * (self.lam_J * q ** 2 + self.lam_f * x ** self.alpha)

    # =================================================================
    # 6. Onduleur
    # =================================================================
    def pertes_onduleur(self, q):
        """Consommation à vide + part linéaire + part quadratique en courant (courant ~ q) [W]."""
        return self.P_0 + (self.P_ond_n - self.P_0) * (self.beta * q + (1 - self.beta) * q ** 2)

    # =================================================================
    # Chaîne complète
    # =================================================================

    def summary(self, P_E):
        """Toutes les puissances [W] et tous les rendements pour une puissance effective P_E [W]."""
        # 2-3. Hydrodynamique
        P_T = P_E / self.eta_H
        P_D = P_T / (self.eta_O * self.eta_R)

        # 4. Ligne d'arbre (puissance totale puis par moteur)
        P_B = P_D / self.eta_S
        P_B_moteur = P_B / self.n_helices

        # 5. Moteur
        x, q = self.point_moteur(P_B_moteur)
        P_el_moteur = P_B_moteur + self.pertes_moteur(x, q)

        # 6. Onduleur
        P_DC_moteur = P_el_moteur + self.pertes_onduleur(q)

        P_el = P_el_moteur * self.n_helices
        P_DC = P_DC_moteur * self.n_helices
        nan = float("nan")

        return {
            "P_E": P_E, "P_T": P_T, "P_D": P_D, "P_B": P_B, "P_el": P_el, "P_DC": P_DC,
            "eta_H": self.eta_H, "eta_O": self.eta_O, "eta_R": self.eta_R,
            "eta_D": self.eta_D, "eta_S": self.eta_S,
            "eta_m": P_B / P_el if P_el > 0 else nan,
            "eta_ond": P_el / P_DC if P_el > 0 else nan,
            "eta_tot": P_E / P_DC if P_DC > 0 else nan,
            "x": x, "q": q,
            "surcharge": x > 1,  # True : moteur au-delà de son point nominal
        }

    def p_dc(self, P_E):
        """Puissance demandée au bus continu [W] pour une puissance effective P_E [W]."""
        return self.summary(P_E)["P_DC"]