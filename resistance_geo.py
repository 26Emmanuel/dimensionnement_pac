"""
Résistance à l'avancement d'un navire, méthode de Holtrop & Mennen (1982),
avec en option la révision de Holtrop (1984).

    R_total = R_F·(1 + k1) + R_APP + R_W + R_B + R_TR + R_A

Unités SI (m, m², m³, m/s, N, W). lcb en % de L, positif vers l'avant.
"""

import math

KNOT = 0.514444  # 1 nœud en m/s

""" PRISE EN COMPTE DES APPENDAGES """

# Valeurs typiques de 1 + k2 (Holtrop & Mennen 1982).
# Quand l'article donne une fourchette, on prend le milieu.
K2_TYPICAL = {
    "rudder_behind_skeg": 1.75,          # safran derrière un skeg : 1.5–2.0
    "rudder_behind_stern": 1.4,          # safran derrière l'étambot : 1.3–1.5
    "twin_screw_balance_rudders": 2.8,   # safrans compensés (bi-hélice)
    "shaft_brackets": 3.0,               # chaises d'arbre
    "skeg": 1.75,                        # skeg : 1.5–2.0
    "strut_bossings": 3.0,               # bossages sur bras
    "hull_bossings": 2.0,                # bossages de coque
    "shafts": 3.0,                       # arbres : 2.0–4.0
    "stabilizer_fins": 2.8,              # ailerons stabilisateurs
    "dome": 2.7,                         # dôme sonar
    "bilge_keels": 1.4,                  # quilles de roulis
}


class Appendage:
    """Appendice de coque (safran, quille de roulis...).

    area         surface mouillée [m²] (pour un safran, compter les 2 faces)
    one_plus_k2  facteur de forme 1 + k2 [-] (voir K2_TYPICAL)
    name         nom libre, pour l'affichage
    """

    def __init__(self, area, one_plus_k2, name=""):
        self.area = area
        self.one_plus_k2 = one_plus_k2
        self.name = name


def typical_appendage(kind, area):
    """Crée un appendice avec la valeur typique de 1 + k2 de K2_TYPICAL.
    Exemple : typical_appendage("bilge_keels", 30)"""
    return Appendage(area, K2_TYPICAL[kind], kind)





"""MODÉLISATION DU BATEAU"""
class Boatgeo:
    """Navire à déplacement et sa résistance à l'avancement.

    Les grandeurs géométriques sont calculées à la création. set_speed(V)
    calcule ensuite les résistances et les range en attributs (R_F, R_W,
    R_total...). Chaque attribut X est calculé par la méthode calc_X.

    Domaine de validité indicatif : Fn ≤ 0.45 (méthode 1982),
    0.55 ≤ C_P ≤ 0.85, 3.9 ≤ L/B ≤ 9.5, 2.1 ≤ B/T ≤ 4.0.

    Paramètres
    ----------
    L, B        longueur et largeur à la flottaison [m]
    T_A, T_F    tirants d'eau arrière et avant [m]
    volume      volume de carène ∇ [m³]
    lcb         centre de carène, en % de L, positif vers l'avant [%]
    C_M, C_WP   coefficients de maître-couple et de flottaison [-] ;
                estimés à partir de C_B s'ils valent None
    A_BT, h_B   aire du bulbe à l'étrave [m²] et hauteur de son centre
                au-dessus de la quille [m] (0 si pas de bulbe)
    A_T         aire immergée du tableau arrière à l'arrêt [m²] (0 si aucun)
    C_stern     forme de l'arrière : −25 pram, −10 en V, 0 normal, +10 en U
    S, i_E      surface mouillée [m²] et demi-angle d'entrée [°] ;
                estimés par la méthode s'ils valent None
    appendages  liste d'Appendage
    d_thruster  diamètre du tunnel de propulseur d'étrave [m] (0 si aucun)
    C_BTO       coefficient du tunnel d'étrave, entre 0.003 et 0.012 [-]
    k_S         rugosité de coque [m] ; 150 µm est inclus dans C_A
    rho, nu, g  masse volumique [kg/m³], viscosité cinématique [m²/s],
                pesanteur [m/s²]
    method      "1982" (défaut) ou "1984" (plus fiable si Fn > 0.4)
    """

    def __init__(self, L, B, T_A, T_F, volume, lcb, C_M=None, C_WP=None,
                 A_BT=0.0, h_B=0.0, A_T=0.0, C_stern=0.0, S=None, i_E=None,
                 appendages=None, d_thruster=0.0, C_BTO=0.003, k_S=150e-6,
                 rho=1025.0, nu=1.1883e-6, g=9.81, method="1982"):
        # Données
        self.L = L
        self.B = B
        self.T_A = T_A
        self.T_F = T_F
        self.volume = volume
        self.lcb = lcb
        self.A_BT = A_BT
        self.h_B = h_B
        self.A_T = A_T
        self.C_stern = C_stern
        self.appendages = appendages if appendages is not None else []
        self.d_thruster = d_thruster
        self.C_BTO = C_BTO
        self.k_S = k_S
        self.rho = rho
        self.nu = nu
        self.g = g
        self.method = method

        # Géométrie (l'ordre compte)
        self.T = (T_A + T_F) / 2
        self.C_B = self.calc_C_B()
        self.C_M = C_M if C_M is not None else self.calc_C_M()
        self.C_WP = C_WP if C_WP is not None else self.calc_C_WP()
        self.C_P = self.calc_C_P()
        self.L_R = self.calc_L_R()
        self.S = S if S is not None else self.calc_S()
        self.i_E = i_E if i_E is not None else self.calc_i_E()

        # Facteurs de forme
        self.c12 = self.calc_c12()
        self.c13 = self.calc_c13()
        self.c14 = self.calc_c14()
        self.one_plus_k1 = self.calc_one_plus_k1()
        self.S_APP = self.calc_S_APP()
        self.one_plus_k2 = self.calc_one_plus_k2()

        # Coefficients de la résistance de vagues
        self.c7 = self.calc_c7()
        self.c1 = self.calc_c1()
        self.c3 = self.calc_c3()
        self.c2 = self.calc_c2()
        self.c5 = self.calc_c5()
        self.c15 = self.calc_c15()
        self.c16 = self.calc_c16()
        self.m1 = self.calc_m1()
        self.lam = self.calc_lam()
        self.c17 = self.calc_c17()
        self.m3 = self.calc_m3()

        # Bulbe et corrélation
        self.P_B = self.calc_P_B()
        self.c4 = self.calc_c4()
        self.C_A = self.calc_C_A()
        self.delta_C_A = self.calc_delta_C_A()

    # ------------------------------------------------------------------
    # CALCULS DES GRANDEURS
    # ------------------------------------------------------------------

    def R_total(self, V):
        """Résistance totale [N] à la vitesse V [m/s]."""
        Fn = self.calc_Fn(V=V)
        C_F = self.calc_C_F(Re=self.calc_Re(V))
        c6 = self.calc_c6(Fn_T=self.calc_Fn_T(V))
        return self.calc_R_total(R_F=self.calc_R_F(V, C_F),
                                 R_APP=self.calc_R_APP(V, C_F),
                                 R_W=self.calc_R_W(Fn),
                                 R_B=self.calc_R_B(self.calc_Fn_i(V)),
                                 R_TR=self.calc_R_TR(V, c6),
                                 R_A=self.calc_R_A(V))

    def P_E(self, V):
        """Puissance effective [W] à la vitesse V [m/s].  P_E = R_total·V"""
        return self.R_total(V) * V

    def resistances(self, V):
        """Toutes les grandeurs dépendant de la vitesse V [m/s], dans un
        dictionnaire (pour l'affichage et le débogage)."""
        r = {}
        r["V"] = V
        r["Fn"] = self.calc_Fn(V)
        r["Re"] = self.calc_Re(V)
        r["C_F"] = self.calc_C_F(r["Re"])
        r["R_F"] = self.calc_R_F(V, r["C_F"])
        r["R_APP"] = self.calc_R_APP(V, r["C_F"])
        r["R_W"] = self.calc_R_W(r["Fn"])
        r["Fn_i"] = self.calc_Fn_i(V)
        r["R_B"] = self.calc_R_B(r["Fn_i"])
        r["Fn_T"] = self.calc_Fn_T(V)
        r["c6"] = self.calc_c6(r["Fn_T"])
        r["R_TR"] = self.calc_R_TR(V, r["c6"])
        r["R_A"] = self.calc_R_A(V)
        r["R_total"] = self.calc_R_total(r["R_F"], r["R_APP"], r["R_W"],
                                         r["R_B"], r["R_TR"], r["R_A"])
        r["P_E"] = r["R_total"] * V
        return r

    # ------------------------------------------------------------------
    # Géométrie
    # ------------------------------------------------------------------
    def calc_C_B(self):
        """Coefficient de bloc [-] : remplissage de la boîte L×B×T.
        C_B = ∇ / (L·B·T)"""
        return self.volume / (self.L * self.B * self.T)

    def calc_C_M(self):
        """Coefficient de maître-couple estimé [-].
        C_M ≈ 1 / (1 + (1 − C_B)^3.5)"""
        return 1 / (1 + (1 - self.C_B) ** 3.5)

    def calc_C_WP(self):
        """Coefficient de flottaison estimé [-].
        C_WP ≈ (1 + 2·C_B) / 3"""
        return (1 + 2 * self.C_B) / 3

    def calc_C_P(self):
        """Coefficient prismatique [-] : répartition du volume en longueur.
        C_P = C_B / C_M"""
        return self.C_B / self.C_M

    def calc_L_R(self):
        """Longueur de l'arrière-corps [m], là où la carène se referme.
        L_R = L·(1 − C_P + 0.06·C_P·lcb / (4·C_P − 1))"""
        C_P = self.C_P
        return self.L * (1 - C_P + 0.06 * C_P * self.lcb / (4 * C_P - 1))

    def calc_S(self):
        """Surface mouillée estimée de la coque nue [m²].
        S = L·(2T + B)·√C_M·(0.453 + 0.4425·C_B − 0.2862·C_M
            − 0.003467·B/T + 0.3696·C_WP) + 2.38·A_BT/C_B"""
        L, B, T = self.L, self.B, self.T
        return (L * (2 * T + B) * math.sqrt(self.C_M)
                * (0.453 + 0.4425 * self.C_B - 0.2862 * self.C_M
                   - 0.003467 * B / T + 0.3696 * self.C_WP)
                + 2.38 * self.A_BT / self.C_B)

    def calc_i_E(self):
        """Demi-angle d'entrée estimé [°] : angle de la flottaison à l'étrave.
        i_E = 1 + 89·exp(−(L/B)^0.80856·(1 − C_WP)^0.30484
              ·(1 − C_P − 0.0225·lcb)^0.6367·(L_R/B)^0.34574
              ·(100·∇/L³)^0.16302)"""
        x = ((self.L / self.B) ** 0.80856
             * (1 - self.C_WP) ** 0.30484
             * (1 - self.C_P - 0.0225 * self.lcb) ** 0.6367
             * (self.L_R / self.B) ** 0.34574
             * (100 * self.volume / self.L ** 3) ** 0.16302)
        return 1 + 89 * math.exp(-x)

    # ------------------------------------------------------------------
    # Facteurs de forme
    # ------------------------------------------------------------------
    def calc_c12(self):
        """Coefficient c12 [-], fonction de T/L.
        (T/L)^0.2228446 si T/L > 0.05 ;
        48.20·(T/L − 0.02)^2.078 + 0.479948 si 0.02 < T/L ≤ 0.05 ;
        0.479948 sinon"""
        r = self.T / self.L
        if r > 0.05:
            return r ** 0.2228446
        if r > 0.02:
            return 48.20 * (r - 0.02) ** 2.078 + 0.479948
        return 0.479948

    def calc_c13(self):
        """Coefficient c13 [-] (méthode 1982) : effet de la forme de l'arrière.
        c13 = 1 + 0.003·C_stern"""
        return 1 + 0.003 * self.C_stern

    def calc_c14(self):
        """Coefficient c14 [-] (méthode 1984) : effet de la forme de l'arrière.
        c14 = 1 + 0.011·C_stern"""
        return 1 + 0.011 * self.C_stern

    def calc_one_plus_k1(self):
        """Facteur de forme de la coque [-] : surcroît de frottement dû à la
        forme 3D (survitesses, décollement à l'arrière).
        1982 : 1 + k1 = c13·(0.93 + c12·(B/L_R)^0.92497·(0.95 − C_P)^−0.521448
                        ·(1 − C_P + 0.0225·lcb)^0.6906)
        1984 : 1 + k1 = 0.93 + 0.487118·c14·(B/L)^1.06806·(T/L)^0.46106
                        ·(L/L_R)^0.121563·(L³/∇)^0.36486·(1 − C_P)^−0.604247"""
        L, B, T, C_P = self.L, self.B, self.T, self.C_P
        if self.method == "1984":
            return 0.93 + 0.487118 * self.c14 * (
                (B / L) ** 1.06806 * (T / L) ** 0.46106
                * (L / self.L_R) ** 0.121563
                * (L ** 3 / self.volume) ** 0.36486
                * (1 - C_P) ** -0.604247)
        return self.c13 * (0.93 + self.c12
                           * (B / self.L_R) ** 0.92497
                           * (0.95 - C_P) ** -0.521448
                           * (1 - C_P + 0.0225 * self.lcb) ** 0.6906)

    def calc_S_APP(self):
        """Surface mouillée totale des appendices [m²]."""
        return sum(a.area for a in self.appendages)

    def calc_one_plus_k2(self):
        """Facteur de forme équivalent des appendices [-], moyenne des 1 + k2
        pondérée par les surfaces (0 sans appendice)."""
        if self.S_APP == 0:
            return 0.0
        return sum(a.area * a.one_plus_k2 for a in self.appendages) / self.S_APP

    # ------------------------------------------------------------------
    # Coefficients de la résistance de vagues
    # ------------------------------------------------------------------
    def calc_c7(self):
        """Coefficient c7 [-], fonction de B/L.
        0.229577·(B/L)^0.33333 si B/L < 0.11 ; B/L si B/L ≤ 0.25 ;
        0.5 − 0.0625·L/B sinon"""
        r = self.B / self.L
        if r < 0.11:
            return 0.229577 * r ** 0.33333
        if r <= 0.25:
            return r
        return 0.5 - 0.0625 * self.L / self.B

    def calc_c1(self):
        """Coefficient c1 [-] : effet de la largeur, du tirant d'eau et de l'étrave.
        c1 = 2223105·c7^3.78613·(T/B)^1.07961·(90 − i_E)^−1.37565"""
        return (2223105 * self.c7 ** 3.78613
                * (self.T / self.B) ** 1.07961
                * (90 - self.i_E) ** -1.37565)

    def calc_c3(self):
        """Coefficient c3 [-] : importance du bulbe.
        c3 = 0.56·A_BT^1.5 / (B·T·(0.31·√A_BT + T_F − h_B))"""
        return 0.56 * self.A_BT ** 1.5 / (
            self.B * self.T * (0.31 * math.sqrt(self.A_BT) + self.T_F - self.h_B))

    def calc_c2(self):
        """Coefficient c2 [-] : réduction des vagues par le bulbe (1 sans bulbe).
        c2 = exp(−1.89·√c3)"""
        return math.exp(-1.89 * math.sqrt(self.c3))

    def calc_c5(self):
        """Coefficient c5 [-] : réduction des vagues par le tableau immergé.
        c5 = 1 − 0.8·A_T / (B·T·C_M)"""
        return 1 - 0.8 * self.A_T / (self.B * self.T * self.C_M)

    def calc_c15(self):
        """Coefficient c15 [-], fonction de L³/∇.
        −1.69385 si L³/∇ ≤ 512 ;
        −1.69385 + (L/∇^(1/3) − 8)/2.36 si L³/∇ ≤ 1726.91 ; 0 sinon"""
        x = self.L ** 3 / self.volume
        if x <= 512:
            return -1.69385
        if x <= 1726.91:
            return -1.69385 + (self.L / self.volume ** (1 / 3) - 8) / 2.36
        return 0.0

    def calc_c16(self):
        """Coefficient c16 [-], fonction de C_P.
        8.07981·C_P − 13.8673·C_P² + 6.984388·C_P³ si C_P < 0.80 ;
        1.73014 − 0.7067·C_P sinon"""
        C_P = self.C_P
        if C_P < 0.80:
            return 8.07981 * C_P - 13.8673 * C_P ** 2 + 6.984388 * C_P ** 3
        return 1.73014 - 0.7067 * C_P

    def calc_m1(self):
        """Exposant m1 [-] de la résistance de vagues.
        m1 = 0.0140407·L/T − 1.75254·∇^(1/3)/L − 4.79323·B/L − c16"""
        return (0.0140407 * self.L / self.T
                - 1.75254 * self.volume ** (1 / 3) / self.L
                - 4.79323 * self.B / self.L
                - self.c16)

    def calc_lam(self):
        """Paramètre λ [-] : position des bosses et creux de R_W.
        λ = 1.446·C_P − 0.03·L/B si L/B < 12 ; 1.446·C_P − 0.36 sinon"""
        if self.L / self.B < 12:
            return 1.446 * self.C_P - 0.03 * self.L / self.B
        return 1.446 * self.C_P - 0.36

    def calc_c17(self):
        """Coefficient c17 [-] (méthode 1984, régime rapide Fn ≥ 0.55).
        c17 = 6919.3·C_M^−1.3346·(∇/L³)^2.00977·(L/B − 2)^1.40692"""
        return (6919.3 * self.C_M ** -1.3346
                * (self.volume / self.L ** 3) ** 2.00977
                * (self.L / self.B - 2) ** 1.40692)

    def calc_m3(self):
        """Exposant m3 [-] (méthode 1984, régime rapide Fn ≥ 0.55).
        m3 = −7.2035·(B/L)^0.326869·(T/B)^0.605375"""
        return -7.2035 * (self.B / self.L) ** 0.326869 * (self.T / self.B) ** 0.605375

    # ------------------------------------------------------------------
    # Bulbe et corrélation
    # ------------------------------------------------------------------
    def calc_P_B(self):
        """Émergence du bulbe [-] : grand quand le bulbe est près de la surface.
        P_B = 0.56·√A_BT / (T_F − 1.5·h_B)"""
        return 0.56 * math.sqrt(self.A_BT) / (self.T_F - 1.5 * self.h_B)

    def calc_c4(self):
        """Coefficient c4 [-] = min(T_F/L, 0.04)."""
        return min(self.T_F / self.L, 0.04)

    def calc_C_A(self):
        """Coefficient de corrélation modèle–navire [-] (rugosité de 150 µm,
        effets d'échelle).
        C_A = 0.006·(L + 100)^−0.16 − 0.00205
              + 0.003·√(L/7.5)·C_B⁴·c2·(0.04 − c4)"""
        return (0.006 * (self.L + 100) ** -0.16 - 0.00205
                + 0.003 * math.sqrt(self.L / 7.5) * self.C_B ** 4
                * self.c2 * (0.04 - self.c4))

    def calc_delta_C_A(self):
        """Correction de rugosité [-] si k_S > 150 µm (0 sinon).
        ΔC_A = (0.105·k_S^(1/3) − 0.005579) / L^(1/3)"""
        if self.k_S <= 150e-6:
            return 0.0
        return (0.105 * self.k_S ** (1 / 3) - 0.005579) / self.L ** (1 / 3)

    # ------------------------------------------------------------------
    # Grandeurs dépendant de la vitesse
    # ------------------------------------------------------------------
    def calc_Fn(self,V):
        """Nombre de Froude [-] : gouverne les vagues.  Fn = V / √(g·L)"""
        return V / math.sqrt(self.g * self.L)

    def calc_Re(self, V):
        """Nombre de Reynolds [-] : gouverne le frottement.  Re = V·L / ν"""
        return V * self.L / self.nu

    def calc_C_F(self, Re):
        """Coefficient de frottement ITTC‑1957 [-] (0 à l'arrêt).
        C_F = 0.075 / (log10(Re) − 2)²"""
        if Re == 0:
            return 0.0
        return 0.075 / (math.log10(Re) - 2) ** 2

    def calc_R_F(self, V, C_F):
        """Frottement [N] : celui d'une plaque plane de même surface mouillée.
        R_F = ½·ρ·V²·S·C_F"""
        return 0.5 * self.rho * V ** 2 * self.S * C_F

    def calc_R_APP(self, V, C_F):
        """Appendices [N] : leur frottement, plus le tunnel d'étrave.
        R_APP = ½·ρ·V²·S_APP·(1 + k2)·C_F + ρ·V²·π·d²·C_BTO"""
        R_app = 0.5 * self.rho * V ** 2 * self.S_APP * self.one_plus_k2 * C_F
        R_thruster = self.rho * V ** 2 * math.pi * self.d_thruster ** 2 * self.C_BTO
        return R_app + R_thruster

    def calc_m2(self, Fn):
        """Coefficient m2 [-] (méthode 1982) : amplitude des oscillations de R_W.
        m2 = c15·C_P²·exp(−0.1·Fn⁻²)"""
        return self.c15 * self.C_P ** 2 * math.exp(-0.1 * Fn ** -2)

    def calc_m4(self, Fn):
        """Coefficient m4 [-] (méthode 1984) : remplace m2.
        m4 = 0.4·c15·exp(−0.034·Fn^−3.29)"""
        return 0.4 * self.c15 * math.exp(-0.034 * Fn ** -3.29)

    def calc_R_W_1982(self, Fn):
        """Vagues [N], méthode 1982, au Froude Fn.
        R_W = c1·c2·c5·ρ·g·∇·exp(m1·Fn^−0.9 + m2·cos(λ·Fn⁻²))"""
        return (self.c1 * self.c2 * self.c5 * self.rho * self.g * self.volume
                * math.exp(self.m1 * Fn ** -0.9
                           + self.calc_m2(Fn) * math.cos(self.lam * Fn ** -2)))

    def calc_R_W_A(self, Fn):
        """Vagues [N], méthode 1984, régime lent (Fn ≤ 0.40).
        R_W-A = c1·c2·c5·ρ·g·∇·exp(m1·Fn^−0.9 + m4·cos(λ·Fn⁻²))"""
        return (self.c1 * self.c2 * self.c5 * self.rho * self.g * self.volume
                * math.exp(self.m1 * Fn ** -0.9
                           + self.calc_m4(Fn) * math.cos(self.lam * Fn ** -2)))

    def calc_R_W_B(self, Fn):
        """Vagues [N], méthode 1984, régime rapide (Fn ≥ 0.55).
        R_W-B = c17·c2·c5·ρ·g·∇·exp(m3·Fn^−0.9 + m4·cos(λ·Fn⁻²))"""
        return (self.c17 * self.c2 * self.c5 * self.rho * self.g * self.volume
                * math.exp(self.m3 * Fn ** -0.9
                           + self.calc_m4(Fn) * math.cos(self.lam * Fn ** -2)))

    def calc_R_W(self, Fn):
        """Vagues [N] : énergie emportée par les vagues créées par la coque.
        1982 : calc_R_W_1982(Fn).
        1984 : R_W-A si Fn ≤ 0.40, R_W-B si Fn ≥ 0.55, et entre les deux
               R_W-A(0.40) + (10·Fn − 4)/1.5·(R_W-B(0.55) − R_W-A(0.40))"""
        if Fn == 0:
            return 0.0
        if self.method == "1982":
            return self.calc_R_W_1982(Fn)
        if Fn <= 0.40:
            return self.calc_R_W_A(Fn)
        if Fn >= 0.55:
            return self.calc_R_W_B(Fn)
        R_a = self.calc_R_W_A(0.40)
        R_b = self.calc_R_W_B(0.55)
        return R_a + (10 * Fn - 4) * (R_b - R_a) / 1.5

    def calc_Fn_i(self, V):
        """Froude basé sur l'immersion du bulbe [-].
        Fn_i = V / √(g·(T_F − h_B − 0.25·√A_BT) + 0.15·V²)"""
        return V / math.sqrt(
            self.g * (self.T_F - self.h_B - 0.25 * math.sqrt(self.A_BT))
            + 0.15 * V ** 2)

    def calc_R_B(self, Fn_i):
        """Bulbe [N] : pénalité quand le bulbe est près de la surface (0 sans bulbe).
        R_B = 0.11·exp(−3·P_B⁻²)·Fn_i³·A_BT^1.5·ρ·g / (1 + Fn_i²)"""
        if self.A_BT == 0:
            return 0.0
        return (0.11 * math.exp(-3 * self.P_B ** -2) * Fn_i ** 3
                * self.A_BT ** 1.5 * self.rho * self.g / (1 + Fn_i ** 2))

    def calc_Fn_T(self, V):
        """Froude basé sur l'immersion du tableau [-] (infini sans tableau).
        Fn_T = V / √(2·g·A_T / (B + B·C_WP))"""
        if self.A_T == 0:
            return math.inf
        return V / math.sqrt(2 * self.g * self.A_T / (self.B + self.B * self.C_WP))

    def calc_c6(self, Fn_T):
        """Coefficient c6 [-] : 0.2·(1 − 0.2·Fn_T) si Fn_T < 5, 0 sinon
        (au-delà, le tableau « sèche »)."""
        if Fn_T < 5:
            return 0.2 * (1 - 0.2 * Fn_T)
        return 0.0

    def calc_R_TR(self, V, c6):
        """Tableau immergé [N] : eau morte tourbillonnaire derrière le tableau.
        R_TR = ½·ρ·V²·A_T·c6"""
        return 0.5 * self.rho * V ** 2 * self.A_T * c6

    def calc_R_A(self, V):
        """Corrélation modèle–navire [N].  R_A = ½·ρ·V²·S·(C_A + ΔC_A)"""
        return 0.5 * self.rho * V ** 2 * self.S * (self.C_A + self.delta_C_A)

    def calc_R_total(self, R_F, R_APP, R_W, R_B, R_TR, R_A):
        """Résistance totale [N].
        R_total = R_F·(1 + k1) + R_APP + R_W + R_B + R_TR + R_A"""
        return (R_F * self.one_plus_k1 + R_APP + R_W
                + R_B + R_TR + R_A)

    def calc_R_total_naif(self, V, Fn, C_F):
        """Calcul naif de la resistance avec R_T = 1/2 S rho  V^2 C_T, ou C_T est indépendant de la vitesse"""
        if Fn < 0.25:
            C_R = 0.2 * C_F
        elif Fn >= 0.25:
            C_R = C_F
        else:
            C_R = 3 * C_F
        return 1/2 * self.rho * V ** 2 * self.S * (C_F + C_R)  # Estimation grossière de C_R qui dépend de Fn

    # ------------------------------------------------------------------
    # Outils
    # ------------------------------------------------------------------
    def speed_for_power(self, P_E, V_max=None):
        """Vitesse [m/s] pour laquelle la puissance effective R_total·V vaut P_E [W].
        Dichotomie entre 0 et V_max (par défaut, la vitesse à Fn = 0.5).
        Avec une puissance moteur P_B : P_E = η_D·η_S·P_B."""
        if V_max is None:
            V_max = 0.5 * math.sqrt(self.g * self.L)
        if self.P_E(V_max) < P_E:
            raise ValueError("Puissance non atteinte avant V_max : augmenter V_max.")
        V_low, V_high = 0.0, V_max
        for _ in range(60):
            V_mid = (V_low + V_high) / 2
            if self.P_E(V_mid) < P_E:
                V_low = V_mid
            else:
                V_high = V_mid
        return (V_low + V_high) / 2

    def summary(self, V):
        """Tableau récapitulatif des résistances à la vitesse V [m/s]."""
        r = self.resistances(V)
        return "\n".join([
            f"V = {V / KNOT:.2f} nœuds   Fn = {r['Fn']:.4f}   méthode {self.method}",
            f"C_B = {self.C_B:.4f}   C_P = {self.C_P:.4f}   S = {self.S:.1f} m²",
            f"Frottement R_F           {r['R_F'] / 1e3:10.2f} kN",
            f"Facteur de forme 1 + k1  {self.one_plus_k1:10.4f}",
            f"Appendices R_APP         {r['R_APP'] / 1e3:10.2f} kN",
            f"Vagues R_W               {r['R_W'] / 1e3:10.2f} kN",
            f"Bulbe R_B                {r['R_B'] / 1e3:10.2f} kN",
            f"Tableau R_TR             {r['R_TR'] / 1e3:10.2f} kN",
            f"Corrélation R_A          {r['R_A'] / 1e3:10.2f} kN",
            f"Résistance totale        {r['R_total'] / 1e3:10.2f} kN",
            f"Puissance effective P_E  {r['P_E'] / 1e3:10.0f} kW",
        ])