#!/usr/bin/env python3
"""
Générateur de profil de vitesse : on règle la vitesse du bateau en fonction du temps,
on voit la courbe, et on enregistre un .csv (t [s], v [m/s]) que lit interface_v1.py.

Le profil est une suite de paliers « pendant d secondes, viser la vitesse v » :
  - le bateau part de l'arrêt ; il rejoint chaque consigne en rampe, à l'accélération max ;
  - une fois la consigne atteinte, un bruit aléatoire est ajouté (sauf à l'arrêt) ;
  - le fichier sort au pas de temps choisi : en-tête « t,v », v avec 3 décimales.
Le graphe se met à jour à chaque frappe. « + » duplique un palier en dessous, « ✕ » le supprime.
"""
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# Paliers à l'ouverture : (durée [s], vitesse visée [m/s]) ; ceux de profil_vitesse_aleatoire.csv
PALIERS = [(550, 0), (215, 1.04), (1380, 3.16), (200, 0.54), (75, 0.81), (535, 1.81),
           (885, 4.0), (185, 0), (205, 1.43), (460, 0)]
# Réglages : clé -> (libellé, valeur par défaut)
REGLAGES = {"pas": ("Pas de temps [s]", 5.0),
            "acc": ("Accélération max [m/s²]", 0.05),
            "bruit": ("Bruit sur les paliers, écart-type [m/s]", 0.03),
            "graine": ("Graine du tirage aléatoire", 1)}


def generer(paliers, pas=5.0, acc=0.05, bruit=0.03, graine=1):
    """paliers : [(durée [s], vitesse visée [m/s]), ...] -> t [s], consigne [m/s], V [m/s]."""
    fins = np.cumsum([d for d, _ in paliers])                   # fin de chaque palier
    t = np.arange(int(fins[-1] / pas + 1e-9) + 1) * pas
    i = np.searchsorted(fins, t, side="right").clip(max=len(paliers) - 1)
    consigne = np.array([v for _, v in paliers], dtype=float)[i]
    dv = acc * pas                                              # variation max de vitesse par pas
    V = np.zeros(len(t))
    for k in range(1, len(t)):
        V[k] = V[k - 1] + max(-dv, min(dv, consigne[k] - V[k - 1]))
    alea = np.random.default_rng(graine).normal(0, bruit, len(t))
    sur_palier = np.isclose(V, consigne) & (consigne > 0)
    return t, consigne, np.where(sur_palier, V + alea, V).clip(min=0)


def ecrire_csv(chemin, t, V):
    """Même format que profil_vitesse_aleatoire.csv : t,v puis 0,0.000 ..."""
    with open(chemin, "w", newline="") as f:
        f.write("t,v\n")
        f.writelines(f"{ti:.10g},{vi:.3f}\n" for ti, vi in zip(t, V))


def texte(v):
    """Valeur écrite dans un champ : 213.84 plutôt que 213.84000000000003."""
    return f"{v:.10g}" if isinstance(v, float) else str(v)


def nombre(s, nom):
    try:
        return float(s.replace(",", "."))
    except ValueError:
        raise ValueError(f"Valeur illisible pour « {nom} » : « {s} »") from None


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Profil de vitesse")
        self.geometry("1250x760")
        self.lignes = []   # une ligne par palier : [champ durée, champ vitesse, libellé début → fin, +, ✕]

        ttk.Label(self, text="Profil de vitesse du bateau", font=("", 15, "bold")).pack(anchor="w", padx=12, pady=(10, 0))
        barre = ttk.Frame(self, padding=8)
        barre.pack(side="bottom", fill="x")
        ttk.Button(barre, text="Enregistrer le .csv  →", command=self.enregistrer).pack(side="right")
        self.l_etat = ttk.Label(barre)
        self.l_etat.pack(side="left")
        gauche, droite = ttk.Frame(self, padding=8), ttk.Frame(self, padding=8)
        gauche.pack(side="left", fill="y")
        droite.pack(side="left", fill="both", expand=True)

        fig = Figure(figsize=(7, 4), constrained_layout=True)
        self.ax = fig.subplots()
        self.canvas = FigureCanvasTkAgg(fig, droite)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        c = ttk.LabelFrame(gauche, text="Réglages", padding=6)
        c.pack(fill="x", pady=4)
        self.reglages = {}
        for i, (k, (lib, defaut)) in enumerate(REGLAGES.items()):
            ttk.Label(c, text=lib).grid(row=i, column=0, sticky="w")
            self.reglages[k] = self.champ(c, defaut)
            self.reglages[k].grid(row=i, column=1, padx=4, pady=1)
        ttk.Button(c, text="Nouveau tirage du bruit", command=self.nouveau_tirage).grid(
            row=len(REGLAGES), column=0, columnspan=2, sticky="ew", pady=(4, 0))

        c = ttk.LabelFrame(gauche, text="Paliers : pendant … s, viser … m/s", padding=6)
        c.pack(fill="x", pady=4)
        self.zone = ttk.Frame(c)
        self.zone.pack(fill="x")
        for j, titre in enumerate(("Durée [s]", "Vitesse [m/s]", "de … à … [s]")):
            ttk.Label(self.zone, text=titre).grid(row=0, column=j, sticky="w", padx=2)
        ttk.Button(c, text="+ Ajouter un palier à la fin", command=self.ajouter).pack(fill="x", pady=(6, 0))
        for d, v in PALIERS:
            self.ajouter(d, v)

    def report_callback_exception(self, exc, val, tb):   # toute erreur -> fenêtre + console
        traceback.print_exception(exc, val, tb)
        messagebox.showerror("Erreur", f"{exc.__name__} : {val}")

    def champ(self, parent, valeur, largeur=9):
        e = ttk.Entry(parent, width=largeur)
        e.insert(0, texte(valeur))
        e.bind("<KeyRelease>", lambda ev: self.actualiser())
        return e

    # ── paliers ───────────────────────────────────────────────────────────────
    def ajouter(self, d=300, v=2, position=None):
        z = self.zone
        ligne = [self.champ(z, d), self.champ(z, v), ttk.Label(z, foreground="grey", width=16)]
        ligne += [ttk.Button(z, text="+", width=2, command=lambda: self.ajouter(
                      ligne[0].get(), ligne[1].get(), self.lignes.index(ligne) + 1)),
                  ttk.Button(z, text="✕", width=2, command=lambda: self.supprimer(ligne))]
        self.lignes.insert(len(self.lignes) if position is None else position, ligne)
        self.placer()

    def supprimer(self, ligne):
        if len(self.lignes) > 1:
            for w in ligne:
                w.destroy()
            self.lignes.remove(ligne)
            self.placer()

    def placer(self):
        for i, ligne in enumerate(self.lignes):
            for j, w in enumerate(ligne):
                w.grid(row=i + 1, column=j, padx=2, pady=1, sticky="w")
        self.actualiser()

    # ── lecture, courbe, fichier ──────────────────────────────────────────────
    def lire(self):
        r = {k: nombre(e.get(), REGLAGES[k][0]) for k, e in self.reglages.items()}
        r["graine"] = int(r["graine"])
        if r["pas"] <= 0 or r["acc"] <= 0 or r["bruit"] < 0:
            raise ValueError("Le pas et l'accélération doivent être > 0, le bruit ≥ 0.")
        paliers = [(nombre(l[0].get(), f"durée du palier {i + 1}"), nombre(l[1].get(), f"vitesse du palier {i + 1}"))
                   for i, l in enumerate(self.lignes)]
        if any(d <= 0 for d, _ in paliers) or any(v < 0 for _, v in paliers):
            raise ValueError("Les durées doivent être > 0 et les vitesses ≥ 0.")
        return paliers, r

    def actualiser(self):
        try:
            paliers, r = self.lire()
        except ValueError as e:   # saisie en cours : on le signale sans fenêtre
            self.l_etat.configure(text=str(e), foreground="red")
            return
        t, consigne, V = generer(paliers, **r)
        debut = 0.0
        for ligne, (d, _) in zip(self.lignes, paliers):
            ligne[2].configure(text=f"{texte(debut)} → {texte(debut + d)}")
            debut += d
        ax = self.ax
        ax.clear()
        ax.plot(t / 60, consigne, "--", color="grey", lw=1, label="consigne")
        ax.plot(t / 60, V, label="vitesse du bateau")
        ax.set_xlabel("t [min]")
        ax.set_ylabel("V [m/s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        self.canvas.draw_idle()
        self.l_etat.configure(foreground="grey", text=f"{debut / 60:.1f} min, {len(t)} points, "
                                                      f"V max {V.max():.2f} m/s".replace(".", ","))

    def nouveau_tirage(self):
        e = self.reglages["graine"]
        g = int(nombre(e.get(), "graine")) + 1
        e.delete(0, "end")
        e.insert(0, str(g))
        self.actualiser()

    def enregistrer(self):
        paliers, r = self.lire()   # saisie illisible -> fenêtre d'erreur
        t, _, V = generer(paliers, **r)
        chemin = filedialog.asksaveasfilename(title="Enregistrer le profil de vitesse", defaultextension=".csv",
                                              initialfile="profil_vitesse.csv", filetypes=[("Fichiers CSV", "*.csv")])
        if chemin:
            ecrire_csv(chemin, t, V)
            self.l_etat.configure(foreground="", text=f"Enregistré : {chemin}")


if __name__ == "__main__":
    App().mainloop()