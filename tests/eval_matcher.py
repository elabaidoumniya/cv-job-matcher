"""Évaluation de compute_match : scores obtenus vs jugement humain.

Étape 1 : python -m tests.eval_matcher --init
          -> crée tests/jugement_humain.csv (couples CV x offre, SANS scores)
Étape 2 : ouvre le CSV et remplis la colonne jugement_humain (0 à 100)
Étape 3 : python -m tests.eval_matcher
          -> calcule les scores, l'écart, et met à jour le CSV
"""
import csv
import sys
from pathlib import Path

import numpy as np

from src.extractor import extract_profile
from src.matcher import compute_match

FIX = Path(__file__).parent / "fixtures"
OUT = Path(__file__).parent / "jugement_humain.csv"
FIELDS = ["cv", "offre", "jugement_humain", "score", "ecart", "matched", "missing"]


def lire(nom):
    return (FIX / nom).read_text(encoding="utf-8")


def ecrire(rows):
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter=";")
        w.writeheader()
        w.writerows(rows)


def init():
    if OUT.exists():
        print(f"{OUT.name} existe déjà : je ne l'écrase pas.")
        return
    cvs = sorted(p.name for p in FIX.glob("cv*.txt"))
    offres = sorted(p.name for p in FIX.glob("offre*.txt"))
    rows = [{"cv": c, "offre": o} for c in cvs for o in offres]
    ecrire(rows)
    print(f"{len(rows)} couples écrits dans {OUT.name}.")
    print("Remplis maintenant la colonne jugement_humain (0 à 100).")


def evaluer():
    with open(OUT, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))

    profils = {}  # on ne calcule chaque profil qu'une fois
    ecarts, humains, scores = [], [], []

    for r in rows:
        cv_text, job_text = lire(r["cv"]), lire(r["offre"])
        for nom, txt in ((r["cv"], cv_text), (r["offre"], job_text)):
            if nom not in profils:
                profils[nom] = extract_profile(txt)

        res = compute_match(profils[r["cv"]], profils[r["offre"]], cv_text, job_text)
        r["score"] = res["score"]
        r["matched"] = ", ".join(res["matched"])
        r["missing"] = ", ".join(res["missing"])

        jug = (r.get("jugement_humain") or "").strip().replace(",", ".")
        if jug:
            r["ecart"] = round(res["score"] - float(jug), 1)
            ecarts.append(abs(r["ecart"]))
            humains.append(float(jug))
            scores.append(res["score"])
        else:
            r["ecart"] = ""

    ecrire(rows)

    print(f"{'CV':28}{'Offre':28}{'Humain':>8}{'Score':>8}{'Ecart':>8}")
    for r in rows:
        print(f"{r['cv']:28}{r['offre']:28}{r['jugement_humain']:>8}{r['score']:>8}{r['ecart']:>8}")

    if ecarts:
        print(f"\nEcart absolu moyen : {np.mean(ecarts):.1f} points")
    if len(humains) >= 3:
        print(f"Corrélation score / humain : {np.corrcoef(humains, scores)[0, 1]:.2f}")


if __name__ == "__main__":
    if "--init" in sys.argv:
        init()
    elif not OUT.exists():
        print("Lance d'abord : python -m tests.eval_matcher --init")
    else:
        evaluer()