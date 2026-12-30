# =============================================================================
# PREDICT.PY — Prédiction sur de nouvelles images ECG (V2)
# =============================================================================
"""
Prédiction assistée par le modèle V2, avec garde-fous cliniques :

- prétraitement identique à celui de l'entraînement (letterbox + [0, 1]) ;
- probabilités **calibrées par température** (calibration ajustée sur le jeu
  de validation, cf. ``results/calibration.json``) ;
- **abstention** lorsque la probabilité maximale calibrée est inférieure au
  seuil ``Config.ABSTENTION_THRESHOLD`` (0,60 par défaut) ;
- messages volontairement prudents : ce programme est un **démonstrateur de
  recherche** et ne fournit **jamais** de diagnostic médical.

Usage :
    python predict.py chemin/vers/image.jpg
    python predict.py img1.jpg img2.jpg --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import matplotlib

matplotlib.use("Agg")  # sauvegarde de figures sans interface graphique
import matplotlib.pyplot as plt
import numpy as np

import keras

from config import Config
from model import SparseMacroF1, apply_temperature_to_probs, load_calibration
from preprocessing import ECGPreprocessor

DISCLAIMER = (
    "Démonstrateur de recherche — résultat non validé cliniquement — "
    "ne constitue pas un diagnostic médical."
)


class ECGPredictor:
    """Prédicteur ECG V2 (modèle .keras + calibration + abstention)."""

    def __init__(
        self,
        chemin_modele: Optional[Union[str, Path]] = None,
        chemin_calibration: Optional[Union[str, Path]] = None,
    ) -> None:
        self.config = Config
        self.preprocessor = ECGPreprocessor()

        if chemin_modele is None:
            chemin_modele = self.config.get_model_path()
        self.model_path = Path(chemin_modele)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {self.model_path}. "
                "Lancez d'abord `python train.py` (ou fournissez --model)."
            )
        self.model = keras.models.load_model(
            self.model_path, custom_objects={"SparseMacroF1": SparseMacroF1}
        )

        calibration_path = (
            Path(chemin_calibration)
            if chemin_calibration is not None
            else self.config.get_results_path(self.config.CALIBRATION_NAME)
        )
        calib = load_calibration(calibration_path)
        self.temperature: float = float(calib["temperature"])
        self.abstention_threshold: float = float(calib["abstention_threshold"])

    # ------------------------------------------------------------------ #
    # Prédiction
    # ------------------------------------------------------------------ #
    def predire_array(
        self,
        image: np.ndarray,
        deja_pretraitee: bool = False,
    ) -> dict:
        """Prédit à partir d'un tableau image (BGR, grise, ou prétraitée)."""
        if deja_pretraitee:
            img = image
            meta = None
        else:
            img, meta = self.preprocessor.pretraiter_avec_meta(image)

        batch = np.expand_dims(img.astype(np.float32), axis=0)
        probs_brutes = self.model.predict(batch, verbose=0)[0].astype(np.float64)
        probs = apply_temperature_to_probs(probs_brutes, self.temperature)

        idx = int(np.argmax(probs))
        classe = self.config.CLASSES[idx]
        confiance = float(probs[idx])
        incertain = bool(confiance < self.abstention_threshold)

        return {
            "classe": classe if not incertain else None,
            "classe_proposee": classe,
            "classe_libelle": self.config.CLASSES_FR.get(classe, classe),
            "classe_proposee_libelle": self.config.CLASSES_FR.get(classe, classe),
            "confiance": confiance,
            "incertain": incertain,
            "abstention": incertain,
            "probabilites": {
                cls: float(p) for cls, p in zip(self.config.CLASSES, probs)
            },
            "probabilites_array": probs,
            "probabilites_brutes_array": probs_brutes,
            "temperature": self.temperature,
            "seuil_abstention": self.abstention_threshold,
            "meta": meta.to_dict() if meta is not None else None,
        }

    def predire(
        self,
        chemin_image: Union[str, Path],
        afficher: bool = True,
        sauvegarder: Optional[Union[str, Path]] = None,
    ) -> Optional[dict]:
        """Prédit sur une image disque et affiche un compte-rendu prudent."""
        chemin_image = Path(chemin_image)
        if not chemin_image.exists():
            print(f"ERREUR : image introuvable : {chemin_image}", file=sys.stderr)
            return None
        image_originale = cv2.imread(str(chemin_image), cv2.IMREAD_COLOR)
        if image_originale is None:
            print(f"ERREUR : image illisible : {chemin_image}", file=sys.stderr)
            return None

        resultat = self.predire_array(image_originale)
        resultat["chemin"] = str(chemin_image)

        if afficher:
            self._afficher_resultat(chemin_image, resultat)

        if sauvegarder:
            img_traitee, _ = self.preprocessor.pretraiter_avec_meta(image_originale)
            self._visualiser_resultat(
                image_originale, img_traitee, resultat, Path(sauvegarder)
            )
        return resultat

    def predire_batch(
        self,
        liste_chemins: List[Union[str, Path]],
        afficher: bool = False,
        sauvegarder: Optional[Union[str, Path]] = None,
    ) -> List[dict]:
        """Prédit sur plusieurs images et retourne une liste de résultats."""
        resultats: List[dict] = []
        for i, chemin in enumerate(liste_chemins, 1):
            res = self.predire(chemin, afficher=False)
            if res is not None:
                resultat_complet = {"index": i, **res}
                resultats.append(resultat_complet)
        if afficher and resultats:
            self._afficher_tableau(resultats)
        if sauvegarder and resultats:
            self._visualiser_batch(resultats, Path(sauvegarder))
        return resultats

    # ------------------------------------------------------------------ #
    # Affichage console
    # ------------------------------------------------------------------ #
    def _afficher_resultat(self, chemin: Path, resultat: dict) -> None:
        print("\n" + "=" * 70)
        print("PRÉDICTION — DÉMONSTRATEUR DE RECHERCHE")
        print("=" * 70)
        print(f"Image : {chemin}")
        print(f"Température de calibration : {resultat['temperature']:.4f} | "
              f"seuil d'abstention : {resultat['seuil_abstention']:.2f}")
        print("\nProbabilités calibrées par classe :")
        probs = resultat["probabilites_array"]
        for i, (cls, p) in enumerate(zip(self.config.CLASSES, probs)):
            curseur = "->" if i == int(np.argmax(probs)) else "  "
            barre = "█" * int(round(float(p) * 40))
            libelle = self.config.CLASSES_FR.get(cls, cls)
            print(f"  {curseur} {libelle:42s} {p:6.2%} {barre}")

        print("\nConclusion :")
        if resultat["abstention"]:
            print(f"  ABSTENTION — le modèle ne se prononce pas "
                  f"(confiance {resultat['confiance']:.1%} < seuil "
                  f"{resultat['seuil_abstention']:.0%}).")
            print("  classe la plus probable malgré tout : "
                  f"{resultat['classe_proposee_libelle']} "
                  f"({resultat['confiance']:.1%}).")
        else:
            print(f"  Hypothèse la plus probable : {resultat['classe_libelle']} "
                  f"(confiance calibrée {resultat['confiance']:.1%}).")
        print(f"\nAVERTISSEMENT : {DISCLAIMER}")

    def _afficher_tableau(self, resultats: List[dict]) -> None:
        print("\n" + "=" * 70)
        print("RÉSUMÉ DES PRÉDICTIONS")
        print("=" * 70)
        for r in resultats:
            statut = "ABSTENTION" if r["abstention"] else "hypothèse"
            print(f"{r['index']:2d}. {Path(r['chemin']).name:40s} "
                  f"{r['classe_proposee']:15s} {r['confiance']:6.1%} [{statut}]")
        print(f"\nAVERTISSEMENT : {DISCLAIMER}")

    # ------------------------------------------------------------------ #
    # Visualisation
    # ------------------------------------------------------------------ #
    def _visualiser_resultat(
        self,
        img_originale: np.ndarray,
        img_traitee: np.ndarray,
        resultat: dict,
        chemin_sortie: Path,
    ) -> None:
        fig = plt.figure(figsize=(16, 5))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.3])

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(cv2.cvtColor(img_originale, cv2.COLOR_BGR2RGB))
        ax1.set_title("Image ECG originale", fontsize=11, fontweight="bold")
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(img_traitee.squeeze(), cmap="gray")
        ax2.set_title("Prétraitement V2 (letterbox 224×224)", fontsize=11, fontweight="bold")
        ax2.axis("off")

        ax3 = fig.add_subplot(gs[0, 2])
        probs = resultat["probabilites_array"]
        classes = list(self.config.CLASSES)
        y_pos = np.arange(len(classes))
        couleurs = [
            "#c0392b" if (i == int(np.argmax(probs)) and not resultat["abstention"])
            else ("#e67e22" if i == int(np.argmax(probs)) else "#5d8aa8")
            for i in range(len(classes))
        ]
        ax3.barh(y_pos, probs * 100, color=couleurs)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels([self.config.CLASSES_FR.get(c, c) for c in classes], fontsize=8)
        ax3.set_xlabel("Probabilité calibrée (%)")
        ax3.set_xlim(0, 100)
        ax3.axvline(self.abstention_threshold * 100, color="black", linestyle="--",
                    linewidth=1, label=f"Seuil d'abstention ({self.abstention_threshold:.0%})")
        for i, p in enumerate(probs):
            ax3.text(min(float(p) * 100 + 1.5, 92), i, f"{p * 100:.1f}%", va="center", fontsize=8)
        ax3.legend(fontsize=7, loc="lower right")
        ax3.grid(axis="x", alpha=0.3)
        ax3.set_title("Probabilités calibrées", fontsize=11, fontweight="bold")

        if resultat["abstention"]:
            titre = (f"ABSTENTION — confiance {resultat['confiance']:.1%} < "
                     f"{resultat['seuil_abstention']:.0%} (plus probable : "
                     f"{resultat['classe_proposee']})")
        else:
            titre = (f"Hypothèse : {resultat['classe_proposee']} "
                     f"(confiance calibrée {resultat['confiance']:.1%})")
        fig.suptitle(titre + "\n" + DISCLAIMER, fontsize=10, fontweight="bold")
        plt.tight_layout()
        chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin_sortie, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _visualiser_batch(self, resultats: List[dict], chemin_sortie: Path) -> None:
        n = len(resultats)
        ncols = min(4, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4.2 * nrows))
        axes = np.asarray(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, r in zip(axes, resultats):
            img = cv2.imread(r["chemin"], cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            inp, _ = self.preprocessor.charger_image(r["chemin"])
            if inp is None:
                continue
            ax.imshow(inp.squeeze(), cmap="gray")
            if r["abstention"]:
                titre = f"ABSTENTION ({r['confiance']:.0%})\nplus probable : {r['classe_proposee']}"
                couleur = "darkorange"
            else:
                titre = f"{r['classe_proposee']} ({r['confiance']:.0%})"
                couleur = "darkgreen"
            ax.set_title(f"{Path(r['chemin']).name}\n{titre}", fontsize=8, color=couleur)
            ax.axis("off")
        fig.suptitle("Prédictions — " + DISCLAIMER, fontsize=9)
        plt.tight_layout()
        chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin_sortie, dpi=150, bbox_inches="tight")
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Fonctions utilitaires
# --------------------------------------------------------------------------- #
def predire_ecg(
    chemin_image: Union[str, Path],
    chemin_modele: Optional[Union[str, Path]] = None,
    sauvegarder: Optional[Union[str, Path]] = None,
) -> Optional[dict]:
    """Raccourci : prédit sur une image et affiche le résultat."""
    predictor = ECGPredictor(chemin_modele)
    return predictor.predire(chemin_image, afficher=True, sauvegarder=sauvegarder)


def resultat_vers_json(resultat: dict) -> dict:
    """Convertit un résultat de prédiction en dictionnaire sérialisable JSON."""
    out = {
        "chemin": resultat.get("chemin"),
        "classe_proposee": resultat["classe_proposee"],
        "confiance": resultat["confiance"],
        "abstention": resultat["abstention"],
        "probabilites": resultat["probabilites"],
        "temperature": resultat["temperature"],
        "seuil_abstention": resultat["seuil_abstention"],
        "avertissement": DISCLAIMER,
    }
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    from utils import enable_utf8_console

    enable_utf8_console()
    parser = argparse.ArgumentParser(
        description="Prédiction ECG (démonstrateur de recherche, V2)"
    )
    parser.add_argument("images", nargs="+", help="Une ou plusieurs images ECG")
    parser.add_argument("--model", type=str, default=None, help="Chemin du modèle .keras")
    parser.add_argument("--calibration", type=str, default=None, help="Chemin de calibration.json")
    parser.add_argument("--figure", type=str, default=None,
                        help="Chemin de la figure à sauvegarder "
                             "(défaut : results/derniere_prediction.png)")
    parser.add_argument("--no-figure", action="store_true", help="N'enregistre pas de figure")
    parser.add_argument("--json", action="store_true", help="Sortie JSON (sans texte)")
    args = parser.parse_args(argv)

    try:
        predictor = ECGPredictor(args.model, args.calibration)
    except FileNotFoundError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1

    figure = None
    if not args.no_figure:
        figure = Path(args.figure) if args.figure else (
            Config.get_results_path("derniere_prediction.png" if len(args.images) == 1
                                    else "derniere_prediction_batch.png")
        )

    if len(args.images) == 1:
        res = predictor.predire(args.images[0], afficher=not args.json,
                                sauvegarder=figure)
        if res is None:
            return 1
        if args.json:
            print(json.dumps(resultat_vers_json(res), indent=2, ensure_ascii=False))
        elif figure:
            print(f"\nFigure enregistrée : {figure}")
        return 0

    resultats = predictor.predire_batch(
        args.images, afficher=not args.json, sauvegarder=figure
    )
    if args.json:
        print(json.dumps([resultat_vers_json(r) for r in resultats],
                         indent=2, ensure_ascii=False))
    elif figure:
        print(f"\nFigure enregistrée : {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
