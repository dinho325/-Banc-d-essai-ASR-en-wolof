"""Figures du rapport (PNG, matplotlib).

Couleurs : palette catégorielle validée (contrôle daltonisme) ; la valeur est écrite sur chaque
barre, car certaines teintes sont pâles sur fond blanc. Les tableaux chiffrés restent la référence.
"""

from __future__ import annotations

from pathlib import Path

from .resultats import NOMS, NOMS_SOURCES, TOUT, _ordre

ENCRE, ENCRE_2, GRILLE, AXE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": AXE, "axes.labelcolor": ENCRE_2, "xtick.color": ENCRE_2,
        "ytick.color": ENCRE_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRILLE, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "text.color": ENCRE,
    })
    return plt


def _enregistrer(fig, chemin: Path) -> Path:
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=160, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return Path(chemin)


def _legende(ax, titre=None) -> None:
    """Légende au-dessus de la zone de tracé, pour ne jamais masquer une barre ou une valeur."""
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8, title=titre, title_fontsize=8,
              alignment="left")


def _titre(fig, texte: str) -> None:
    fig.suptitle(texte, x=0.01, y=1.06, ha="left", fontsize=11, color=ENCRE)


def _virgule(x: float, decimales: int = 3) -> str:
    return f"{x:.{decimales}f}".replace(".", ",")


def _pc(x: float) -> str:
    return f"{100 * x:.0f} %" if x >= 1 else f"{100 * x:.1f} %".replace(".", ",")


def _selection(metriques, normalisation="normalisee"):
    return [m for m in metriques if m["categorie"] == TOUT and m["normalisation"] == normalisation]
