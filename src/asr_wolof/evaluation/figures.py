"""Figures du rapport (PNG, matplotlib).

Couleurs : palette catégorielle validée (contrôle daltonisme) ; la valeur est écrite sur chaque
barre, car certaines teintes sont pâles sur fond blanc. Les tableaux chiffrés restent la référence.
"""

from __future__ import annotations

from pathlib import Path

from .resultats import NOMS, NOMS_SOURCES, TOUT, _ordre

ENCRE, ENCRE_2, GRILLE, AXE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CONDITIONS = {"16k": ("16 kHz", "#257de0"), "8k": ("8 kHz (téléphone)", "#f47230")}
VARIANTES = {"brute": ("brute", "#84b9f3"), "normalisee": ("normalisée", "#257de0"),
             "souple": ("souple", "#0f4a96")}  # rampe ordinale : du plus strict au plus tolérant
CATEGORIES = {"orthographe": "#257de0", "mot_francais": "#f47230", "nombre": "#00b894",
              "nom_propre": "#f2a600", "mot_manquant": "#ee7fac", "autre": "#008a17"}
LIBELLES = {"orthographe": "orthographe", "mot_francais": "mot français", "nombre": "nombre",
            "nom_propre": "nom propre", "mot_manquant": "mot manquant", "autre": "autre"}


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


def figure_barres(metriques, mesure: str, chemin: Path, titre: str) -> Path:
    """WER ou CER normalisé : un panneau par jeu, une barre par condition pour chaque modèle."""
    plt = _pyplot()
    lignes = _selection(metriques)
    sources = sorted({m["source"] for m in lignes})
    modeles = sorted({m["model"] for m in lignes}, key=_ordre)
    conditions = [c for c in CONDITIONS if any(m["condition"] == c for m in lignes)]
    fig, axes = plt.subplots(1, len(sources), figsize=(4.6 * len(sources), 3.6), squeeze=False, sharey=True)
    largeur = 0.8 / len(conditions)
    haut = max(m["wer_haut"] if mesure == "wer" else m[mesure] for m in lignes)  # sommet des intervalles compris
    for ax, source in zip(axes[0], sources):
        for j, condition in enumerate(conditions):
            nom, couleur = CONDITIONS[condition]
            for i, modele in enumerate(modeles):
                m = next((x for x in lignes if (x["model"], x["source"], x["condition"]) == (modele, source, condition)), None)
                if not m:
                    continue
                x = i + (j - (len(conditions) - 1) / 2) * largeur
                ax.bar(x, m[mesure], largeur * 0.92, color=couleur, label=nom if i == 0 else None)
                if mesure == "wer":
                    ax.errorbar(x, m["wer"], yerr=[[m["wer"] - m["wer_bas"]], [m["wer_haut"] - m["wer"]]],
                                color=ENCRE_2, linewidth=1, capsize=2)
                ax.text(x, (m["wer_haut"] if mesure == "wer" else m[mesure]) + haut * 0.02, _pc(m[mesure]),
                        ha="center", va="bottom", fontsize=8, color=ENCRE)
        ax.set_xticks(range(len(modeles)), [NOMS.get(m, m).replace("`", "") for m in modeles])
        n = max(m["phrases"] for m in lignes if m["source"] == source)
        ax.set_xlabel(f"{NOMS_SOURCES.get(source, source)} · {n} phrases", fontsize=9)
        ax.set_ylim(0, haut * 1.12)
        ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    axes[0][0].set_ylabel(f"{mesure.upper()} normalisé (corpus)")
    _legende(axes[0][0])
    _titre(fig, titre)
    return _enregistrer(fig, chemin)


def figure_rtf(metriques, chemin: Path) -> Path:
    """Temps de calcul relatif (RTF) par modèle et condition, toutes sources confondues."""
    plt = _pyplot()
    rtf = {}  # (modèle, condition) -> somme des temps / somme des durées, sur toutes les sources
    for m in _selection(metriques):
        t, d = rtf.get((m["model"], m["condition"]), (0.0, 0.0))
        rtf[(m["model"], m["condition"])] = (t + m["inference_s"], d + m["audio_s"])
    rtf = {k: t / d for k, (t, d) in rtf.items()}
    modeles = sorted({k[0] for k in rtf}, key=_ordre)
    conditions = [c for c in CONDITIONS if any(k[1] == c for k in rtf)]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    largeur = 0.8 / len(conditions)
    haut = max(rtf.values())
    for j, condition in enumerate(conditions):
        nom, couleur = CONDITIONS[condition]
        for i, modele in enumerate(modeles):
            if (modele, condition) not in rtf:
                continue
            valeur = rtf[(modele, condition)]
            x = i + (j - (len(conditions) - 1) / 2) * largeur
            ax.bar(x, valeur, largeur * 0.92, color=couleur, label=nom if i == 0 else None)
            ax.text(x, valeur + haut * 0.02, _virgule(valeur), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(modeles)), [NOMS.get(m, m).replace("`", "") for m in modeles])
    ax.set_ylabel("RTF (temps de calcul / durée audio)")
    ax.set_ylim(0, haut * 1.15)
    ax.yaxis.set_major_formatter(lambda v, _: _virgule(v, 2))
    _legende(ax)
    _titre(fig, "Temps de calcul sur un GPU T4 (plus bas = plus rapide)")
    return _enregistrer(fig, chemin)


def figure_normalisation(metriques, chemin: Path, condition: str = "16k", source: str = "fleurs") -> Path:
    """WER selon la normalisation : l'écart normalisée → souple est la part due à l'orthographe."""
    plt = _pyplot()
    lignes = [m for m in metriques if m["categorie"] == TOUT and m["condition"] == condition and m["source"] == source]
    modeles = sorted({m["model"] for m in lignes}, key=_ordre)
    variantes = [v for v in VARIANTES if any(m["normalisation"] == v for m in lignes)]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    largeur = 0.8 / len(variantes)
    haut = max(m["wer"] for m in lignes)
    for j, variante in enumerate(variantes):
        nom, couleur = VARIANTES[variante]
        for i, modele in enumerate(modeles):
            m = next((x for x in lignes if (x["model"], x["normalisation"]) == (modele, variante)), None)
            if not m:
                continue
            x = i + (j - (len(variantes) - 1) / 2) * largeur
            ax.bar(x, m["wer"], largeur * 0.92, color=couleur, label=nom if i == 0 else None)
            ax.text(x, m["wer"] + haut * 0.02, _pc(m["wer"]), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(modeles)), [NOMS.get(m, m).replace("`", "") for m in modeles])
    ax.set_ylabel("WER (corpus)")
    ax.set_ylim(0, haut * 1.18)
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    _legende(ax, "normalisation")
    _titre(fig, f"Effet de la normalisation ({NOMS_SOURCES.get(source, source)}, {CONDITIONS[condition][0]})")
    return _enregistrer(fig, chemin)


def figure_categories(comptes, chemin: Path, categories=None) -> Path:
    """Erreurs annotées : une barre empilée par modèle, segments par catégorie, effectif écrit dessus."""
    plt = _pyplot()
    categories = [c for c in (categories or CATEGORIES) if any(k[1] == c for k in comptes)]
    modeles = sorted({k[0] for k in comptes}, key=_ordre)
    fig, ax = plt.subplots(figsize=(6.4, 0.6 + 0.55 * len(modeles)))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    for i, modele in enumerate(modeles):
        gauche = 0
        for c in categories:
            n = comptes.get((modele, c), 0)
            if not n:
                continue
            ax.barh(i, n, left=gauche, height=0.6, color=CATEGORIES.get(c, ENCRE_2), edgecolor="white", linewidth=2)
            ax.text(gauche + n / 2, i, str(n), ha="center", va="center", fontsize=8, color=ENCRE)
            gauche += n
    ax.set_yticks(range(len(modeles)), [NOMS.get(m, m).replace("`", "") for m in modeles])
    ax.invert_yaxis()
    ax.set_xlabel("erreurs annotées")
    ax.legend([Patch(color=CATEGORIES.get(c, ENCRE_2)) for c in categories],  # ordre fixe des catégories
              [LIBELLES.get(c, c) for c in categories], loc="upper left", bbox_to_anchor=(0, -0.28),
              ncol=3, fontsize=8)
    _titre(fig, "Analyse des erreurs par catégorie")
    return _enregistrer(fig, chemin)
