"""Échantillonnage et synthèse des erreurs."""


def echantillonner_erreurs(predictions, total=50, seed=42):
    """Tire les erreurs à annoter, équilibrées entre modèles."""
    raise NotImplementedError


def resumer_erreurs(erreurs):
    """Compte les erreurs par modèle et par catégorie."""
    raise NotImplementedError
