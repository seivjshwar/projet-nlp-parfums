"""Enregistrement des réponses du questionnaire dans data/user_responses.json."""
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

CHEMIN_PAR_DEFAUT = Path(__file__).resolve().parent.parent / "data" / "user_responses.json"


def _json_default(obj):
    """Sérialise les types non JSON (ex. float numpy)."""
    try:
        return float(obj)
    except (TypeError, ValueError):
        return str(obj)


def charger_reponses(chemin=None) -> list:
    """Retourne la liste des réponses enregistrées ([] si le fichier n'existe pas).
    Un fichier corrompu est mis de côté en .bak plutôt qu'écrasé."""
    chemin = Path(chemin or CHEMIN_PAR_DEFAUT)
    if not chemin.exists():
        return []
    try:
        with open(chemin, encoding="utf-8") as f:
            donnees = json.load(f)
        if isinstance(donnees, list):
            return donnees
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass
    os.replace(chemin, chemin.with_suffix(".json.bak"))
    return []


def enregistrer_reponse(user_input: dict, results: dict = None, chemin=None) -> dict:
    """Ajoute une entrée (réponses + résumé des recommandations) au fichier JSON."""
    chemin = Path(chemin or CHEMIN_PAR_DEFAUT)
    chemin.parent.mkdir(parents=True, exist_ok=True)

    entree = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "user_input": user_input,
    }
    if results:
        entree["recommandations"] = [
            {
                "PerfumeID": p.get("PerfumeID"),
                "Name": p.get("Name"),
                "final_score": p.get("final_score"),
                "coverage_score": p.get("coverage_score"),
            }
            for p in results.get("recommendations", [])
        ]

    reponses = charger_reponses(chemin)
    reponses.append(entree)

    # Écriture atomique : on écrit dans un fichier temporaire puis on remplace.
    tmp = chemin.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(reponses, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    os.replace(tmp, chemin)
    return entree