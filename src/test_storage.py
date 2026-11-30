import json

from src.storage import charger_reponses, enregistrer_reponse

USER_INPUT = {"description_libre": "frais et boisé", "gender": "male", "budget": ["€ (< 60€)"]}


def test_enregistrement_cree_le_fichier_et_le_dossier(tmp_path):
    chemin = tmp_path / "data" / "user_responses.json"
    entree = enregistrer_reponse(USER_INPUT, chemin=chemin)
    assert chemin.exists()
    assert charger_reponses(chemin)[0]["user_input"] == USER_INPUT
    assert entree["id"] and entree["timestamp"]


def test_les_reponses_sajoutent_sans_ecraser(tmp_path):
    chemin = tmp_path / "user_responses.json"
    enregistrer_reponse(USER_INPUT, chemin=chemin)
    enregistrer_reponse({**USER_INPUT, "gender": "female"}, chemin=chemin)
    reponses = charger_reponses(chemin)
    assert [r["user_input"]["gender"] for r in reponses] == ["male", "female"]


def test_resume_des_recommandations_est_sauvegarde(tmp_path):
    chemin = tmp_path / "user_responses.json"
    results = {"recommendations": [
        {"PerfumeID": "P042", "Name": "Test", "final_score": 0.84, "coverage_score": 87.5, "autre": "ignoré"},
    ]}
    enregistrer_reponse(USER_INPUT, results, chemin=chemin)
    reco = charger_reponses(chemin)[0]["recommandations"][0]
    assert reco == {"PerfumeID": "P042", "Name": "Test", "final_score": 0.84, "coverage_score": 87.5}


def test_fichier_corrompu_est_sauvegarde_en_bak(tmp_path):
    chemin = tmp_path / "user_responses.json"
    chemin.write_text("{pas du json", encoding="utf-8")
    enregistrer_reponse(USER_INPUT, chemin=chemin)
    assert chemin.with_suffix(".json.bak").exists()
    assert len(json.loads(chemin.read_text(encoding="utf-8"))) == 1