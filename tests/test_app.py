"""Tests de l'interface Streamlit (zone de la Personne A).

On utilise AppTest, le banc d'essai fourni par Streamlit : il execute
reellement app.py et signale la moindre exception, sans ouvrir de
navigateur. Les modules de B et C sont encore des stubs : ce test verifie
donc aussi que l'enchainement complet tient debout.
"""

from pathlib import Path

import pytest

from src.extractor import extract_profile
from src.parser import read_document

APP = str(Path(__file__).resolve().parent.parent / "app.py")
FIXTURES = Path(__file__).parent / "fixtures"

AppTest = pytest.importorskip(
    "streamlit.testing.v1", reason="streamlit non installe"
).AppTest


def test_application_demarre_sans_erreur():
    application = AppTest.from_file(APP, default_timeout=60).run()

    assert not application.exception
    assert "Agent d'analyse de CV" in application.title[0].value


@pytest.mark.parametrize("champ_rempli", ["aucun", "offre_seule"])
def test_avertissement_si_champ_manquant(champ_rempli):
    """Cliquer sur Analyser sans tout fournir doit avertir, pas planter."""
    application = AppTest.from_file(APP, default_timeout=60).run()

    if champ_rempli == "offre_seule":
        application.text_area[0].set_value("Developpeur Python recherche")
    application.button[0].click().run()

    assert not application.exception
    assert any("manque" in a.value.lower() for a in application.warning)


def test_chaine_complete_affichee():
    """Avec les profils en session, l'interface affiche les trois blocs.

    AppTest ne sait pas simuler l'upload d'un fichier : on injecte donc
    directement le resultat de la partie A dans st.session_state, comme le
    fait le bouton « Analyser ».
    """
    cv_text = read_document(FIXTURES / "cv1_data_scientist_fr.pdf")
    job_text = read_document(FIXTURES / "offre1_data_scientist_fr.txt")

    application = AppTest.from_file(APP, default_timeout=60)
    application.session_state["cv_text"] = cv_text
    application.session_state["job_text"] = job_text
    application.session_state["cv_profile"] = extract_profile(cv_text)
    application.session_state["job_profile"] = extract_profile(job_text)
    application.run()

    assert not application.exception

    sous_titres = [s.value for s in application.subheader]
    assert "Extraction" in sous_titres          # Personne A
    assert "Competences manquantes" in sous_titres  # Personne B
    assert "Conseils" in sous_titres            # Personne C

    # La partie A alimente bien les indicateurs
    valeurs = [str(m.value) for m in application.metric]
    assert "FR" in valeurs
    assert any("/ 100" in v for v in valeurs)   # le score de B passe


def test_message_si_langues_differentes():
    """CV en anglais et offre en francais : l'utilisateur est prevenu."""
    cv_text = read_document(FIXTURES / "cv3_devops_en.txt")
    job_text = read_document(FIXTURES / "offre1_data_scientist_fr.txt")

    application = AppTest.from_file(APP, default_timeout=60)
    application.session_state["cv_text"] = cv_text
    application.session_state["job_text"] = job_text
    application.session_state["cv_profile"] = extract_profile(cv_text)
    application.session_state["job_profile"] = extract_profile(job_text)
    application.run()

    assert not application.exception
    assert any("EN" in info.value and "FR" in info.value
               for info in application.info)
