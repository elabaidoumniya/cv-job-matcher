"""Tests de src/parser.py (Personne A).

Couvre la lecture des trois formats, le nettoyage et la detection de langue.
Lancer depuis la racine du projet :  pytest -v
"""

import io
from pathlib import Path

import pytest

from src.parser import (
    DocumentError,
    clean_text,
    detect_language,
    read_document,
)

FIXTURES = Path(__file__).parent / "fixtures"


class FauxUploadedFile(io.BytesIO):
    """Imite l'objet UploadedFile de Streamlit (BytesIO + attribut .name)."""

    def __init__(self, contenu: bytes, name: str):
        super().__init__(contenu)
        self.name = name


# ==========================================================================
# Lecture des formats
# ==========================================================================

@pytest.mark.parametrize(
    "nom_fichier, extrait_attendu",
    [
        ("cv1_data_scientist_fr.pdf", "Data Scientist"),
        ("cv2_dev_web_fr.docx", "Full Stack"),
        ("cv3_devops_en.txt", "DevOps"),
    ],
)
def test_lecture_des_trois_formats(nom_fichier, extrait_attendu):
    """PDF, DOCX et TXT doivent tous donner du texte exploitable."""
    texte = read_document(FIXTURES / nom_fichier)

    assert isinstance(texte, str)
    assert len(texte) > 300, "le document semble presque vide"
    assert extrait_attendu in texte


def test_lecture_depuis_un_objet_streamlit():
    """read_document accepte un objet fichier, pas seulement un chemin."""
    chemin = FIXTURES / "cv1_data_scientist_fr.pdf"
    fichier = FauxUploadedFile(chemin.read_bytes(), "cv1_data_scientist_fr.pdf")

    texte = read_document(fichier)

    assert "Data Scientist" in texte


def test_le_fichier_reste_relisible():
    """Le curseur est rembobine : on peut relire le meme objet deux fois."""
    chemin = FIXTURES / "cv2_dev_web_fr.docx"
    fichier = FauxUploadedFile(chemin.read_bytes(), "cv.docx")

    premier = read_document(fichier)
    second = read_document(fichier)

    assert premier == second


def test_tableaux_du_docx_sont_lus():
    """Les CV mis en page avec des tableaux ne doivent pas perdre de contenu.

    La fixture DOCX range la section competences dans un tableau : si on
    ignorait les tableaux, 'TypeScript' disparaitrait.
    """
    texte = read_document(FIXTURES / "cv2_dev_web_fr.docx")

    assert "TypeScript" in texte
    assert "Symfony" in texte


def test_format_devine_sans_extension():
    """Sans extension, le format est devine depuis la signature binaire."""
    contenu = (FIXTURES / "cv1_data_scientist_fr.pdf").read_bytes()

    texte = read_document(FauxUploadedFile(contenu, "cv_sans_extension"))

    assert "Data Scientist" in texte


# ==========================================================================
# Gestion des erreurs
# ==========================================================================

def test_format_non_supporte():
    with pytest.raises(DocumentError, match="Format non supporte"):
        read_document(FauxUploadedFile(b"contenu quelconque", "photo.jpg"))


def test_fichier_vide():
    with pytest.raises(DocumentError, match="vide"):
        read_document(FauxUploadedFile(b"", "cv.pdf"))


def test_fichier_introuvable():
    with pytest.raises(DocumentError, match="introuvable"):
        read_document(FIXTURES / "ce_fichier_n_existe_pas.pdf")


def test_pdf_corrompu():
    faux_pdf = b"%PDF-1.4 ceci n'est pas un vrai PDF"
    with pytest.raises(DocumentError):
        read_document(FauxUploadedFile(faux_pdf, "casse.pdf"))


# ==========================================================================
# Nettoyage du texte
# ==========================================================================

def test_clean_text_supprime_les_puces():
    assert "•" not in clean_text("• Python\n• SQL")
    assert "Python" in clean_text("• Python\n• SQL")


def test_clean_text_recolle_les_mots_coupes():
    """Les PDF coupent les mots en fin de ligne : il faut les recoller."""
    assert "developpement" in clean_text("deve-\nloppement web")


def test_clean_text_compacte_les_espaces():
    assert clean_text("Python     SQL") == "Python SQL"
    assert clean_text("A\n\n\n\n\nB") == "A\n\nB"


def test_clean_text_garde_les_retours_a_la_ligne():
    """Les sauts de ligne portent la structure du CV : on les conserve."""
    assert "\n" in clean_text("COMPETENCES\nPython\nSQL")


def test_clean_text_gere_les_espaces_insecables():
    assert clean_text("Python SQL") == "Python SQL"


def test_clean_text_sur_texte_vide():
    assert clean_text("") == ""
    assert clean_text(None) == ""


# ==========================================================================
# Detection de langue
# ==========================================================================

@pytest.mark.parametrize(
    "nom_fichier, langue_attendue",
    [
        ("cv1_data_scientist_fr.pdf", "fr"),
        ("cv2_dev_web_fr.docx", "fr"),
        ("cv3_devops_en.txt", "en"),
        ("offre1_data_scientist_fr.txt", "fr"),
        ("offre2_dev_fullstack_fr.txt", "fr"),
        ("offre3_devops_en.txt", "en"),
    ],
)
def test_detection_de_langue(nom_fichier, langue_attendue):
    texte = read_document(FIXTURES / nom_fichier)

    assert detect_language(texte) == langue_attendue


def test_detection_de_langue_texte_trop_court():
    """Sur un texte minuscule, on renvoie la valeur par defaut sans planter."""
    assert detect_language("Python", default="fr") == "fr"
    assert detect_language("", default="en") == "en"
