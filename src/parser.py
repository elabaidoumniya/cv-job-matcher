"""Personne A : lecture des fichiers CV (PDF / DOCX)."""


def read_document(file) -> str:
    """Retourne le texte brut d'un fichier PDF ou DOCX.

    file : objet fichier (upload Streamlit) ou chemin.
    TODO (A) : pdfplumber pour PDF, python-docx pour DOCX, nettoyage du texte.
    """
    # --- Version provisoire pour que l'app tourne ---
    return "Etudiant en genie informatique. Competences : Python, SQL, Docker, Git."
