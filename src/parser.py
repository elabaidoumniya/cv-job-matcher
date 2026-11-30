"""
parser.py - Personne A
=======================

Lecture des documents (PDF / DOCX / TXT) et nettoyage du texte.

Contrat public :

    read_document(file) -> str

Entree  : un fichier (objet Streamlit UploadedFile, chemin str/Path,
          ou objet fichier ouvert en binaire).
Sortie  : le texte brut du document, nettoye, sous forme de chaine.

Cette fonction ne fait AUCUNE analyse : elle se contente de transformer
un fichier en texte exploitable par extract_profile().

Fonctions utilitaires exposees (utilisees par extractor.py) :
    clean_text(text) -> str
    detect_language(text) -> str   # "fr" | "en"
"""

from __future__ import annotations

import io
import os
import re
import unicodedata
from pathlib import Path

# --------------------------------------------------------------------------
# Dependances optionnelles : on importe "mollement" pour que le module reste
# importable meme si une brique n'est pas installee (utile pour les tests).
# --------------------------------------------------------------------------
try:
    import pdfplumber
except ImportError:  # pragma: no cover
    pdfplumber = None

try:
    import docx  # python-docx
except ImportError:  # pragma: no cover
    docx = None

try:
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0  # resultat deterministe d'une execution a l'autre
except ImportError:  # pragma: no cover
    detect = None


# Extensions acceptees par read_document()
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# Taille maximale acceptee (garde-fou pour l'interface Streamlit)
MAX_FILE_SIZE_MB = 10


class DocumentError(Exception):
    """Erreur de lecture d'un document (format non supporte, fichier illisible...)."""


# ==========================================================================
# 1. Nettoyage du texte
# ==========================================================================

# Puces et caracteres decoratifs frequents dans les CV
_BULLETS = r"[•▪●◦‣⁃·∙■▶➜➔✔❖]"

# Caracteres de controle invisibles (sauf \n et \t)
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Mot coupe en fin de ligne : "deve-\nloppeur" -> "developpeur"
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")

# Espaces unicode exotiques (insecables, fines, etc.)
_WEIRD_SPACES = dict.fromkeys(
    map(ord, "          "
             "     　​﻿"),
    " ",
)

# Ligatures typographiques frequentes dans les PDF
_LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl",
    "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
}


def clean_text(text: str) -> str:
    """Normalise un texte extrait d'un PDF ou d'un DOCX.

    - normalisation unicode (NFKC) et ligatures
    - suppression des caracteres de controle et des puces
    - recollage des mots coupes en fin de ligne
    - compactage des espaces et des lignes vides

    Le resultat garde les retours a la ligne : ils portent de l'information
    de structure (une competence par ligne, titres de sections...).
    """
    if not text:
        return ""

    for lig, repl in _LIGATURES.items():
        text = text.replace(lig, repl)

    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_WEIRD_SPACES)
    text = _CONTROL_CHARS.sub(" ", text)

    # Uniformise les fins de ligne avant tout traitement ligne par ligne
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Recolle les mots coupes par un tiret en fin de ligne
    text = _HYPHEN_BREAK.sub(r"\1\2", text)

    # Supprime les puces decoratives
    text = re.sub(_BULLETS, " ", text)

    lignes = []
    for ligne in text.split("\n"):
        ligne = re.sub(r"[ \t]+", " ", ligne).strip()
        # Ligne purement decorative : "-----", "======", "______"
        if ligne and re.fullmatch(r"[-=_*~.—–\s]{3,}", ligne):
            ligne = ""
        lignes.append(ligne)

    text = "\n".join(lignes)

    # Au plus une ligne vide d'affilee
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================================================
# 2. Detection de la langue
# ==========================================================================

# Mots outils tres frequents, utilises en secours si langdetect est absent
# ou si le texte est trop court pour lui.
_STOPWORDS_FR = {
    "le", "la", "les", "des", "une", "un", "du", "et", "en", "dans", "pour",
    "avec", "sur", "au", "aux", "par", "est", "sont", "ans", "vous", "nous",
    "experience", "competences", "formation", "stage", "entreprise", "poste",
    "mission", "missions", "profil", "recherche", "equipe", "developpement",
}
_STOPWORDS_EN = {
    "the", "and", "with", "for", "you", "your", "our", "are", "will", "from",
    "this", "that", "have", "has", "been", "skills", "experience", "team",
    "company", "role", "job", "requirements", "years", "work", "working",
}


def _detect_language_heuristique(text: str) -> str:
    """Compte les mots outils francais et anglais. Renvoie 'fr' ou 'en'."""
    mots = re.findall(r"[a-zA-ZÀ-ſ]+", text.lower())
    mots_sans_accent = [
        unicodedata.normalize("NFKD", m).encode("ascii", "ignore").decode()
        for m in mots
    ]
    score_fr = sum(1 for m in mots_sans_accent if m in _STOPWORDS_FR)
    score_en = sum(1 for m in mots_sans_accent if m in _STOPWORDS_EN)
    # Les accents sont un indice fort du francais
    score_fr += sum(1 for c in text if c in "éèêëàâçùûôîï") * 0.3
    return "fr" if score_fr >= score_en else "en"


def detect_language(text: str, default: str = "fr") -> str:
    """Detecte la langue d'un texte. Renvoie 'fr' ou 'en'.

    Le projet ne gere que ces deux langues : toute autre langue detectee est
    ramenee a la valeur par defaut via l'heuristique de secours.
    """
    if not text or len(text.strip()) < 20:
        return default

    if detect is not None:
        try:
            code = detect(text)
            if code in ("fr", "en"):
                return code
        except Exception:
            pass  # texte trop court ou trop bruite : on passe a l'heuristique

    return _detect_language_heuristique(text)


# ==========================================================================
# 3. Lecteurs par format
# ==========================================================================

def _read_pdf(data: bytes) -> str:
    """Extrait le texte d'un PDF avec pdfplumber (page par page)."""
    if pdfplumber is None:
        raise DocumentError(
            "pdfplumber n'est pas installe : `pip install pdfplumber`."
        )
    pages = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
    except Exception as exc:
        raise DocumentError(f"PDF illisible ou protege : {exc}") from exc
    return "\n".join(pages)


def _read_docx(data: bytes) -> str:
    """Extrait le texte d'un DOCX : paragraphes + tableaux + en-tetes.

    Beaucoup de CV sont mis en page avec des tableaux invisibles : ignorer
    les tableaux ferait perdre la moitie du contenu.
    """
    if docx is None:
        raise DocumentError(
            "python-docx n'est pas installe : `pip install python-docx`."
        )
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError(f"DOCX illisible : {exc}") from exc

    morceaux = [p.text for p in document.paragraphs]

    for table in document.tables:
        for row in table.rows:
            cellules = [c.text.strip() for c in row.cells]
            # Une meme cellule fusionnee peut apparaitre plusieurs fois
            vues, uniques = set(), []
            for c in cellules:
                if c and c not in vues:
                    vues.add(c)
                    uniques.append(c)
            if uniques:
                morceaux.append(" | ".join(uniques))

    for section in document.sections:
        for conteneur in (section.header, section.footer):
            for p in conteneur.paragraphs:
                if p.text.strip():
                    morceaux.append(p.text)

    return "\n".join(morceaux)


def _read_txt(data: bytes) -> str:
    """Decode un fichier texte en essayant plusieurs encodages."""
    for encodage in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encodage)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


_LECTEURS = {
    ".pdf": _read_pdf,
    ".docx": _read_docx,
    ".txt": _read_txt,
    ".md": _read_txt,
}


# ==========================================================================
# 4. Fonction publique
# ==========================================================================

def _nom_et_octets(file) -> tuple[str, bytes]:
    """Ramene les differents types d'entree a un couple (nom, contenu binaire)."""
    # Cas 1 : un chemin (str ou Path)
    if isinstance(file, (str, Path)):
        chemin = Path(file)
        if not chemin.is_file():
            raise DocumentError(f"Fichier introuvable : {chemin}")
        return chemin.name, chemin.read_bytes()

    # Cas 2 : des octets bruts (il faudra passer filename=)
    if isinstance(file, (bytes, bytearray)):
        return "", bytes(file)

    # Cas 3 : objet fichier (Streamlit UploadedFile, open(..., "rb"), BytesIO)
    nom = getattr(file, "name", "") or ""
    try:
        file.seek(0)  # l'utilisateur peut avoir deja lu le fichier
    except Exception:
        pass
    contenu = file.read()
    if isinstance(contenu, str):  # fichier ouvert en mode texte
        contenu = contenu.encode("utf-8")
    try:
        file.seek(0)  # on rembobine pour les appels suivants
    except Exception:
        pass
    return os.path.basename(nom), contenu


def read_document(file, filename: str | None = None) -> str:
    """Lit un CV (ou tout document) et renvoie son texte nettoye.

    Parametres
    ----------
    file : UploadedFile Streamlit, chemin (str/Path), objet fichier ou bytes.
    filename : nom de fichier a utiliser pour deviner le format. Obligatoire
        seulement si `file` est un objet sans attribut `.name` (bytes bruts).

    Retour
    ------
    str : le texte du document, nettoye. Chaine vide si le document ne
          contient aucun texte (PDF scanne, par exemple).

    Leve
    ----
    DocumentError : format non supporte, fichier introuvable ou illisible.

    Exemple
    -------
    >>> texte_cv = read_document(uploaded_file)
    >>> texte_cv[:40]
    'Oumniya ... Competences : Python, SQL ...'
    """
    nom, contenu = _nom_et_octets(file)
    nom = filename or nom

    if not contenu:
        raise DocumentError("Le fichier est vide.")

    taille_mo = len(contenu) / (1024 * 1024)
    if taille_mo > MAX_FILE_SIZE_MB:
        raise DocumentError(
            f"Fichier trop volumineux ({taille_mo:.1f} Mo). "
            f"Limite : {MAX_FILE_SIZE_MB} Mo."
        )

    extension = Path(nom).suffix.lower()

    # Pas d'extension exploitable : on devine a partir de la signature binaire
    if extension not in _LECTEURS:
        if contenu[:4] == b"%PDF":
            extension = ".pdf"
        elif contenu[:2] == b"PK":  # un .docx est une archive zip
            extension = ".docx"
        else:
            raise DocumentError(
                f"Format non supporte : '{extension or nom or 'inconnu'}'. "
                f"Formats acceptes : {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )

    texte_brut = _LECTEURS[extension](contenu)
    return clean_text(texte_brut)


if __name__ == "__main__":  # petit test en ligne de commande
    import sys

    if len(sys.argv) < 2:
        print("Usage : python -m src.parser <fichier>")
        raise SystemExit(1)
    texte = read_document(sys.argv[1])
    print(f"--- {len(texte)} caracteres, langue = {detect_language(texte)} ---")
    print(texte[:1500])
