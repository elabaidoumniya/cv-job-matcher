"""
extractor.py - Personne A
==========================

Analyse NLP d'un texte (CV ou offre d'emploi) avec spaCy.

Contrat public :

    extract_profile(text) -> dict

Entree  : un texte (celui d'un CV ou celui d'une offre).
Sortie  :

    {
      "skills": ["python", "sql", "docker"],       # competences repperees
      "entities": {
          "diplomes": [...],                       # Master, Bac+5, PhD...
          "orgs": [...],                           # entreprises, ecoles
          "durees": [...],                         # "3 ans", "2020 - 2023"
          "annees_experience": 3 | None,           # derive des durees
      },
      "lang": "fr"                                 # "fr" ou "en"
    }

C'est le coeur NLP du projet : il transforme du texte libre en donnees
structurees, exploitables par compute_match() (Personne B) et par
generate_advice() (Personne C).

La meme fonction sert pour le CV et pour l'offre : on compare ensuite
les deux dictionnaires.
"""

from __future__ import annotations

import csv
import re
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path

import spacy
from spacy.matcher import PhraseMatcher

from .parser import detect_language

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

RACINE = Path(__file__).resolve().parent.parent
CHEMIN_SKILLS = RACINE / "data" / "skills.csv"

MODELES = {"fr": "fr_core_news_md", "en": "en_core_web_md"}

# Longueur maximale traitee par spaCy (un CV depasse rarement 20 000 car.)
MAX_CARACTERES = 100_000

# Nombre maximum d'organisations renvoyees (les CV citent parfois tout et
# n'importe quoi ; on garde les premieres, les plus significatives).
MAX_ORGS = 15


# ==========================================================================
# 1. Outils de normalisation
# ==========================================================================

def sans_accents(texte: str) -> str:
    """'Developpeur Experimente' <- 'Développeur Expérimenté' (minuscules)."""
    decompose = unicodedata.normalize("NFKD", texte)
    return "".join(c for c in decompose if not unicodedata.combining(c))


def _normaliser(texte: str) -> str:
    return sans_accents(texte.lower()).strip()


# ==========================================================================
# 2. Referentiel de competences (data/skills.csv)
# ==========================================================================

@lru_cache(maxsize=4)
def charger_competences(chemin: str | None = None) -> dict[str, list[str]]:
    """Lit data/skills.csv et renvoie {competence_canonique: [formes a chercher]}.

    Le CSV a trois colonnes : skill, category, aliases (alias separes par '|').
    La competence canonique est toujours incluse dans ses propres formes.
    """
    chemin_csv = Path(chemin) if chemin else CHEMIN_SKILLS
    if not chemin_csv.is_file():
        raise FileNotFoundError(
            f"Referentiel de competences introuvable : {chemin_csv}"
        )

    referentiel: dict[str, list[str]] = {}
    with open(chemin_csv, encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            canonique = (ligne.get("skill") or "").strip().lower()
            if not canonique:
                continue
            formes = {canonique}
            alias_bruts = (ligne.get("aliases") or "").strip()
            for alias in alias_bruts.split("|"):
                alias = alias.strip().lower()
                if alias:
                    formes.add(alias)
            # Variante sans accents, utile pour les CV mal encodes
            formes |= {sans_accents(f) for f in list(formes)}
            referentiel[canonique] = sorted(formes)
    return referentiel


@lru_cache(maxsize=4)
def formes_simples(chemin: str | None = None) -> frozenset[str]:
    """Toutes les formes de competences tenant en UN mot ('python', 'sql').

    Sert a filtrer les fausses organisations du type 'Requetes SQL'.
    """
    simples = set()
    for formes in charger_competences(chemin).values():
        simples |= {f for f in formes if " " not in f}
    return frozenset(simples)


@lru_cache(maxsize=4)
def formes_composees(chemin: str | None = None) -> tuple[str, ...]:
    """Les formes de competences en plusieurs mots, ponctuation aplatie.

    "esprit d'analyse" devient "esprit d analyse" pour pouvoir etre cherchee
    dans un texte lui aussi aplati.
    """
    composees = set()
    for formes in charger_competences(chemin).values():
        for forme in formes:
            plate = _aplatir(forme)
            if " " in plate:
                composees.add(plate)
    return tuple(sorted(composees))


def _aplatir(texte: str) -> str:
    """Minuscules, sans accents, ponctuation remplacee par des espaces."""
    return re.sub(r"[^a-z0-9+#./]+", " ", _normaliser(texte)).strip()


@lru_cache(maxsize=4)
def charger_categories(chemin: str | None = None) -> dict[str, str]:
    """Renvoie {competence_canonique: categorie} (utile pour l'affichage)."""
    chemin_csv = Path(chemin) if chemin else CHEMIN_SKILLS
    categories: dict[str, str] = {}
    with open(chemin_csv, encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            canonique = (ligne.get("skill") or "").strip().lower()
            if canonique:
                categories[canonique] = (ligne.get("category") or "").strip()
    return categories


# --------------------------------------------------------------------------
# Garde-fous contre les faux positifs
# --------------------------------------------------------------------------

# Ces competences sont aussi des mots courants : on ne les accepte que si
# elles sont ecrites avec une majuscule dans le texte d'origine
# ("Tableau" l'outil BI vs "tableau de bord", "Go" le langage vs "go").
AMBIGUS_MAJUSCULE = {"r", "go", "tableau", "excel", "spring", "apache", "rust"}

# Mots qui, juste apres la competence, trahissent un faux positif.
CONTEXTE_INTERDIT = {
    "tableau": {"de", "des", "du", "comparatif", "recapitulatif", "suivant",
                "ci-dessous", "ci-dessus", "croise", "noir", "blanc"},
    "excel": {"at", "in"},          # "excel at communication"
    "spring": {"2020", "2021", "2022", "2023", "2024", "2025", "2026"},
    "go": {"to", "a", "au", "ahead", "live"},
    "r": {"&", "and", "et"},        # "R&D", "R and D"
}


# ==========================================================================
# 3. Chargement du modele spaCy
# ==========================================================================

@lru_cache(maxsize=2)
def charger_modele(langue: str = "fr"):
    """Charge (une seule fois) le modele spaCy correspondant a la langue.

    Si le modele n'est pas installe, on retombe sur un pipeline vide : les
    competences continuent d'etre extraites, seules les entites nommees
    (organisations) sont perdues. L'application reste utilisable.
    """
    nom_modele = MODELES.get(langue, MODELES["fr"])
    try:
        return spacy.load(nom_modele, exclude=["lemmatizer"])
    except OSError:
        warnings.warn(
            f"Modele spaCy '{nom_modele}' absent. "
            f"Installez-le avec : python -m spacy download {nom_modele}. "
            f"Extraction des entites desactivee.",
            RuntimeWarning,
            stacklevel=2,
        )
        return spacy.blank(langue if langue in ("fr", "en") else "fr")


@lru_cache(maxsize=2)
def _construire_matcher(langue: str, chemin_csv: str | None = None):
    """Construit le PhraseMatcher a partir du referentiel de competences.

    La recherche se fait sur l'attribut NORM, que l'on force en minuscules
    sans accents : 'Développement PYTHON' retrouve donc bien 'python'.
    """
    nlp = charger_modele(langue)
    matcher = PhraseMatcher(nlp.vocab, attr="NORM")
    referentiel = charger_competences(chemin_csv)

    for canonique, formes in referentiel.items():
        patrons = [_doc_normalise(nlp, forme) for forme in formes]
        patrons = [p for p in patrons if len(p) > 0]
        if patrons:
            matcher.add(canonique, patrons)
    return matcher


def _doc_normalise(nlp, texte: str):
    """Tokenise un texte et force NORM = minuscules sans accents."""
    doc = nlp.make_doc(texte)
    for token in doc:
        token.norm_ = _normaliser(token.text)
    return doc


# ==========================================================================
# 4. Extraction des competences
# ==========================================================================

def _match_valide(span, canonique: str, doc) -> bool:
    """Ecarte les faux positifs des competences ambigues."""
    if canonique in AMBIGUS_MAJUSCULE:
        premier = span.text.lstrip()[:1]
        if premier and not premier.isupper():
            return False

    interdits = CONTEXTE_INTERDIT.get(canonique)
    if interdits:
        suivant = doc[span.end] if span.end < len(doc) else None
        if suivant is not None and _normaliser(suivant.text) in interdits:
            return False
    return True


def extraire_competences(doc, langue: str, chemin_csv: str | None = None) -> list[str]:
    """Renvoie la liste triee des competences canoniques presentes dans le doc."""
    matcher = _construire_matcher(langue, chemin_csv)

    for token in doc:  # le matcher travaille sur NORM
        token.norm_ = _normaliser(token.text)

    trouvees: set[str] = set()
    for match_id, debut, fin in matcher(doc):
        canonique = doc.vocab.strings[match_id]
        span = doc[debut:fin]
        if _match_valide(span, canonique, doc):
            trouvees.add(canonique)

    return sorted(trouvees)


# ==========================================================================
# 5. Extraction des entites (diplomes, organisations, durees)
# ==========================================================================

_RE_DIPLOME = re.compile(
    r"\b(?:"
    r"bac\s*\+\s*\d"
    r"|baccalaur[ée]at|licence|master[eè]?s?|doctorat|doctorate|ph\.?\s?d\b|mba"
    r"|ing[ée]nieur[e]?|bachelor|bts|dut|but\b|deug|dess|dea"
    r"|classes?\s+pr[ée]paratoires?|cpge|pr[ée]pa\b"
    r"|m\.?sc\b|b\.?sc\b|msc\b|bsc\b|m1\b|m2\b|l3\b"
    r"|dipl[oô]mes?\b|certification|certificat|habilitation"
    r")\b",
    re.IGNORECASE,
)
# Volontairement exclu : l'adjectif 'diplome(e)' ('jeune diplomee en ...'),
# qui designe un statut et non un diplome, et produisait du bruit.

_MOIS = (r"janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre"
         r"|octobre|novembre|d[ée]cembre|january|february|march|april|may|june"
         r"|july|august|september|october|november|december"
         r"|janv|f[ée]vr|avr|juil|sept|oct|nov|d[ée]c|jan|feb|mar|apr|jun|jul"
         r"|aug|sep|dec")

_MAINTENANT = r"aujourd'hui|aujourd hui|pr[ée]sent|present|actuel(?:lement)?|now|today|ce jour|en cours"

# "3 ans", "18 mois", "5+ years", "six mois"
_RE_DUREE_CHIFFRE = re.compile(
    r"\b(\d{1,2})\s*\+?\s*(ans?|ann[ée]es?|mois|years?|months?)\b",
    re.IGNORECASE,
)

# "janvier 2020 - mars 2022", "2019 - 2021", "mars 2023 - aujourd'hui"
_RE_PERIODE = re.compile(
    rf"\b(?:(?:{_MOIS})\.?\s*)?((?:19|20)\d{{2}})\s*(?:-|–|—|/|\bau?\b|\bto\b|\bjusqu'a\b)\s*"
    rf"(?:(?:{_MOIS})\.?\s*)?((?:19|20)\d{{2}}|{_MAINTENANT})",
    re.IGNORECASE,
)

_RE_EXPERIENCE = re.compile(
    rf"\b(\d{{1,2}})\s*\+?\s*(?:ans?|ann[ée]es?|years?)\s*"
    rf"(?:\+)?\s*(?:d['e]\s*|of\s+|minimum\s+|min\.?\s+)?"
    rf"(?:exp[ée]rience|experience|exp\b)",
    re.IGNORECASE,
)
# Variante inversee : "experience requise : 3 ans", "experience de 5 ans".
# On tolere quelques mots de liaison entre 'experience' et le nombre, mais
# ni point ni retour a la ligne : on ne saute pas d'une phrase a l'autre.
_RE_EXPERIENCE_INV = re.compile(
    r"\bexp[ée]rience\b[^.\n\d]{0,30}?(\d{1,2})\s*\+?\s*"
    r"(?:ans?|ann[ée]es?|years?)\b",
    re.IGNORECASE,
)

_MOIS_SET = {_normaliser(m) for m in _MOIS.replace("[ée]", "e").split("|")}

# Organisations renvoyees par spaCy mais sans interet pour le matching
_ORGS_BRUIT = {
    "cv", "curriculum vitae", "resume", "linkedin", "github", "gitlab",
    "email", "e-mail", "tel", "telephone", "mobile", "portfolio",
    "competences", "experience", "experiences", "formation", "formations",
    "projets", "projet", "langues", "centres d'interet", "contact",
    "profil", "objectif", "diplome", "diplomes", "stage", "stages",
    "informatique", "mission", "missions", "poste", "equipe", "societe",
    "entreprise", "startup", "groupe", "bloc", "summary", "education",
    "skills", "requirements", "responsibilities", "cdi", "cdd", "sre",
    "remote", "freelance", "alternance", "qui sommes-nous", "about",
    "tableau", "tableaux", "resultats", "donnees", "outils", "methodes",
}

# Mots qui, ou qu'ils se trouvent dans l'entite, revelent un intitule de
# poste plutot qu'une organisation ("Cloud Infrastructure Engineer").
_MOTS_POSTE = {
    "developpeur", "developpeuse", "developer", "ingenieur", "ingenieure",
    "engineer", "scientist", "consultant", "consultante", "analyste",
    "analyst", "technicien", "technicienne", "architecte", "architect",
    "responsable", "manager", "stagiaire", "intern", "senior", "junior",
    "lead", "administrateur", "administrator", "alternant", "apprenti",
    "devops", "fullstack", "backend", "frontend",
}

# Suffixes typiques des noms communs : un mot isole qui se termine ainsi
# n'est presque jamais un nom d'entreprise ("Optimisation", "Deploiement").
_SUFFIXES_NOM_COMMUN = (
    "tion", "sion", "ment", "ance", "ence", "ite", "isme", "ure", "age",
    "te", "ing", "ness", "ship",
)

# Petits mots qui n'ont pas a porter de majuscule dans un nom propre
_MOTS_LIAISON = {
    "de", "du", "des", "le", "la", "les", "l", "d", "en", "et", "a", "au",
    "aux", "pour", "sur", "of", "the", "and", "for", "in", "on", "s",
}


def _extraire_diplomes(texte: str) -> list[str]:
    """Repere les mentions de diplomes et garde un court contexte lisible."""
    diplomes: list[str] = []
    vus: set[str] = set()

    for ligne in texte.split("\n"):
        ligne = ligne.strip(" .;:-|")
        if not ligne or len(ligne) > 200:
            continue
        if not _RE_DIPLOME.search(ligne):
            continue
        # On garde la ligne entiere : "Master 2 Informatique - Universite X"
        extrait = re.sub(r"\s+", " ", ligne)[:120].strip(" .;:-|")
        cle = _normaliser(extrait)
        if cle and cle not in vus:
            vus.add(cle)
            diplomes.append(extrait)

    return diplomes[:10]


def _extraire_durees(texte: str) -> list[str]:
    """Repere les durees ('3 ans') et les periodes ('2020 - 2023')."""
    durees: list[str] = []
    vus: set[str] = set()

    for regex in (_RE_PERIODE, _RE_DUREE_CHIFFRE):
        for match in regex.finditer(texte):
            extrait = re.sub(r"\s+", " ", match.group(0)).strip()
            cle = _normaliser(extrait)
            if cle and cle not in vus:
                vus.add(cle)
                durees.append(extrait)

    return durees[:20]


def _annees_experience(texte: str) -> int | None:
    """Deduit un nombre d'annees d'experience, si le texte le mentionne.

    On privilegie une mention explicite ('5 ans d'experience'). Sinon on
    renvoie None : mieux vaut pas de valeur qu'une valeur inventee.
    """
    valeurs = [int(m.group(1)) for m in _RE_EXPERIENCE.finditer(texte)]
    valeurs += [int(m.group(1)) for m in _RE_EXPERIENCE_INV.finditer(texte)]
    valeurs = [v for v in valeurs if 0 < v <= 50]
    return max(valeurs) if valeurs else None


def _rogner(texte: str) -> str:
    """Enleve les mots en minuscules au debut et a la fin d'une entite.

    spaCy deborde souvent sur le verbe qui suit ('Startup Nexa Developpement
    d'applications') : on ne garde que le noyau en majuscules.
    """
    mots = texte.split()
    while mots and not mots[0][:1].isupper() and not mots[0].isdigit():
        mots.pop(0)
    while mots and not mots[-1][:1].isupper() and not mots[-1].isdigit():
        mots.pop()
    return " ".join(mots)


def _contient_une_competence(texte: str, chemin_csv: str | None) -> bool:
    """Vrai si le texte contient le nom d'une technologie du referentiel."""
    plat = f" {_aplatir(texte)} "
    if set(plat.split()) & formes_simples(chemin_csv):
        return True
    return any(f" {c} " in plat for c in formes_composees(chemin_csv))


def _ressemble_a_une_organisation(texte: str, ent, chemin_csv: str | None) -> bool:
    """Heuristiques de filtrage des entites ORG renvoyees par spaCy.

    Le modele francais confond volontiers une organisation avec un intitule
    de poste, un titre de section ou une liste de technologies. On elimine
    ces cas, quitte a perdre quelques vraies organisations : pour le
    matching, la precision compte plus que l'exhaustivite.
    """
    cle = _normaliser(texte)
    mots_cles = set(_aplatir(texte).split())

    # 1. Intitule de poste ("Cloud Infrastructure Engineer")
    if mots_cles & _MOTS_POSTE:
        return False

    # 2. Mention de diplome ("Master 2 Data Science", "Licence en Maths")
    if _RE_DIPLOME.match(texte):
        return False

    # 3. L'entite contient une technologie ("Requetes SQL", "Git, Agile").
    #    On teste aussi l'entite complete d'origine : "Esprit d'analyse"
    #    est une competence, meme une fois rognee en "Esprit".
    if _contient_une_competence(texte, chemin_csv):
        return False
    if ent is not None:
        # Fenetre de quelques mots apres l'entite, limitee a la ligne :
        # spaCy ne retient parfois que "Esprit" de "Esprit d'analyse".
        fin = min(ent.end + 4, len(ent.doc))
        fenetre = ent.doc[ent.start:fin].text.split("\n")[0]
        if _contient_une_competence(fenetre, chemin_csv):
            return False

    # 3 bis. Entite faite uniquement de mots de remplissage ("Bloc 2")
    mots_alphabetiques = {m for m in mots_cles if m.isalpha()}
    if mots_alphabetiques and mots_alphabetiques <= _ORGS_BRUIT:
        return False

    # 4. Titre de section en capitales ("COMPETENCES TECHNIQUES Langages")
    capitales = [m for m in texte.split() if m.isupper() and len(m) >= 4]
    if len(capitales) >= 2:
        return False

    mots_alpha = [m for m in texte.split() if any(c.isalpha() for c in m)]
    significatifs = [m for m in mots_alpha if _normaliser(m) not in _MOTS_LIAISON]

    # 5. Mot isole : on accepte un sigle ("ENSIAS") ou un mot qui ne
    #    ressemble pas a un nom commun ("Lydec" oui, "Optimisation" non).
    if len(mots_alpha) < 2:
        if len(cle) < 3 or not texte[:1].isupper():
            return False
        if texte.isupper():
            return True  # sigle
        if cle.endswith(_SUFFIXES_NOM_COMMUN):
            return False
        # Verbe a l'infinitif en debut de ligne ("Preparer", "Presenter")
        if ent is not None and any(t.pos_ in ("VERB", "AUX") for t in ent):
            return False
        return True

    # 6. Forme generale d'un nom propre : la majorite des mots porte une
    #    majuscule (les petits mots de liaison ne comptent pas).
    minuscules = [m for m in significatifs if not m[:1].isupper()]
    return len(minuscules) * 2 < max(len(significatifs), 1)


def _extraire_orgs(doc, chemin_csv: str | None = None) -> list[str]:
    """Recupere les entites ORG de spaCy, en filtrant le bruit."""
    orgs: list[str] = []
    vus: set[str] = set()

    for ent in doc.ents:
        if ent.label_ not in ("ORG", "MISC"):
            continue

        # Une organisation ne s'ecrit jamais a cheval sur deux lignes :
        # spaCy deborde souvent sur la ligne suivante, on coupe.
        texte = ent.text.split("\n")[0]
        # "Entreprise : Lydec" -> "Lydec" (etiquette de mise en page)
        texte = re.split(r"\s*[:|]\s*", texte)[-1]
        texte = _rogner(re.sub(r"\s+", " ", texte).strip(" .,;:|-"))
        if len(texte) < 2 or len(texte) > 60 or not any(c.isalpha() for c in texte):
            continue

        cle = _normaliser(texte)
        if cle in vus or cle in _ORGS_BRUIT or cle in _MOIS_SET:
            continue
        if not _ressemble_a_une_organisation(texte, ent, chemin_csv):
            continue

        vus.add(cle)
        orgs.append(texte)

    return orgs[:MAX_ORGS]


# ==========================================================================
# 6. Fonction publique
# ==========================================================================

def extract_profile(
    text: str,
    lang: str | None = None,
    skills_csv: str | None = None,
) -> dict:
    """Transforme un texte (CV ou offre) en profil structure.

    Parametres
    ----------
    text : le texte a analyser (sortie de read_document(), ou l'offre collee).
    lang : force la langue ('fr' ou 'en'). Par defaut, elle est detectee.
    skills_csv : chemin d'un autre referentiel de competences (tests).

    Retour
    ------
    dict : {"skills": [...], "entities": {...}, "lang": "fr"}

    Exemple
    -------
    >>> profil = extract_profile("Developpeur Python, 3 ans d'experience, SQL")
    >>> profil["skills"]
    ['python', 'sql']
    >>> profil["entities"]["annees_experience"]
    3
    """
    profil_vide = {
        "skills": [],
        "entities": {"diplomes": [], "orgs": [], "durees": [],
                     "annees_experience": None},
        "lang": lang or "fr",
    }

    if not text or not text.strip():
        return profil_vide

    texte = text[:MAX_CARACTERES]
    langue = lang or detect_language(texte)
    if langue not in MODELES:
        langue = "fr"

    nlp = charger_modele(langue)
    doc = nlp(texte)

    competences = extraire_competences(doc, langue, skills_csv)

    return {
        "skills": competences,
        "entities": {
            "diplomes": _extraire_diplomes(texte),
            "orgs": _extraire_orgs(doc, skills_csv),
            "durees": _extraire_durees(texte),
            "annees_experience": _annees_experience(texte),
        },
        "lang": langue,
    }


# --------------------------------------------------------------------------
# Confort : regrouper les competences par categorie (pour l'affichage)
# --------------------------------------------------------------------------

def grouper_par_categorie(competences: list[str]) -> dict[str, list[str]]:
    """{'langage': ['python'], 'donnees': ['sql'], ...} - utile pour l'UI."""
    categories = charger_categories()
    groupes: dict[str, list[str]] = {}
    for comp in competences:
        groupes.setdefault(categories.get(comp, "autre"), []).append(comp)
    return {k: sorted(v) for k, v in sorted(groupes.items())}


if __name__ == "__main__":  # petit test en ligne de commande
    import json
    import sys

    from .parser import read_document

    if len(sys.argv) < 2:
        print("Usage : python -m src.extractor <fichier>")
        raise SystemExit(1)
    contenu = read_document(sys.argv[1])
    print(json.dumps(extract_profile(contenu), indent=2, ensure_ascii=False))
