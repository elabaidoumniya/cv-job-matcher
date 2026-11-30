"""Genere les fixtures binaires (PDF et DOCX) a partir des fixtures texte.

A relancer seulement si l'on modifie les .txt :

    python tests/make_fixtures.py

Cela evite de versionner des fichiers binaires fabriques a la main et rend
les tests de parser.py reproductibles.
"""

from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"


def faire_pdf(source_txt: Path, cible_pdf: Path) -> None:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError:  # pragma: no cover
        raise SystemExit(
            "reportlab est necessaire uniquement pour regenerer les fixtures "
            "PDF : pip install reportlab\n"
            "Les fixtures deja versionnees suffisent pour lancer pytest."
        )

    styles = getSampleStyleSheet()
    corps = ParagraphStyle(
        "corps", parent=styles["Normal"], fontName="Helvetica",
        fontSize=10, leading=13,
    )
    titre = ParagraphStyle(
        "titre", parent=corps, fontName="Helvetica-Bold", fontSize=12,
        spaceBefore=8,
    )

    flux = []
    for ligne in source_txt.read_text(encoding="utf-8").split("\n"):
        if not ligne.strip():
            flux.append(Spacer(1, 6))
            continue
        # Les titres de section sont en majuscules dans nos fixtures
        style = titre if ligne.strip() == ligne.strip().upper() else corps
        flux.append(Paragraph(ligne.replace("&", "&amp;"), style))

    SimpleDocTemplate(
        str(cible_pdf), pagesize=A4,
        leftMargin=50, rightMargin=50, topMargin=50, bottomMargin=50,
    ).build(flux)


def faire_docx(source_txt: Path, cible_docx: Path) -> None:
    import docx

    document = docx.Document()
    lignes = source_txt.read_text(encoding="utf-8").split("\n")

    # On met la section COMPETENCES dans un tableau : beaucoup de CV reels
    # sont mis en page ainsi, et c'est le cas qui casse les parsers naifs.
    i = 0
    while i < len(lignes):
        ligne = lignes[i]
        if ligne.strip() == "COMPÉTENCES":
            document.add_heading("COMPÉTENCES", level=2)
            competences = []
            i += 1
            while i < len(lignes) and lignes[i].strip():
                competences.append(lignes[i].strip())
                i += 1
            table = document.add_table(rows=len(competences), cols=2)
            table.style = "Table Grid"
            for rang, contenu in enumerate(competences):
                table.cell(rang, 0).text = f"Bloc {rang + 1}"
                table.cell(rang, 1).text = contenu
            continue
        document.add_paragraph(ligne)
        i += 1

    document.save(str(cible_docx))


if __name__ == "__main__":
    faire_pdf(FIXTURES / "cv1_data_scientist_fr.txt",
              FIXTURES / "cv1_data_scientist_fr.pdf")
    faire_docx(FIXTURES / "cv2_dev_web_fr.txt",
               FIXTURES / "cv2_dev_web_fr.docx")
    print("Fixtures binaires generees dans", FIXTURES)
