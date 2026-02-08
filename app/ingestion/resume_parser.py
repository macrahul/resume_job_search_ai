import os
import re
from pypdf import PdfReader
from docx import Document


def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)
    return "\n".join(text)


def extract_text_from_docx(file_path: str) -> str:
    doc = Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_resume(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Resume not found: {file_path}")

    if file_path.endswith(".pdf"):
        raw_text = extract_text_from_pdf(file_path)
    elif file_path.endswith(".docx"):
        raw_text = extract_text_from_docx(file_path)
    else:
        raise ValueError("Only PDF and DOCX formats are supported")

    return clean_text(raw_text)


def split_sections(text: str) -> dict:
    text = text.lower()

    sections = {
        "skills": "",
        "experience": "",
        "education": "",
        "projects_responsibilities": "",
        "certifications_tools": ""
    }

    # ---------- SKILLS ----------
    skill_keywords = [
        "react", "java", "python", "spring", "kafka", "javascript",
        "typescript", "html", "css", "sass", "docker", "kubernetes",
        "mysql", "redis", "aws", "gcp", "graphql"
    ]

    sections["skills"] = " ".join(
        [word for word in text.split() if word in skill_keywords]
    )

    # ---------- EXPERIENCE ----------
    experience_keys = ["experience", "worked", "developed", "led", "implemented"]
    sections["experience"] = " ".join(
        [line for line in text.split(".") if any(k in line for k in experience_keys)]
    )[:2500]

    # ---------- EDUCATION ----------
    edu_keys = ["btech", "b.tech", "bachelor", "master", "mba", "education", "university"]
    sections["education"] = " ".join(
        [line for line in text.split(".") if any(k in line for k in edu_keys)]
    )

    # ---------- PROJECTS / RESPONSIBILITIES ----------
    project_keys = ["project", "built", "designed", "implemented", "developed"]
    sections["projects_responsibilities"] = " ".join(
        [line for line in text.split(".") if any(k in line for k in project_keys)]
    )[:2000]

    # ---------- CERTIFICATIONS / TOOLS ----------
    cert_keys = ["certified", "certification", "tool", "technologies", "erp", "tally"]
    sections["certifications_tools"] = " ".join(
        [line for line in text.split(".") if any(k in line for k in cert_keys)]
    )

    return sections
