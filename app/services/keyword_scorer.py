import json
import re
from pathlib import Path
from difflib import SequenceMatcher
from app.ingestion.resume_parser import split_sections

# robust path to data/role_keywords.json relative to the project root
BASE = Path(__file__).resolve().parents[2]
ROLE_KW_PATH = BASE / "data" / "role_keywords.json"

with open(ROLE_KW_PATH, "r", encoding="utf8") as f:
    ROLE_KW = json.load(f)

def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())

def similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

class KeywordScorer:
    def __init__(self, role_kw=ROLE_KW, phrase_bonus=1.5):
        self.role_kw = role_kw
        self.phrase_bonus = phrase_bonus

    def detect_role(self, jd_text: str) -> str:
        jd = normalize(jd_text)
        role_scores = {}
        for role, bucket in self.role_kw.items():
            kws = bucket.get("keywords", [])
            # count exact token presence
            score = sum(1 for kw in kws if kw in jd)
            if score:
                role_scores[role] = score
        if not role_scores:
            return "general"
        return max(role_scores, key=role_scores.get)

    def score(self, jd_text: str, resume_text: str):
        """
        Accepts full resume text (cleaned), splits into sections,
        returns (keyword_score_float_between_0_1, detected_role, matched_keywords_list)
        """
        role = self.detect_role(jd_text)
        if role == "general":
            return 0.0, role, []

        resume_sections = split_sections(resume_text)
        bucket = self.role_kw.get(role, {})
        keywords = bucket.get("keywords", [])

        section_weights = {
            "skills": 0.6,
            "experience": 0.35,
            "projects_responsibilities": 0.05,
            "education": 0.0,
            "certifications_tools": 0.0
        }

        matched_weight = 0.0
        total_weight = 0.0
        matched_keywords = []

        for kw in keywords:
            kw_norm = normalize(kw)
            kw_weight = 0.0
            for sec, txt in resume_sections.items():
                w = section_weights.get(sec, 0.0)
                total_weight += w
                txt_norm = normalize(txt or "")
                if kw_norm in txt_norm:
                    kw_weight += w * (self.phrase_bonus if len(kw.split()) > 1 else 1.0)
                    matched_keywords.append(kw)
                    break
            # fuzzy fallback only on skills
            if kw_weight == 0.0:
                skills_text = normalize(resume_sections.get("skills","") or "")
                for token in set(skills_text.split()):
                    if similar(token, kw_norm) > 0.85:
                        kw_weight += section_weights.get("skills", 0.0) * 0.8
                        matched_keywords.append(kw + " (fuzzy)")
                        break

            matched_weight += kw_weight

        keyword_score = matched_weight / max(total_weight, 1e-6)
        keyword_score = min(1.0, keyword_score)
        return keyword_score, role, matched_keywords
