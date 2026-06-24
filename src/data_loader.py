"""
Real dataset loader for the India Runs Data & AI Challenge.

Handles the rich nested structure of the Redrob candidate dataset:
- Profile info
- Career history (multiple jobs with descriptions)
- Skills with proficiency levels
- Redrob behavioral signals (the unique part of this dataset)
"""

import json
import pandas as pd
from pathlib import Path
from typing import Optional
from docx import Document as DocxDocument


def load_jsonl_candidates(file_path: str, max_candidates: Optional[int] = None) -> list[dict]:
    """Load candidates from JSONL file."""
    candidates = []
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_candidates and i >= max_candidates:
                break
            try:
                candidates.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return candidates


def load_json_candidates(file_path: str) -> list[dict]:
    """Load candidates from JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        for key in ["candidates", "data", "results"]:
            if key in data and isinstance(data[key], list):
                return data[key]
        return [data]
    return []


def build_profile_text(candidate: dict) -> str:
    """
    Build a clean, focused text representation of a candidate.
    
    This is what gets embedded for semantic search and shown to the LLM.
    We focus on what matters for matching, not noise.
    """
    parts = []
    
    profile = candidate.get("profile", {})
    
    # Identity
    if profile.get("anonymized_name"):
        parts.append(f"Name: {profile['anonymized_name']}")
    if profile.get("headline"):
        parts.append(f"Headline: {profile['headline']}")
    if profile.get("current_title"):
        parts.append(f"Current Title: {profile['current_title']}")
    if profile.get("current_company"):
        parts.append(f"Current Company: {profile['current_company']} ({profile.get('current_company_size', '?')} employees, {profile.get('current_industry', '?')})")
    if profile.get("years_of_experience"):
        parts.append(f"Total Experience: {profile['years_of_experience']} years")
    if profile.get("location"):
        parts.append(f"Location: {profile['location']}, {profile.get('country', '')}")
    
    # Summary
    if profile.get("summary"):
        parts.append(f"\nProfessional Summary:\n{profile['summary']}")
    
    # Career history
    career = candidate.get("career_history", [])
    if career:
        parts.append("\nCareer History:")
        for job in career:
            line = f"- {job.get('title', '?')} at {job.get('company', '?')}"
            if job.get('duration_months'):
                years = round(job['duration_months'] / 12, 1)
                line += f" ({years} years)"
            if job.get('is_current'):
                line += " [CURRENT]"
            parts.append(line)
            if job.get('description'):
                # Keep first 300 chars of description
                desc = job['description'][:300]
                parts.append(f"  → {desc}")
    
    # Education
    education = candidate.get("education", [])
    if education:
        parts.append("\nEducation:")
        for edu in education:
            line = f"- {edu.get('degree', '?')} in {edu.get('field_of_study', '?')} from {edu.get('institution', '?')}"
            if edu.get('grade'):
                line += f" (Grade: {edu['grade']})"
            if edu.get('tier'):
                line += f" [{edu['tier']}]"
            parts.append(line)
    
    # Skills (with proficiency)
    skills = candidate.get("skills", [])
    if skills:
        parts.append("\nSkills:")
        for skill in skills:
            if isinstance(skill, dict):
                line = f"- {skill.get('name', '?')}"
                if skill.get('proficiency'):
                    line += f" ({skill['proficiency']})"
                if skill.get('endorsements'):
                    line += f" [{skill['endorsements']} endorsements]"
                if skill.get('duration_months'):
                    line += f" - {skill['duration_months']} months"
                parts.append(line)
            else:
                parts.append(f"- {skill}")
    
    # Certifications
    certs = candidate.get("certifications", [])
    if certs:
        parts.append("\nCertifications:")
        for cert in certs:
            if isinstance(cert, dict):
                parts.append(f"- {cert.get('name', '?')}")
            else:
                parts.append(f"- {cert}")
    
    # Languages
    languages = candidate.get("languages", [])
    if languages:
        lang_strs = []
        for lang in languages:
            if isinstance(lang, dict):
                lang_strs.append(f"{lang.get('language', '?')} ({lang.get('proficiency', '?')})")
            else:
                lang_strs.append(str(lang))
        parts.append(f"\nLanguages: {', '.join(lang_strs)}")
    
    # Behavioral signals (THE UNIQUE PART)
    signals = candidate.get("redrob_signals", {})
    if signals:
        parts.append("\nPlatform Signals (Behavioral Data):")
        if signals.get("profile_completeness_score") is not None:
            parts.append(f"- Profile Completeness: {signals['profile_completeness_score']}/100")
        if signals.get("open_to_work_flag") is not None:
            parts.append(f"- Open to Work: {signals['open_to_work_flag']}")
        if signals.get("recruiter_response_rate") is not None:
            parts.append(f"- Recruiter Response Rate: {signals['recruiter_response_rate'] * 100:.0f}%")
        if signals.get("github_activity_score") is not None and signals['github_activity_score'] >= 0:
            parts.append(f"- GitHub Activity Score: {signals['github_activity_score']}/10")
        if signals.get("notice_period_days") is not None:
            parts.append(f"- Notice Period: {signals['notice_period_days']} days")
        if signals.get("preferred_work_mode"):
            parts.append(f"- Preferred Work Mode: {signals['preferred_work_mode']}")
        if signals.get("willing_to_relocate") is not None:
            parts.append(f"- Willing to Relocate: {signals['willing_to_relocate']}")
        if signals.get("expected_salary_range_inr_lpa"):
            sal = signals['expected_salary_range_inr_lpa']
            parts.append(f"- Expected Salary: ₹{sal.get('min', '?')}-{sal.get('max', '?')} LPA")
        
        # Verification status
        verifications = []
        if signals.get("verified_email"):
            verifications.append("email")
        if signals.get("verified_phone"):
            verifications.append("phone")
        if signals.get("linkedin_connected"):
            verifications.append("linkedin")
        if verifications:
            parts.append(f"- Verified: {', '.join(verifications)}")
        
        # Skill assessment scores
        assessments = signals.get("skill_assessment_scores", {})
        if assessments:
            assess_strs = [f"{k}: {v}" for k, v in assessments.items()]
            parts.append(f"- Skill Assessments: {', '.join(assess_strs)}")
    
    return "\n".join(parts)


def candidate_to_flat_dict(candidate: dict) -> dict:
    """
    Convert a nested candidate to a flat dict with the keys our agents expect.
    
    Maps:
    - profile.anonymized_name → name
    - profile.current_title → title
    - profile.years_of_experience → experience_years
    - skills (list of dicts) → skills (comma-separated string)
    - Plus a 'profile_text' field with the full rich representation
    """
    profile = candidate.get("profile", {})
    
    # Extract skill names
    skills_list = []
    for s in candidate.get("skills", []):
        if isinstance(s, dict):
            skills_list.append(s.get("name", ""))
        else:
            skills_list.append(str(s))
    skills_str = ", ".join(skills_list)
    
    # Build summary including career highlights
    career = candidate.get("career_history", [])
    career_summary = ""
    if career:
        latest = career[0]
        career_summary = f"Latest: {latest.get('title', '?')} at {latest.get('company', '?')}. "
    
    full_summary = (profile.get("summary", "") or "") + " " + career_summary
    
    return {
        "candidate_id": candidate.get("candidate_id", ""),
        "name": profile.get("anonymized_name", ""),
        "title": profile.get("current_title", ""),
        "company": profile.get("current_company", ""),
        "headline": profile.get("headline", ""),
        "skills": skills_str,
        "experience_years": profile.get("years_of_experience", 0),
        "location": f"{profile.get('location', '')}, {profile.get('country', '')}".strip(", "),
        "summary": full_summary.strip(),
        "industry": profile.get("current_industry", ""),
        # Full rich text for embeddings & LLM
        "profile_text": build_profile_text(candidate),
        # Key behavioral signals as flat fields
        "open_to_work": candidate.get("redrob_signals", {}).get("open_to_work_flag", False),
        "github_activity_score": candidate.get("redrob_signals", {}).get("github_activity_score", -1),
        "recruiter_response_rate": candidate.get("redrob_signals", {}).get("recruiter_response_rate", 0),
        "profile_completeness": candidate.get("redrob_signals", {}).get("profile_completeness_score", 0),
        "notice_period_days": candidate.get("redrob_signals", {}).get("notice_period_days", -1),
        "preferred_work_mode": candidate.get("redrob_signals", {}).get("preferred_work_mode", ""),
    }


def candidates_to_dataframe(candidates: list[dict]) -> pd.DataFrame:
    """Convert candidates to DataFrame with clean schema."""
    flat = [candidate_to_flat_dict(c) for c in candidates]
    df = pd.DataFrame(flat)
    return df


def load_docx(file_path: str) -> str:
    """Load text from .docx file."""
    doc = DocxDocument(file_path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def prepare_dataset(
    source_dir: str,
    output_csv: str,
    max_candidates: int = 50,
    use_sample: bool = True,
):
    """Prepare dataset for the pipeline."""
    source = Path(source_dir)
    
    if use_sample:
        sample_file = source / "sample_candidates.json"
        if sample_file.exists():
            print(f"Loading sample candidates from {sample_file}...")
            candidates = load_json_candidates(str(sample_file))
        else:
            use_sample = False
    
    if not use_sample:
        jsonl_file = source / "candidates.jsonl"
        print(f"Loading from {jsonl_file} (limit: {max_candidates})...")
        candidates = load_jsonl_candidates(str(jsonl_file), max_candidates)
    
    print(f"Loaded {len(candidates)} candidates")
    
    if max_candidates and len(candidates) > max_candidates:
        candidates = candidates[:max_candidates]
        print(f"Limited to {len(candidates)} candidates")
    
    df = candidates_to_dataframe(candidates)
    print(f"DataFrame columns: {list(df.columns)}")
    
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Saved to {output_path}")
    
    return df


def extract_jd_from_dataset(source_dir: str, output_txt: str) -> str:
    """Extract JD from .docx file."""
    source = Path(source_dir)
    docx_file = source / "job_description.docx"
    
    if not docx_file.exists():
        raise FileNotFoundError(f"JD not found: {docx_file}")
    
    print(f"Reading {docx_file}...")
    jd_text = load_docx(str(docx_file))
    
    output_path = Path(output_txt)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(jd_text, encoding="utf-8")
    print(f"✅ JD saved to {output_path} ({len(jd_text)} chars)")
    
    return jd_text