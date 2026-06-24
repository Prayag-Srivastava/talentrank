"""
Skills Extractor Agent — Normalizes and categorizes skills from candidates.

This agent takes raw candidate data and extracts normalized skills,
making them comparable to JD requirements.

Example: 
  Raw: "3 yrs Python, worked with Django/Flask, some ML stuff"
  Extracted: [
    ExtractedSkill(name="Python", category="technical", importance="required", years=3),
    ExtractedSkill(name="Django", category="tool", importance="required"),
    ExtractedSkill(name="Flask", category="tool", importance="required"),
    ExtractedSkill(name="Machine Learning", category="technical", importance="nice_to_have"),
  ]
"""

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from src.llm import get_structured_llm
from src.models import ExtractedSkill


class CandidateSkillsExtraction(BaseModel):
    """Structured output for candidate skills extraction."""
    candidate_id: str
    normalized_skills: list[ExtractedSkill]
    experience_level: str = Field(description="junior/mid/senior/lead based on overall profile")
    primary_domain: str = Field(description="Main area of expertise")
    secondary_domains: list[str] = Field(description="Other areas of competence")
    key_strengths: list[str] = Field(description="Top 3 distinguishing strengths")


SKILLS_EXTRACTOR_PROMPT = """You are an expert at understanding technical profiles and normalizing skills.

YOUR TASK:
Given a candidate's profile data, extract and normalize their skills.

NORMALIZATION RULES:
1. Use standard names: "JS" → "JavaScript", "k8s" → "Kubernetes", "ML" → "Machine Learning"
2. Separate compound skills: "Python/Django" → "Python" + "Django"
3. Infer skills from context:
   - Title "ML Engineer" + "TensorFlow" → they know "Python" (almost certain)
   - "Built REST APIs" → "API Design" skill
   - "Led team of 5" → "Leadership" + "Mentoring" skills
4. Categorize correctly:
   - technical: Programming languages, algorithms, paradigms
   - tool: Frameworks, libraries, platforms
   - soft: Communication, leadership, mentoring
   - domain: Industry-specific knowledge (fintech, healthcare, etc.)
   - certification: AWS Solutions Architect, etc.

EXPERIENCE LEVEL determination:
- Look at years of experience, title seniority, responsibility scope
- Junior: 0-2 years, individual contributor on guided tasks
- Mid: 3-5 years, independent IC
- Senior: 5-8 years, technical decisions, mentoring
- Lead: 8+ years OR explicit leadership role

Be thorough but accurate. Don't hallucinate skills not implied by the data."""


class SkillsExtractorAgent:
    """Extracts and normalizes skills from candidate profiles."""
    
    def __init__(self):
        self.structured_llm = get_structured_llm(
            CandidateSkillsExtraction,
            purpose="parsing",
        )
    
    def extract(self, candidate_data: dict, candidate_id: str = "") -> CandidateSkillsExtraction:
        """
        Extract skills from a candidate's raw data.
        
        Args:
            candidate_data: Dict of candidate attributes
            candidate_id: Candidate identifier
        """
        profile_text = "\n".join(
            f"{k}: {v}" for k, v in candidate_data.items() if v
        )
        
        messages = [
            SystemMessage(content=SKILLS_EXTRACTOR_PROMPT),
            HumanMessage(content=f"Extract skills for candidate {candidate_id}:\n\n{profile_text}"),
        ]
        
        return self.structured_llm.invoke(messages)
    
    def extract_batch(self, candidates: list[dict]) -> list[CandidateSkillsExtraction]:
        """Extract skills from multiple candidates."""
        results = []
        for candidate in candidates:
            cid = candidate.get("candidate_id", candidate.get("id", "unknown"))
            result = self.extract(candidate, cid)
            results.append(result)
        return results