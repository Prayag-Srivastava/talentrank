"""
Pydantic models for structured output from LLMs.

PART 1 CONCEPT: Structured Output
─────────────────────────────────
Instead of getting free-text from the LLM and parsing it ourselves,
we define Pydantic models and use `model.with_structured_output(Schema)`.
LangChain handles the function-calling / JSON mode behind the scenes.

This gives us:
1. Type safety — every field has a known type
2. Validation — Pydantic rejects malformed responses
3. IDE support — autocomplete on response fields
4. Reliability — no regex parsing of LLM text
"""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


# ── Enums ─────────────────────────────────────────────────

class ExperienceLevel(str, Enum):
    """Standardized experience levels extracted from JDs."""
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    PRINCIPAL = "principal"
    EXECUTIVE = "executive"


class SkillCategory(str, Enum):
    """Categories for skills to enable structured matching."""
    TECHNICAL = "technical"
    SOFT = "soft"
    DOMAIN = "domain"
    TOOL = "tool"
    CERTIFICATION = "certification"


# ── Job Description Models ────────────────────────────────

class ExtractedSkill(BaseModel):
    """A single skill extracted from a JD or candidate profile."""
    name: str = Field(description="The skill name, normalized (e.g., 'Python' not 'python programming')")
    category: SkillCategory = Field(description="Category of this skill")
    importance: str = Field(description="'required', 'preferred', or 'nice_to_have'")
    years_expected: Optional[int] = Field(default=None, description="Years of experience expected, if mentioned")


class ParsedJobDescription(BaseModel):
    """
    Complete structured output from parsing a job description.
    
    The LLM doesn't just extract keywords — it understands the role:
    - What does this person actually DO day-to-day?
    - What's the team structure?
    - What's truly required vs. wish-list?
    """
    title: str = Field(description="Job title")
    department: Optional[str] = Field(default=None, description="Department or team")
    experience_level: ExperienceLevel = Field(description="Required experience level")
    years_of_experience: Optional[int] = Field(default=None, description="Minimum years required")
    
    # The key insight: separate MUST-HAVE from NICE-TO-HAVE
    required_skills: list[ExtractedSkill] = Field(
        description="Skills explicitly marked as required or clearly essential"
    )
    preferred_skills: list[ExtractedSkill] = Field(
        description="Skills mentioned as preferred, bonus, or nice-to-have"
    )
    
    # Understanding the ROLE, not just skills
    core_responsibilities: list[str] = Field(
        description="Main things this person will do day-to-day"
    )
    role_summary: str = Field(
        description="2-3 sentence summary of what this role is really about"
    )
    
    # Context that matters for matching
    industry: Optional[str] = Field(default=None, description="Industry context if mentioned")
    team_size: Optional[str] = Field(default=None, description="Team size/structure if mentioned")
    remote_policy: Optional[str] = Field(default=None, description="Remote/hybrid/onsite if mentioned")
    
    # The "hidden requirements" — what the JD implies but doesn't say
    implied_qualities: list[str] = Field(
        description="Qualities implied by the JD but not explicitly stated (e.g., 'startup mentality' from a fast-paced environment description)"
    )


# ── Candidate Models ─────────────────────────────────────

class CandidateProfile(BaseModel):
    """Structured representation of a candidate from CSV data."""
    id: str = Field(description="Unique candidate identifier")
    name: Optional[str] = Field(default=None, description="Candidate name if available")
    current_title: Optional[str] = Field(default=None, description="Current job title")
    experience_years: Optional[float] = Field(default=None, description="Total years of experience")
    skills: list[str] = Field(default_factory=list, description="Listed skills")
    education: Optional[str] = Field(default=None, description="Education background")
    location: Optional[str] = Field(default=None, description="Location")
    summary: Optional[str] = Field(default=None, description="Profile summary or bio")
    
    # We'll populate these from the raw CSV
    raw_data: dict = Field(default_factory=dict, description="All original CSV columns")


class SkillMatch(BaseModel):
    """How well a candidate's skill matches a required skill."""
    jd_skill: str = Field(description="The skill from the JD")
    candidate_skill: Optional[str] = Field(default=None, description="Matching skill from candidate, if any")
    match_type: str = Field(description="'exact', 'semantic', 'partial', or 'missing'")
    confidence: float = Field(ge=0, le=1, description="Confidence of the match (0-1)")
    explanation: str = Field(description="Why this is/isn't a match")


class CandidateScore(BaseModel):
    """
    Complete scoring of a candidate against a JD.
    
    This is the core output — not just a number, but an EXPLANATION.
    A recruiter should read this and understand WHY this person ranked here.
    """
    candidate_id: str
    candidate_name: Optional[str] = None
    
    # Scores (0-100)
    overall_score: float = Field(ge=0, le=100, description="Overall fit score")
    skills_score: float = Field(ge=0, le=100, description="Technical skills match")
    experience_score: float = Field(ge=0, le=100, description="Experience level match")
    role_fit_score: float = Field(ge=0, le=100, description="How well they'd fit the actual role")
    
    # Detailed breakdown
    skill_matches: list[SkillMatch] = Field(description="Detailed skill-by-skill matching")
    strengths: list[str] = Field(description="Top 3-5 strengths for this role")
    gaps: list[str] = Field(description="Notable gaps or concerns")
    
    # The recruiter-friendly summary
    summary: str = Field(description="2-3 sentence recruiter-ready summary of this candidate")
    recommendation: str = Field(description="'strong_yes', 'yes', 'maybe', 'no'")


class RankingReport(BaseModel):
    """Final ranking report with all candidates scored and ranked."""
    job_title: str
    total_candidates_evaluated: int
    ranked_candidates: list[CandidateScore] = Field(
        description="Candidates sorted by overall_score descending"
    )
    insights: str = Field(
        description="Overall insights about the candidate pool — patterns, gaps, observations"
    )