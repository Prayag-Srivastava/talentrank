"""
Semantic Matcher Agent — Now uses behavioral signals too.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from src.llm import get_structured_llm
from src.models import ParsedJobDescription, CandidateScore


MATCHER_PROMPT = """You are an expert talent matcher. Evaluate how well a candidate fits a specific role.

JOB REQUIREMENTS:
{jd_summary}

Required Skills: {required_skills}
Preferred Skills: {preferred_skills}
Experience Level: {experience_level}
Years Required: {years_required}

CANDIDATE FULL PROFILE:
{candidate_profile}

EVALUATION CRITERIA:

1. SKILLS MATCHING (skills_score, 0-100):
   - Exact match → confidence 0.9-1.0
   - Semantic match (different name, same skill) → 0.7-0.9
   - Partial match → 0.4-0.7
   - Missing → 0.0
   - WEIGHT skill proficiency: "advanced" > "intermediate" > "beginner"
   - WEIGHT endorsements and duration: more = stronger evidence
   
2. EXPERIENCE SCORE (0-100):
   - Match years + level: 90-100
   - Within 1-2 years: 70-90
   - Overqualified: 60-80 (boredom risk)
   - Underqualified: 20-60
   
3. ROLE FIT SCORE (0-100) — Think holistically:
   - Does their CAREER TRAJECTORY align? Are they GROWING toward this role?
   - Do their past job DESCRIPTIONS show relevant work?
   - Does their PROFILE SUMMARY show genuine interest in this domain?
   - BEHAVIORAL SIGNALS matter:
     * Open to work? → +bonus
     * High GitHub activity → +bonus for technical roles
     * High recruiter response rate → engaged candidate
     * High profile completeness → serious about job search
     * Short notice period → faster to hire
     * Verified profiles → trustworthy
   - WATCH FOR RED FLAGS in summary:
     * "Curious about AI" but no AI work → weak fit for AI role
     * Career in unrelated field (marketing → AI engineer)
     * "Wants to transition" without evidence
   
4. OVERALL SCORE formula:
   skills_score * 0.40 + experience_score * 0.25 + role_fit_score * 0.35
   
   But ADJUST overall_score based on behavioral signals:
   - Strong signals (open to work, active, verified, high github) → boost up to +5
   - Weak signals (inactive, low completeness) → reduce up to -5

BE HONEST. The challenge is to find candidates who GENUINELY fit, not just keyword matches.
Someone whose summary says "curious about AI" should NOT score high for an AI Engineer role.
Someone with deep career history in the exact domain should score high even if some keywords are missing."""


class SemanticMatcherAgent:
    """Evaluates candidate-JD fit using full profile + behavioral signals."""
    
    def __init__(self):
        self.structured_llm = get_structured_llm(CandidateScore, purpose="analysis")
    
    def match(
        self,
        candidate_profile: str,
        candidate_id: str,
        candidate_name: str,
        parsed_jd: ParsedJobDescription,
    ) -> CandidateScore:
        """Score a single candidate."""
        prompt = MATCHER_PROMPT.format(
            jd_summary=parsed_jd.role_summary,
            required_skills=", ".join(s.name for s in parsed_jd.required_skills),
            preferred_skills=", ".join(s.name for s in parsed_jd.preferred_skills),
            experience_level=parsed_jd.experience_level.value,
            years_required=parsed_jd.years_of_experience or "Not specified",
            candidate_profile=candidate_profile,
        )
        
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Score candidate {candidate_id} ({candidate_name}) for this role. Be honest and thorough."),
        ]
        
        result = self.structured_llm.invoke(messages)
        result.candidate_id = candidate_id
        result.candidate_name = candidate_name
        return result
    
    def match_batch(
        self,
        candidates: list[dict],
        parsed_jd: ParsedJobDescription,
    ) -> list[CandidateScore]:
        """Score multiple candidates. Uses profile_text if available."""
        scores = []
        for candidate in candidates:
            # Prefer the rich profile_text representation
            if candidate.get("profile_text"):
                profile = candidate["profile_text"]
            else:
                profile = "\n".join(f"{k}: {v}" for k, v in candidate.items() if v)
            
            cid = str(candidate.get("candidate_id", candidate.get("id", "unknown")))
            cname = str(candidate.get("name", "Unknown"))
            
            try:
                score = self.match(profile, cid, cname, parsed_jd)
                scores.append(score)
            except Exception as e:
                print(f"  ⚠️ Error scoring {cname}: {e}")
                continue
        
        scores.sort(key=lambda s: s.overall_score, reverse=True)
        return scores