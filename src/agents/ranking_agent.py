"""
Ranking Agent — Final ranked report with fallback logic.

If LLM ranking fails (e.g., token limits), falls back to using 
the pre-computed scores directly.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from src.llm import get_structured_llm, invoke_with_retry
from src.models import CandidateScore, RankingReport


RANKING_PROMPT = """You are a senior recruitment director.

Role: {job_title}

Pre-scored candidates (already sorted by overall_score):
{candidate_summaries}

YOUR TASK:
1. Keep the existing scores and rankings (they're already good)
2. Provide pool-level INSIGHTS (2-3 sentences about patterns, gaps, observations)

Output a complete RankingReport with all candidates in the same order.

IMPORTANT: Be CONCISE in candidate fields to fit within token limits.
Keep summaries to 1 sentence. Keep strengths/gaps to 2-3 items each."""


class RankingAgent:
    """Produces final ranked report with fallback logic."""
    
    def __init__(self):
        # Use 70B model with HIGHER token limit for big JSON output
        self.structured_llm = get_structured_llm(
            RankingReport,
            purpose="analysis",
            use_heavy=True,
            max_tokens=8192,
        )
    
    def rank(
        self,
        candidates: list[CandidateScore],
        job_title: str,
    ) -> RankingReport:
        """Produce final ranking. Falls back to direct sorting if LLM fails."""
        # Sort by score
        candidates = sorted(candidates, key=lambda c: c.overall_score, reverse=True)
        
        try:
            return self._llm_rank(candidates, job_title)
        except Exception as e:
            print(f"  ⚠️ LLM ranking failed: {str(e)[:100]}")
            print(f"  → Falling back to direct sorted ranking")
            return self._fallback_rank(candidates, job_title)
    
    def _llm_rank(
        self,
        candidates: list[CandidateScore],
        job_title: str,
    ) -> RankingReport:
        """LLM-powered ranking with insights."""
        summaries = []
        for i, c in enumerate(candidates, 1):
            summary = (
                f"#{i} {c.candidate_name} (ID: {c.candidate_id}): "
                f"Overall {c.overall_score}/100 | "
                f"Rec: {c.recommendation} | "
                f"Strengths: {', '.join(c.strengths[:2])} | "
                f"Gaps: {', '.join(c.gaps[:2])}"
            )
            summaries.append(summary)
        
        prompt = RANKING_PROMPT.format(
            job_title=job_title,
            candidate_summaries="\n".join(summaries),
        )
        
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Produce the final report with all {len(candidates)} candidates. Be concise."),
        ]
        
        return invoke_with_retry(self.structured_llm, messages)
    
    def _fallback_rank(
        self,
        candidates: list[CandidateScore],
        job_title: str,
    ) -> RankingReport:
        """Fallback: Use pre-computed scores directly (no LLM)."""
        strong = sum(1 for c in candidates if c.overall_score >= 80)
        good = sum(1 for c in candidates if 60 <= c.overall_score < 80)
        weak = sum(1 for c in candidates if c.overall_score < 60)
        
        insights = (
            f"Pool of {len(candidates)} candidates evaluated: "
            f"{strong} strong fits (80+), "
            f"{good} potential fits (60-80), "
            f"{weak} weak fits (<60). "
        )
        
        if strong == 0:
            insights += "No standout candidates — consider broadening search."
        elif strong >= 3:
            insights += "Good shortlist with multiple strong candidates."
        else:
            insights += f"Top candidate{'s' if strong > 1 else ''} clearly stand{'s' if strong == 1 else ''} out."
        
        return RankingReport(
            job_title=job_title,
            total_candidates_evaluated=len(candidates),
            ranked_candidates=candidates,
            insights=insights,
        )