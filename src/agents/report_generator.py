"""
Report Generator Agent — Creates the final human-readable report.

This agent takes the ranking data and produces:
1. A recruiter-friendly summary report
2. A CSV file of ranked candidates
"""

import pandas as pd
from langchain_core.messages import SystemMessage, HumanMessage
from src.llm import get_llm
from src.models import RankingReport
from src.config import OUTPUT_DIR


REPORT_PROMPT = """You are a professional report writer specializing in recruitment.

Create a clear, actionable hiring report based on the ranking data below.

REPORT FORMAT:
1. Executive Summary (2-3 sentences)
2. Role Overview (what we searched for)
3. Top Candidates (detailed profiles of top 5)
4. Full Rankings Table (all candidates, brief)
5. Pool Analysis (strengths, gaps, market observations)
6. Recommendations (next steps for the recruiter)

STYLE GUIDE:
- Professional but not stuffy
- Use bullet points for scanability
- Bold candidate names
- Include specific data points (scores, skills)
- Be direct about weak candidates — recruiters need honesty"""


class ReportGeneratorAgent:
    """Generates final reports and output files."""
    
    def __init__(self):
        self.llm = get_llm("creative")
    
    def generate_report(self, ranking: RankingReport) -> str:
        """Generate a text report from ranking data."""
        ranking_data = f"""
Job Title: {ranking.job_title}
Total Evaluated: {ranking.total_candidates_evaluated}
Pool Insights: {ranking.insights}

Ranked Candidates:
"""
        for i, c in enumerate(ranking.ranked_candidates, 1):
            ranking_data += f"""
#{i} — {c.candidate_name} (ID: {c.candidate_id})
  Overall: {c.overall_score}/100 | Skills: {c.skills_score} | Experience: {c.experience_score} | Role Fit: {c.role_fit_score}
  Recommendation: {c.recommendation}
  Strengths: {', '.join(c.strengths)}
  Gaps: {', '.join(c.gaps)}
  Summary: {c.summary}
"""
        
        messages = [
            SystemMessage(content=REPORT_PROMPT),
            HumanMessage(content=f"Generate a hiring report:\n{ranking_data}"),
        ]
        
        return self.llm.invoke(messages).content
    
    def save_csv(self, ranking: RankingReport, filename: str = "ranked_candidates.csv") -> str:
        """Save ranked candidates to CSV."""
        rows = []
        for rank, c in enumerate(ranking.ranked_candidates, 1):
            rows.append({
                "Rank": rank,
                "Candidate_ID": c.candidate_id,
                "Name": c.candidate_name or "",
                "Overall_Score": c.overall_score,
                "Skills_Score": c.skills_score,
                "Experience_Score": c.experience_score,
                "Role_Fit_Score": c.role_fit_score,
                "Recommendation": c.recommendation,
                "Strengths": "; ".join(c.strengths),
                "Gaps": "; ".join(c.gaps),
                "Summary": c.summary,
            })
        
        df = pd.DataFrame(rows)
        output_path = OUTPUT_DIR / filename
        df.to_csv(output_path, index=False)
        return str(output_path)