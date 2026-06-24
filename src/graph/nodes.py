"""
Graph nodes — each node is a function that does ONE thing.

PART 5 CONCEPT: Nodes
─────────────────────
A node in LangGraph is a function that:
1. Receives the full state
2. Does work (calls an agent, processes data, etc.)
3. Returns a dict of state updates

The return dict is MERGED into the state:
- Regular fields: replaced
- Annotated[list, operator.add] fields: appended

IMPORTANT: Nodes should be focused. One node = one task.
Complex logic → multiple nodes connected by edges.
"""

import pandas as pd
from typing import Any
from src.graph.state import TalentRankState
from src.agents.jd_parser import JDParserAgent
from src.agents.skills_extractor import SkillsExtractorAgent
from src.agents.semantic_matcher import SemanticMatcherAgent
from src.agents.ranking_agent import RankingAgent
from src.agents.web_researcher import WebResearcherAgent
from src.agents.report_generator import ReportGeneratorAgent
from src.rag.loader import load_candidates_as_documents
from src.rag.vectorstore import CandidateVectorStore
from src.config import CANDIDATES_CSV, TOP_K_CANDIDATES


# ── Node 1: Parse JD ─────────────────────────────────────

def parse_jd_node(state: TalentRankState) -> dict:
    """
    Parse the job description into structured format.
    
    Input state: jd_text
    Output state: parsed_jd, messages
    """
    agent = JDParserAgent()
    
    try:
        parsed = agent.parse(state["jd_text"])
        return {
            "parsed_jd": parsed,
            "current_agent": "jd_parser",
            "messages": [f"✅ JD parsed: {parsed.title} ({parsed.experience_level.value})"],
        }
    except Exception as e:
        return {
            "current_agent": "jd_parser",
            "messages": [f"❌ JD parsing failed: {str(e)}"],
            "errors": [f"JD Parser: {str(e)}"],
        }


# ── Node 2: Load Candidates ──────────────────────────────

def load_candidates_node(state: TalentRankState) -> dict:
    """
    Load candidate data from CSV.
    
    Input state: candidates_file
    Output state: candidate_profiles, messages
    """
    try:
        file_path = state.get("candidates_file", str(CANDIDATES_CSV))
        df = pd.read_csv(file_path)
        
        # Convert to list of dicts
        candidates = df.to_dict(orient="records")
        
        return {
            "candidate_profiles": candidates,
            "current_agent": "data_loader",
            "messages": [f"✅ Loaded {len(candidates)} candidates from CSV"],
        }
    except Exception as e:
        return {
            "candidate_profiles": [],
            "current_agent": "data_loader",
            "messages": [f"❌ Failed to load candidates: {str(e)}"],
            "errors": [f"Data Loader: {str(e)}"],
        }


# ── Node 3: Vector Search ────────────────────────────────

def vector_search_node(state: TalentRankState) -> dict:
    """Semantic search to find most relevant candidates."""
    try:
        parsed_jd = state.get("parsed_jd")
        candidates = state.get("candidate_profiles", [])
        
        if not parsed_jd or not candidates:
            return {
                "retrieved_candidates": candidates[:TOP_K_CANDIDATES],
                "messages": ["⚠️ Skipping vector search, using all candidates"],
            }
        
        # Create documents
        docs = load_candidates_as_documents(
            file_path=state.get("candidates_file", str(CANDIDATES_CSV))
        )
        
        vs = CandidateVectorStore(collection_name="pipeline_candidates")
        vs.clear()
        vs.add_candidates(docs)
        
        # Build a rich search query
        search_query = f"""
{parsed_jd.title}
{parsed_jd.role_summary}
Required skills: {', '.join(s.name for s in parsed_jd.required_skills)}
Preferred skills: {', '.join(s.name for s in parsed_jd.preferred_skills)}
Experience level: {parsed_jd.experience_level.value}
Years required: {parsed_jd.years_of_experience or 'flexible'}
Key responsibilities: {' '.join(parsed_jd.core_responsibilities[:3])}
"""
        
        # MMR for diverse, relevant results
        results = vs.search_mmr(
            query=search_query,
            k=TOP_K_CANDIDATES,
            fetch_k=min(len(docs), TOP_K_CANDIDATES * 2),
        )
        
        # Convert results back to dicts with profile_text
        retrieved = []
        for doc in results:
            candidate_dict = dict(doc.metadata)
            candidate_dict["profile_text"] = doc.page_content  # The rich text
            for key in ["source", "type", "row_index"]:
                candidate_dict.pop(key, None)
            retrieved.append(candidate_dict)
        
        vs.clear()
        
        return {
            "retrieved_candidates": retrieved,
            "current_agent": "vector_search",
            "messages": [f"✅ Retrieved {len(retrieved)} candidates via semantic search"],
        }
    except Exception as e:
        return {
            "retrieved_candidates": state.get("candidate_profiles", [])[:TOP_K_CANDIDATES],
            "current_agent": "vector_search",
            "messages": [f"⚠️ Vector search failed, using raw: {str(e)}"],
            "errors": [f"Vector Search: {str(e)}"],
        }


# ── Node 4: Web Research ─────────────────────────────────

def web_research_node(state: TalentRankState) -> dict:
    """
    Research market context for the role.
    
    Input state: parsed_jd
    Output state: market_context, messages
    """
    try:
        parsed_jd = state.get("parsed_jd")
        if not parsed_jd:
            return {
                "market_context": "",
                "messages": ["⚠️ Skipping web research (no parsed JD)"],
            }
        
        researcher = WebResearcherAgent()
        context = researcher.research_role(
            parsed_jd.title,
            parsed_jd.industry or "",
        )
        
        return {
            "market_context": context,
            "current_agent": "web_researcher",
            "messages": [f"✅ Web research complete ({len(context)} chars)"],
        }
    except Exception as e:
        return {
            "market_context": "",
            "current_agent": "web_researcher",
            "messages": [f"⚠️ Web research failed: {str(e)}"],
            "errors": [f"Web Researcher: {str(e)}"],
        }


# ── Node 5: Score Candidates ─────────────────────────────

def score_candidates_node(state: TalentRankState) -> dict:
    """
    Score each retrieved candidate against the JD.
    
    This is the most LLM-intensive node — it calls the matcher
    for each candidate individually.
    
    Input state: retrieved_candidates, parsed_jd
    Output state: candidate_scores, messages
    """
    try:
        parsed_jd = state.get("parsed_jd")
        candidates = state.get("retrieved_candidates", [])
        
        if not parsed_jd or not candidates:
            return {
                "candidate_scores": [],
                "messages": ["❌ Cannot score: missing JD or candidates"],
            }
        
        matcher = SemanticMatcherAgent()
        scores = matcher.match_batch(candidates, parsed_jd)
        
        return {
            "candidate_scores": scores,
            "current_agent": "semantic_matcher",
            "messages": [f"✅ Scored {len(scores)} candidates"],
        }
    except Exception as e:
        return {
            "candidate_scores": [],
            "current_agent": "semantic_matcher",
            "messages": [f"❌ Scoring failed: {str(e)}"],
            "errors": [f"Semantic Matcher: {str(e)}"],
        }


# ── Node 6: Final Ranking ────────────────────────────────

def rank_candidates_node(state: TalentRankState) -> dict:
    """
    Produce the final ranking.
    
    Input state: candidate_scores, parsed_jd
    Output state: ranking_report, messages
    """
    try:
        scores = state.get("candidate_scores", [])
        parsed_jd = state.get("parsed_jd")
        
        if not scores:
            return {
                "messages": ["❌ No scores to rank"],
            }
        
        ranker = RankingAgent()
        job_title = parsed_jd.title if parsed_jd else "Unknown Role"
        ranking = ranker.rank(scores, job_title)
        
        return {
            "ranking_report": ranking,
            "current_agent": "ranking_agent",
            "messages": [f"✅ Final ranking complete: {ranking.total_candidates_evaluated} candidates ranked"],
        }
    except Exception as e:
        return {
            "current_agent": "ranking_agent",
            "messages": [f"❌ Ranking failed: {str(e)}"],
            "errors": [f"Ranking Agent: {str(e)}"],
        }


# ── Node 7: Generate Report ──────────────────────────────

def generate_report_node(state: TalentRankState) -> dict:
    """Generate the final report and CSV. Has fallback if ranking failed."""
    try:
        ranking = state.get("ranking_report")
        scores = state.get("candidate_scores", [])
        
        # If ranking failed but we have scores, build a basic report
        if not ranking and scores:
            from src.models import RankingReport
            parsed_jd = state.get("parsed_jd")
            job_title = parsed_jd.title if parsed_jd else "Unknown Role"
            
            sorted_scores = sorted(scores, key=lambda c: c.overall_score, reverse=True)
            ranking = RankingReport(
                job_title=job_title,
                total_candidates_evaluated=len(sorted_scores),
                ranked_candidates=sorted_scores,
                insights=f"Ranked {len(sorted_scores)} candidates by score (ranking step failed, using direct sort).",
            )
            print(f"  📋 Built fallback ranking from {len(sorted_scores)} scored candidates")
        
        if not ranking:
            return {
                "final_report": "No ranking data available.",
                "csv_path": "",
                "messages": ["❌ No ranking and no scores to report on"],
            }
        
        reporter = ReportGeneratorAgent()
        
        # Generate text report (with fallback)
        try:
            report = reporter.generate_report(ranking)
        except Exception as e:
            report = f"Job: {ranking.job_title}\n\nTop Candidates:\n"
            for i, c in enumerate(ranking.ranked_candidates[:10], 1):
                report += f"\n#{i} {c.candidate_name} ({c.overall_score}/100) — {c.recommendation}"
        
        # Save CSV (this is the IMPORTANT output)
        csv_path = reporter.save_csv(ranking)
        
        return {
            "final_report": report,
            "csv_path": csv_path,
            "current_agent": "report_generator",
            "messages": [f"✅ Report generated, CSV saved to {csv_path}"],
        }
    except Exception as e:
        return {
            "final_report": f"Report generation failed: {str(e)}",
            "csv_path": "",
            "current_agent": "report_generator",
            "messages": [f"❌ Report generation failed: {str(e)}"],
            "errors": [f"Report Generator: {str(e)}"],
        }


# ── Conditional Edge: Should we do web research? ─────────

def should_research(state: TalentRankState) -> str:
    """
    PART 5 CONCEPT: Conditional Edges
    ──────────────────────────────────
    Conditional edges let the graph make decisions:
    - If we have a TAVILY_API_KEY → do web research
    - If not → skip straight to scoring
    
    This function returns the name of the next node.
    """
    from src.config import TAVILY_API_KEY
    
    if TAVILY_API_KEY:
        return "web_research"
    else:
        return "score_candidates"


def should_continue_after_scoring(state: TalentRankState) -> str:
    """Check if scoring produced results."""
    scores = state.get("candidate_scores", [])
    if scores:
        return "rank_candidates"
    else:
        return "generate_report"  # Skip ranking, generate error report