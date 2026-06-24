"""
Graph state definition.

PART 5 CONCEPT: LangGraph State
────────────────────────────────
In LangGraph, the "state" is a TypedDict that flows through the graph.
Every node receives the current state and returns updates to it.

Think of it as a shared whiteboard:
- Node A writes parsed JD
- Node B reads parsed JD, writes candidate scores
- Node C reads scores, writes final ranking

The Annotated[list, operator.add] pattern means:
"When a node returns a list for this field, APPEND to existing list, don't replace."
This is crucial for accumulating results across nodes.
"""

from typing import Annotated, Optional
from typing_extensions import TypedDict
import operator

from src.models import (
    ParsedJobDescription,
    CandidateScore,
    RankingReport,
)


class TalentRankState(TypedDict):
    """
    Shared state for the TalentRank pipeline.
    
    Data flows through this state as agents process it:
    
    Input → jd_text
    Parser → parsed_jd
    Loader → candidate_profiles (raw dicts)
    Retriever → retrieved_candidates (from vector search)
    Researcher → market_context
    Matcher → candidate_scores (accumulated)
    Ranker → ranking_report
    Reporter → final_report, csv_path
    
    The `messages` list tracks agent communications for debugging.
    """
    
    # ── Input ─────────────────────────────────────────────
    jd_text: str  # Raw job description text
    candidates_file: str  # Path to candidates CSV
    
    # ── Pipeline Data ─────────────────────────────────────
    parsed_jd: Optional[ParsedJobDescription]  # From JD Parser
    candidate_profiles: list[dict]  # Raw candidate data
    retrieved_candidates: list[dict]  # After vector search filtering
    market_context: str  # From Web Researcher
    
    # Annotated with operator.add → each node APPENDS scores, not replaces
    candidate_scores: Annotated[list[CandidateScore], operator.add]
    
    ranking_report: Optional[RankingReport]  # From Ranker
    final_report: str  # Generated text report
    csv_path: str  # Path to output CSV
    
    # ── Tracking ──────────────────────────────────────────
    messages: Annotated[list[str], operator.add]  # Agent log messages
    current_agent: str  # Which agent is currently running
    errors: Annotated[list[str], operator.add]  # Error tracking