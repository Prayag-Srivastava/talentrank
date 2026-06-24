"""
Full LangGraph workflow — the heart of TalentRank AI.

PART 5 CONCEPT: Graph Construction
───────────────────────────────────
A LangGraph workflow is:
1. Define State (what data flows through)
2. Add Nodes (functions that process state)
3. Add Edges (connections between nodes)
4. Add Conditional Edges (decision points)
5. Compile → executable graph

The graph looks like:

  START
    │
    ├── parse_jd ──────────┐
    │                       │
    ├── load_candidates ────┤ (parallel)
    │                       │
    ▼                       ▼
  vector_search
    │
    ├── [conditional] ──┐
    │                    │
    ▼                    ▼
  web_research    score_candidates (if no API key)
    │                    │
    └────────┬───────────┘
             │
             ▼
      score_candidates (if web research done)
             │
             ▼
      rank_candidates
             │
             ▼
      generate_report
             │
             ▼
           END
"""

from langgraph.graph import StateGraph, START, END
from src.graph.state import TalentRankState
from src.graph.nodes import (
    parse_jd_node,
    load_candidates_node,
    vector_search_node,
    web_research_node,
    score_candidates_node,
    rank_candidates_node,
    generate_report_node,
    should_research,
    should_continue_after_scoring,
)


def build_talentrank_graph():
    """
    Build the complete TalentRank pipeline as a LangGraph.
    
    PART 5 CONCEPT: Supervisor Pattern
    ──────────────────────────────────
    The graph itself acts as the supervisor — it orchestrates
    which agents run in which order, handles errors, and
    manages data flow between agents.
    
    Returns:
        Compiled LangGraph application ready to invoke/stream.
    """
    # Create the graph builder with our state type
    builder = StateGraph(TalentRankState)
    
    # ── Add Nodes ─────────────────────────────────────────
    builder.add_node("parse_jd", parse_jd_node)
    builder.add_node("load_candidates", load_candidates_node)
    builder.add_node("vector_search", vector_search_node)
    builder.add_node("web_research", web_research_node)
    builder.add_node("score_candidates", score_candidates_node)
    builder.add_node("rank_candidates", rank_candidates_node)
    builder.add_node("generate_report", generate_report_node)
    
    # ── Add Edges ─────────────────────────────────────────
    
    # START → parse_jd and load_candidates run first
    # Note: In LangGraph, we define sequential flow
    # For parallel, we'd use a fan-out pattern
    builder.add_edge(START, "parse_jd")
    builder.add_edge("parse_jd", "load_candidates")
    
    # After loading candidates, do vector search
    builder.add_edge("load_candidates", "vector_search")
    
    # After vector search, conditionally do web research
    builder.add_conditional_edges(
        "vector_search",
        should_research,
        {
            "web_research": "web_research",
            "score_candidates": "score_candidates",
        }
    )
    
    # After web research, score candidates
    builder.add_edge("web_research", "score_candidates")
    
    # After scoring, conditionally continue
    builder.add_conditional_edges(
        "score_candidates",
        should_continue_after_scoring,
        {
            "rank_candidates": "rank_candidates",
            "generate_report": "generate_report",
        }
    )
    
    # After ranking, generate report
    builder.add_edge("rank_candidates", "generate_report")
    
    # After report, end
    builder.add_edge("generate_report", END)
    
    # ── Compile ───────────────────────────────────────────
    graph = builder.compile()
    
    return graph


def run_pipeline(jd_text: str, candidates_file: str = None) -> TalentRankState:
    """
    Run the full TalentRank pipeline.
    
    Args:
        jd_text: The job description text
        candidates_file: Path to candidates CSV (uses default if None)
    
    Returns:
        Final state with all results
    """
    from src.config import CANDIDATES_CSV
    
    graph = build_talentrank_graph()
    
    initial_state = {
        "jd_text": jd_text,
        "candidates_file": candidates_file or str(CANDIDATES_CSV),
        "parsed_jd": None,
        "candidate_profiles": [],
        "retrieved_candidates": [],
        "market_context": "",
        "candidate_scores": [],
        "ranking_report": None,
        "final_report": "",
        "csv_path": "",
        "messages": ["🚀 Pipeline started"],
        "current_agent": "initializing",
        "errors": [],
    }
    
    # .invoke() runs the entire graph to completion
    final_state = graph.invoke(initial_state)
    
    return final_state