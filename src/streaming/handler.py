"""
Streaming module for TalentRank AI.

PART 6 CONCEPT: Streaming Deep Dive
────────────────────────────────────

There are multiple streaming patterns:

1. LLM .stream() — get tokens as they're generated
   for chunk in llm.stream(messages):
       print(chunk.content, end="")

2. astream_events() — granular event stream for complex chains
   async for event in chain.astream_events(input, version="v2"):
       if event["event"] == "on_chat_model_stream":
           print(event["data"]["chunk"].content)

3. LangGraph stream modes:
   - "values": full state after each node
   - "updates": only state changes per node
   - "messages": LLM message tokens (for real-time chat)
   - "debug": everything (verbose)

4. WebSocket piping (Part 12):
   Stream events → serialize → send via WebSocket → frontend renders

For TalentRank, we use:
- "updates" mode to show which agent is running
- "messages" mode for agent thinking
- "values" mode for final state
"""

import asyncio
from typing import AsyncGenerator, Callable
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.graph.workflow import build_talentrank_graph
from src.graph.state import TalentRankState
from src.config import CANDIDATES_CSV

console = Console()


def stream_pipeline_updates(jd_text: str, candidates_file: str = None):
    """
    Stream the pipeline with "updates" mode — shows each node's output.
    
    PART 6 CONCEPT: LangGraph stream modes
    ───────────────────────────────────────
    graph.stream(input, stream_mode="updates") yields:
    {
        "node_name": {
            "field1": updated_value,
            "field2": updated_value,
        }
    }
    
    This is perfect for showing pipeline progress:
    "JD Parser done ✅ → Loading candidates... → Vector search..."
    """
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
    
    console.print(Panel("🚀 TalentRank Pipeline — Streaming Updates", style="bold blue"))
    
    for update in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_output in update.items():
            # Show which node just completed
            console.print(f"\n[bold cyan]━━━ Node: {node_name} ━━━[/bold cyan]")
            
            # Show messages from this node
            messages = node_output.get("messages", [])
            for msg in messages:
                console.print(f"  {msg}")
            
            # Show errors
            errors = node_output.get("errors", [])
            for err in errors:
                console.print(f"  [red]ERROR: {err}[/red]")
            
            # Show specific outputs per node
            if "parsed_jd" in node_output and node_output["parsed_jd"]:
                jd = node_output["parsed_jd"]
                console.print(f"  📋 Title: {jd.title}")
                console.print(f"  📋 Level: {jd.experience_level.value}")
                console.print(f"  📋 Required: {[s.name for s in jd.required_skills[:5]]}")
            
            if "candidate_profiles" in node_output:
                count = len(node_output["candidate_profiles"])
                console.print(f"  👥 Loaded {count} candidates")
            
            if "retrieved_candidates" in node_output:
                count = len(node_output["retrieved_candidates"])
                console.print(f"  🔍 Retrieved {count} candidates via semantic search")
            
            if "candidate_scores" in node_output:
                scores = node_output["candidate_scores"]
                console.print(f"  📊 Scored {len(scores)} candidates")
                for s in scores[:3]:
                    console.print(f"     → {s.candidate_name}: {s.overall_score}/100")
            
            if "ranking_report" in node_output and node_output["ranking_report"]:
                ranking = node_output["ranking_report"]
                console.print(f"  🏆 Ranked {ranking.total_candidates_evaluated} candidates")
                for i, c in enumerate(ranking.ranked_candidates[:3], 1):
                    console.print(f"     #{i}: {c.candidate_name} ({c.overall_score}/100)")
            
            if "csv_path" in node_output and node_output["csv_path"]:
                console.print(f"  💾 CSV: {node_output['csv_path']}")
    
    console.print(Panel("✅ Pipeline Complete!", style="bold green"))


def stream_pipeline_values(jd_text: str, candidates_file: str = None):
    """
    Stream with "values" mode — shows full state after each node.
    
    This is more verbose but gives you the complete picture at each step.
    Useful for debugging.
    """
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
    
    step = 0
    for state_snapshot in graph.stream(initial_state, stream_mode="values"):
        step += 1
        agent = state_snapshot.get("current_agent", "unknown")
        msgs = state_snapshot.get("messages", [])
        
        console.print(f"\n[dim]Step {step} | Agent: {agent} | Messages: {len(msgs)}[/dim]")
        
        # Show latest message
        if msgs:
            console.print(f"  Latest: {msgs[-1]}")
    
    return state_snapshot  # Return final state


async def astream_pipeline_events(jd_text: str, candidates_file: str = None):
    """
    Async event streaming — most granular control.
    
    PART 6 CONCEPT: astream_events()
    ────────────────────────────────
    This yields individual events like:
    - on_chain_start, on_chain_end
    - on_chat_model_start, on_chat_model_stream, on_chat_model_end
    - on_tool_start, on_tool_end
    
    Each event has: name, event type, data, metadata.
    
    This is what you'd pipe to a WebSocket for a real-time frontend.
    """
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
    
    console.print(Panel("🔬 Event Stream (Granular)", style="bold magenta"))
    
    async for event in graph.astream_events(initial_state, version="v2"):
        event_type = event["event"]
        event_name = event.get("name", "")
        
        # Filter to interesting events
        if event_type == "on_chat_model_start":
            console.print(f"  [yellow]🤖 LLM call starting: {event_name}[/yellow]")
        
        elif event_type == "on_chat_model_stream":
            # This is token-by-token streaming from the LLM
            chunk = event["data"].get("chunk")
            if chunk and hasattr(chunk, "content") and chunk.content:
                print(chunk.content, end="", flush=True)
        
        elif event_type == "on_chat_model_end":
            print()  # Newline after streaming
            console.print(f"  [green]✅ LLM call complete: {event_name}[/green]")
        
        elif event_type == "on_tool_start":
            console.print(f"  [blue]🔧 Tool call: {event_name}[/blue]")
        
        elif event_type == "on_tool_end":
            console.print(f"  [blue]✅ Tool complete: {event_name}[/blue]")
        
        elif event_type in ("on_chain_start", "on_chain_end"):
            if "Node" in event_name or event_name in (
                "parse_jd", "load_candidates", "vector_search",
                "web_research", "score_candidates", "rank_candidates",
                "generate_report"
            ):
                status = "🟢 Start" if "start" in event_type else "🔴 End"
                console.print(f"\n  [bold]{status}: {event_name}[/bold]")


def stream_with_rich_display(jd_text: str, candidates_file: str = None):
    """
    Rich terminal display with live updating table.
    
    This is the "demo mode" — shows a beautiful terminal UI
    as the pipeline runs.
    """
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
    
    # Track pipeline progress
    node_status = {
        "parse_jd": "⏳",
        "load_candidates": "⏳",
        "vector_search": "⏳",
        "web_research": "⏳",
        "score_candidates": "⏳",
        "rank_candidates": "⏳",
        "generate_report": "⏳",
    }
    
    def build_status_table():
        table = Table(title="TalentRank Pipeline Status")
        table.add_column("Agent", style="bold")
        table.add_column("Status")
        table.add_column("Details")
        
        details = {
            "parse_jd": "Parse job description",
            "load_candidates": "Load candidate data",
            "vector_search": "Semantic candidate search",
            "web_research": "Market research",
            "score_candidates": "Score each candidate",
            "rank_candidates": "Final ranking",
            "generate_report": "Generate report + CSV",
        }
        
        for node, status in node_status.items():
            table.add_row(node, status, details.get(node, ""))
        
        return table
    
    console.print(Panel("🚀 TalentRank Pipeline", style="bold blue"))
    
    final_state = None
    for update in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_output in update.items():
            if node_name in node_status:
                errors = node_output.get("errors", [])
                if errors:
                    node_status[node_name] = "❌"
                else:
                    node_status[node_name] = "✅"
            
            # Print status
            console.print(build_status_table())
            
            # Show messages
            for msg in node_output.get("messages", []):
                console.print(f"  {msg}")
            
            console.print()
            
            final_state = node_output
    
    return final_state