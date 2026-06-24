"""
Test script that validates each part works.
Run: python scripts/test_parts.py --part 1
     python scripts/test_parts.py --part all
"""

import argparse
import sys
sys.path.insert(0, ".")

from rich.console import Console
from rich.panel import Panel

console = Console()


def test_part1():
    """Test Part 1: Foundation"""
    console.print(Panel("PART 1: Foundation", style="bold blue"))
    
    console.print("\n[yellow]Test 1: LLM Initialization[/yellow]")
    from src.llm import get_llm
    llm = get_llm("parsing")
    console.print(f"  ✅ LLM created: {type(llm).__name__}")
    
    console.print("\n[yellow]Test 2: Basic Invoke[/yellow]")
    from langchain_core.messages import SystemMessage, HumanMessage
    response = llm.invoke([
        SystemMessage(content="You are a helpful assistant. Be brief."),
        HumanMessage(content="What does a software engineer do? One sentence.")
    ])
    console.print(f"  ✅ Response: {response.content[:100]}...")
    
    console.print("\n[yellow]Test 3: Structured Output[/yellow]")
    from src.llm import get_structured_llm
    from src.models import ParsedJobDescription
    
    sample_jd = """Senior Python Developer
    Required: Python, Django, FastAPI, PostgreSQL, AWS
    Nice to have: ML, Kubernetes
    5+ years. Fast-paced fintech startup."""
    
    structured = get_structured_llm(ParsedJobDescription)
    parsed = structured.invoke([
        SystemMessage(content="Parse this job description."),
        HumanMessage(content=sample_jd)
    ])
    console.print(f"  ✅ Title: {parsed.title}")
    console.print(f"  ✅ Level: {parsed.experience_level}")
    console.print(f"  ✅ Required: {[s.name for s in parsed.required_skills]}")
    
    console.print("\n[yellow]Test 4: Streaming[/yellow]")
    console.print("  Streaming: ", end="")
    for chunk in llm.stream([HumanMessage(content="Count 1 to 5.")]):
        if chunk.content:
            print(chunk.content, end="", flush=True)
    print()
    console.print("  ✅ Streaming works!")
    
    console.print(Panel("✅ PART 1 COMPLETE", style="bold green"))


def test_part2():
    """Test Part 2: Tools & Tool Calling"""
    console.print(Panel("PART 2: Tools & Tool Calling", style="bold blue"))
    
    from src.tools import load_candidates, search_candidates_by_skill, get_all_tools
    from src.llm import get_llm
    from langchain_core.messages import HumanMessage, ToolMessage
    import pandas as pd
    from src.config import CANDIDATES_CSV
    
    console.print("\n[yellow]Test 1: Direct Tool Invocation[/yellow]")
    sample_data = pd.DataFrame({
        "candidate_id": ["C001", "C002", "C003", "C004", "C005"],
        "name": ["Alice", "Bob", "Carol", "David", "Eve"],
        "title": ["Senior Python Dev", "ML Engineer", "Full Stack", "Data Sci", "Backend"],
        "skills": [
            "Python, Django, PostgreSQL, AWS",
            "Python, TensorFlow, ML",
            "JavaScript, React, Python",
            "Python, R, SQL",
            "Python, FastAPI, K8s"
        ],
        "experience_years": [7, 5, 4, 6, 8],
    })
    sample_data.to_csv(CANDIDATES_CSV, index=False)
    
    result = load_candidates.invoke({})
    console.print(f"  ✅ load_candidates: {result[:80]}...")
    
    console.print("\n[yellow]Test 2: LLM with Bound Tools[/yellow]")
    llm = get_llm("analysis")
    tools = get_all_tools()
    llm_with_tools = llm.bind_tools(tools)
    
    response = llm_with_tools.invoke([
        HumanMessage(content="How many candidates do we have?")
    ])
    console.print(f"  ✅ Tool calls: {len(response.tool_calls)}")
    
    console.print("\n[yellow]Test 3: Tool Execution Loop[/yellow]")
    tool_map = {t.name: t for t in tools}
    messages = [HumanMessage(content="Find Python candidates.")]
    response = llm_with_tools.invoke(messages)
    messages.append(response)
    
    if response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] in tool_map:
                result = tool_map[tc["name"]].invoke(tc["args"])
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
        final = llm_with_tools.invoke(messages)
        console.print(f"  ✅ Final: {final.content[:100]}...")
    
    console.print(Panel("✅ PART 2 COMPLETE", style="bold green"))


def test_part3():
    """Test Part 3: RAG Pipeline"""
    console.print(Panel("PART 3: RAG Pipeline", style="bold blue"))
    
    from src.rag.loader import load_candidates_as_documents
    from src.rag.embeddings import get_embeddings
    from src.rag.vectorstore import CandidateVectorStore
    from src.rag.retriever import build_candidate_rag_chain
    from src.config import CANDIDATES_CSV
    import pandas as pd
    
    if not CANDIDATES_CSV.exists():
        pd.DataFrame({
            "candidate_id": [f"C{i:03d}" for i in range(1, 6)],
            "name": [f"Cand_{i}" for i in range(1, 6)],
            "skills": ["Python, Django, AWS", "Python, ML", "JS, React",
                       "Python, SQL", "Python, FastAPI"],
            "experience_years": [7, 5, 4, 6, 8],
        }).to_csv(CANDIDATES_CSV, index=False)
    
    docs = load_candidates_as_documents()
    console.print(f"  ✅ Loaded {len(docs)} documents")
    
    emb = get_embeddings()
    v = emb.embed_query("Python developer")
    console.print(f"  ✅ Embedding dim: {len(v)}")
    
    vs = CandidateVectorStore(collection_name="test_p3")
    vs.clear()
    vs.add_candidates(docs)
    results = vs.search_similar("Python AWS backend", k=3)
    console.print(f"  ✅ Similarity search: {len(results)} results")
    
    rag = build_candidate_rag_chain(vs, k=3)
    r = rag.invoke("Who knows Python?")
    console.print(f"  ✅ RAG: {r[:80]}...")
    vs.clear()
    
    console.print(Panel("✅ PART 3 COMPLETE", style="bold green"))


def test_part4():
    """Test Part 4: Single Agents"""
    console.print(Panel("PART 4: Single Agents", style="bold blue"))
    
    from src.agents.jd_parser import JDParserAgent
    from src.agents.semantic_matcher import SemanticMatcherAgent
    from src.agents.ranking_agent import RankingAgent
    
    jd = """Senior Python Dev. Required: Python, Django, AWS. 5+ years. Fintech."""
    candidates = [
        {"candidate_id": "C1", "name": "Alice", "skills": "Python, Django, AWS, Docker", "experience_years": 7},
        {"candidate_id": "C2", "name": "Bob", "skills": "Python, ML, TensorFlow", "experience_years": 5},
    ]
    
    parser = JDParserAgent()
    parsed = parser.parse(jd)
    console.print(f"  ✅ Parsed: {parsed.title} ({parsed.experience_level.value})")
    
    matcher = SemanticMatcherAgent()
    scores = matcher.match_batch(candidates, parsed)
    for s in scores:
        console.print(f"  ✅ {s.candidate_name}: {s.overall_score}/100 ({s.recommendation})")
    
    ranker = RankingAgent()
    ranking = ranker.rank(scores, parsed.title)
    console.print(f"  ✅ Ranked {ranking.total_candidates_evaluated}")
    
    console.print(Panel("✅ PART 4 COMPLETE", style="bold green"))


def test_part5():
    """Test Part 5: Multi-Agent LangGraph"""
    console.print(Panel("PART 5: Multi-Agent LangGraph", style="bold blue"))
    
    from src.graph.workflow import build_talentrank_graph, run_pipeline
    
    graph = build_talentrank_graph()
    console.print(f"  ✅ Nodes: {list(graph.nodes.keys())}")
    
    jd = "Python Developer. Required: Python, Django. 3+ years."
    console.print("  Running pipeline...")
    state = run_pipeline(jd)
    
    for m in state.get("messages", []):
        console.print(f"    {m}")
    
    if state.get("ranking_report"):
        for i, c in enumerate(state["ranking_report"].ranked_candidates[:3], 1):
            console.print(f"    #{i}: {c.candidate_name} — {c.overall_score}/100")
    
    console.print(Panel("✅ PART 5 COMPLETE", style="bold green"))


def test_part6():
    """Test Part 6: Streaming"""
    console.print(Panel("PART 6: Streaming", style="bold blue"))
    
    from src.graph.workflow import build_talentrank_graph
    from src.config import CANDIDATES_CSV
    from src.llm import get_llm
    from langchain_core.messages import HumanMessage
    
    llm = get_llm("analysis")
    console.print("  Stream: ", end="")
    for c in llm.stream([HumanMessage(content="Say hi briefly.")]):
        if c.content:
            print(c.content, end="", flush=True)
    print()
    console.print("  ✅ LLM streaming")
    
    graph = build_talentrank_graph()
    initial = {
        "jd_text": "Python Dev. Required: Python. 2+ years.",
        "candidates_file": str(CANDIDATES_CSV),
        "parsed_jd": None, "candidate_profiles": [], "retrieved_candidates": [],
        "market_context": "", "candidate_scores": [], "ranking_report": None,
        "final_report": "", "csv_path": "", "messages": ["test"],
        "current_agent": "test", "errors": [],
    }
    
    n = 0
    for u in graph.stream(initial, stream_mode="updates"):
        for name, _ in u.items():
            n += 1
    console.print(f"  ✅ {n} nodes streamed")
    
    console.print(Panel("✅ PART 6 COMPLETE", style="bold green"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, required=True,
                       help="Part number (1-6) or 'all'")
    args = parser.parse_args()
    
    tests = {
        "1": test_part1, "2": test_part2, "3": test_part3,
        "4": test_part4, "5": test_part5, "6": test_part6,
    }
    
    if args.part == "all":
        for name, func in tests.items():
            console.print(f"\n{'='*60}")
            func()
    elif args.part in tests:
        tests[args.part]()
    else:
        console.print(f"[red]Unknown part: {args.part}[/red]")