"""
Tool definitions for TalentRank AI.

PART 2 CONCEPT: @tool decorator
────────────────────────────────
The @tool decorator converts a regular Python function into a LangChain Tool.
When you bind tools to an LLM with `llm.bind_tools([...])`, LangChain:
1. Sends the function name, description, and parameter schema to the LLM
2. The LLM decides WHEN to call which tool
3. The LLM generates the ARGUMENTS (not the code)
4. YOUR code executes the function
5. The result goes back to the LLM as a ToolMessage

PART 2 CONCEPT: bind_tools() + ToolMessage
───────────────────────────────────────────
The manual tool execution loop:
  1. llm_with_tools = llm.bind_tools([tool1, tool2])
  2. response = llm_with_tools.invoke(messages)
  3. if response.tool_calls:
        for call in response.tool_calls:
            result = tool.invoke(call["args"])
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
  4. final = llm_with_tools.invoke(messages)  # LLM sees tool results

PART 2 CONCEPT: Tavily Web Search
──────────────────────────────────
Tavily is a search API designed for LLMs. Unlike Google, it returns
clean, parsed content ready for LLM consumption.
"""

import pandas as pd
from typing import Optional
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from src.config import CANDIDATES_CSV, TAVILY_API_KEY


# ── Web Search Tool ───────────────────────────────────────

def get_web_search_tool(max_results: int = 5) -> TavilySearchResults:
    """
    Create a Tavily web search tool.
    
    This is used by the Web Researcher agent to:
    - Look up companies mentioned in candidate profiles
    - Research industry trends for better JD understanding
    - Verify candidate claims (public profiles, etc.)
    
    Tavily returns structured results with:
    - url, title, content (cleaned text)
    - Much better for LLMs than raw Google results
    """
    return TavilySearchResults(
        max_results=max_results,
        search_depth="advanced",  # Better quality results
        include_answer=True,      # Tavily's own AI summary
    )


# ── Candidate Data Tools ─────────────────────────────────

@tool
def load_candidates(file_path: Optional[str] = None) -> str:
    """
    Load candidate data from CSV and return a summary.
    Use this to understand what candidate data is available.
    
    Returns a summary of columns, row count, and sample data.
    """
    path = file_path or str(CANDIDATES_CSV)
    try:
        df = pd.read_csv(path)
        summary = {
            "total_candidates": len(df),
            "columns": list(df.columns),
            "sample_rows": df.head(3).to_dict(orient="records"),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        }
        return str(summary)
    except FileNotFoundError:
        return f"Error: File not found at {path}"
    except Exception as e:
        return f"Error loading candidates: {str(e)}"


@tool
def search_candidates_by_skill(skill: str, file_path: Optional[str] = None) -> str:
    """
    Search candidates who have a specific skill.
    Performs case-insensitive search across all text columns.
    
    Args:
        skill: The skill to search for (e.g., "Python", "machine learning")
    
    Returns:
        Matching candidates with their details.
    """
    path = file_path or str(CANDIDATES_CSV)
    try:
        df = pd.read_csv(path)
        
        # Search across all string columns
        mask = pd.Series([False] * len(df))
        for col in df.select_dtypes(include=["object"]).columns:
            mask |= df[col].str.contains(skill, case=False, na=False)
        
        matches = df[mask]
        
        if len(matches) == 0:
            return f"No candidates found with skill: {skill}"
        
        return f"Found {len(matches)} candidates with '{skill}':\n{matches.to_string()}"
    except Exception as e:
        return f"Error searching candidates: {str(e)}"


@tool
def get_candidate_details(candidate_id: str, file_path: Optional[str] = None) -> str:
    """
    Get full details of a specific candidate by their ID.
    
    Args:
        candidate_id: The unique identifier of the candidate.
    
    Returns:
        All available information about this candidate.
    """
    path = file_path or str(CANDIDATES_CSV)
    try:
        df = pd.read_csv(path)
        
        # Try to find by ID column (check common ID column names)
        id_cols = [c for c in df.columns if 'id' in c.lower()]
        
        for col in id_cols:
            match = df[df[col].astype(str) == str(candidate_id)]
            if len(match) > 0:
                return match.iloc[0].to_string()
        
        # Fallback: try index
        try:
            idx = int(candidate_id)
            if idx < len(df):
                return df.iloc[idx].to_string()
        except ValueError:
            pass
        
        return f"Candidate '{candidate_id}' not found"
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def analyze_skill_distribution(file_path: Optional[str] = None) -> str:
    """
    Analyze the distribution of skills across all candidates.
    Useful for understanding what skills are common vs rare in the candidate pool.
    
    Returns:
        Frequency analysis of skills found in candidate profiles.
    """
    path = file_path or str(CANDIDATES_CSV)
    try:
        df = pd.read_csv(path)
        
        # Find columns that likely contain skills
        skill_cols = [c for c in df.columns if any(
            kw in c.lower() for kw in ['skill', 'tech', 'stack', 'competenc']
        )]
        
        if not skill_cols:
            # Fallback: analyze all text columns
            skill_cols = df.select_dtypes(include=["object"]).columns.tolist()
        
        # Count skill mentions
        from collections import Counter
        skill_counts = Counter()
        
        for col in skill_cols:
            for value in df[col].dropna():
                # Split by common delimiters
                for delimiter in [',', ';', '|', '/']:
                    if delimiter in str(value):
                        skills = [s.strip() for s in str(value).split(delimiter)]
                        skill_counts.update(skills)
                        break
                else:
                    skill_counts[str(value).strip()] += 1
        
        top_skills = skill_counts.most_common(30)
        return f"Top skills in candidate pool:\n" + "\n".join(
            f"  {skill}: {count}" for skill, count in top_skills
        )
    except Exception as e:
        return f"Error analyzing skills: {str(e)}"


@tool
def compare_candidates(candidate_ids: list[str], file_path: Optional[str] = None) -> str:
    """
    Compare multiple candidates side by side.
    
    Args:
        candidate_ids: List of candidate IDs to compare.
    
    Returns:
        Side-by-side comparison of the specified candidates.
    """
    path = file_path or str(CANDIDATES_CSV)
    try:
        df = pd.read_csv(path)
        id_cols = [c for c in df.columns if 'id' in c.lower()]
        
        results = []
        for cid in candidate_ids:
            for col in id_cols:
                match = df[df[col].astype(str) == str(cid)]
                if len(match) > 0:
                    results.append(match.iloc[0])
                    break
        
        if not results:
            return "No matching candidates found"
        
        comparison_df = pd.DataFrame(results)
        return f"Comparison of {len(results)} candidates:\n{comparison_df.to_string()}"
    except Exception as e:
        return f"Error: {str(e)}"


# ── Tool Registry ─────────────────────────────────────────

def get_all_tools():
    """Return all available tools for agents."""
    tools = [
        load_candidates,
        search_candidates_by_skill,
        get_candidate_details,
        analyze_skill_distribution,
        compare_candidates,
    ]
    
    # Add web search if API key is available
    if TAVILY_API_KEY:
        tools.append(get_web_search_tool())
    
    return tools


def get_data_tools():
    """Return only data-related tools (no web search)."""
    return [
        load_candidates,
        search_candidates_by_skill,
        get_candidate_details,
        analyze_skill_distribution,
        compare_candidates,
    ]


def get_research_tools():
    """Return web research tools."""
    tools = []
    if TAVILY_API_KEY:
        tools.append(get_web_search_tool())
    return tools