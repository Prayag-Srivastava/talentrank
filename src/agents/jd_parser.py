"""
JD Parser Agent — Understands what a job REALLY needs.

PART 4 CONCEPT: create_agent / Agent Deep Dive
───────────────────────────────────────────────
An agent is an LLM in a loop:
  1. LLM receives messages (system prompt + conversation)
  2. LLM decides: should I call a tool, or respond directly?
  3. If tool call → execute tool → add result → go to step 1
  4. If direct response → done

The system prompt is CRITICAL. It defines:
  - WHO the agent is (role, expertise)
  - WHAT it should do (specific task)
  - HOW it should think (reasoning approach)
  - WHAT FORMAT to use (output structure)

PART 4 CONCEPT: System Prompts (Advanced)
─────────────────────────────────────────
A good system prompt has:
1. Role definition (who you are)
2. Task description (what to do)
3. Reasoning instructions (how to think)
4. Output format (what to produce)
5. Edge cases (what to watch for)
6. Examples (if helpful)
"""

from langchain_core.messages import SystemMessage, HumanMessage
from src.llm import get_structured_llm, get_llm
from src.models import ParsedJobDescription


# System prompt for the JD Parser
JD_PARSER_SYSTEM_PROMPT = """You are an expert technical recruiter and job description analyst.

YOUR TASK:
Parse the provided job description and extract structured information.
Go BEYOND keyword extraction — understand what the role truly needs.

HOW TO THINK:
1. Read the ENTIRE JD first. Don't start extracting until you understand the full picture.
2. Distinguish between REQUIRED skills and NICE-TO-HAVE skills.
   - "Must have", "Required", "X years of Y" → Required
   - "Bonus", "Nice to have", "Preferred", "Experience with" (vague) → Preferred
3. Look for IMPLIED requirements:
   - "Fast-paced startup" → implies adaptability, wearing multiple hats
   - "Cross-functional teams" → implies communication skills
   - "Production systems" → implies debugging, monitoring experience
4. Determine the TRUE experience level:
   - Don't just look at "Senior" in the title
   - Look at responsibilities: "mentor junior devs" = senior+
   - Look at years: "10+ years" but title says "Engineer" = really senior

WATCH OUT FOR:
- JDs that list everything (kitchen sink JDs) — prioritize what's really needed
- Conflicting signals (junior title but senior responsibilities)
- Skills listed in "tools we use" vs "skills you need" — different things
- Industry jargon that maps to standard skills (e.g., "ETL" = data engineering)

OUTPUT:
Fill in ALL fields of the structured output accurately. Be thorough."""


class JDParserAgent:
    """
    Parses a job description into structured format.
    
    This agent doesn't use tools — it's a pure LLM extraction task.
    The "agent" part is that it follows a sophisticated reasoning process
    guided by the system prompt, not just pattern matching.
    """
    
    def __init__(self):
        self.structured_llm = get_structured_llm(
            ParsedJobDescription,
            purpose="parsing",  # temperature=0 for consistency
        )
    
    def parse(self, jd_text: str) -> ParsedJobDescription:
        """
        Parse a job description into structured format.
        
        Args:
            jd_text: Raw job description text
        
        Returns:
            ParsedJobDescription with all fields populated
        """
        messages = [
            SystemMessage(content=JD_PARSER_SYSTEM_PROMPT),
            HumanMessage(content=f"Parse this job description:\n\n{jd_text}"),
        ]
        
        return self.structured_llm.invoke(messages)
    
    def parse_with_context(self, jd_text: str, company_info: str = "") -> ParsedJobDescription:
        """
        Parse a JD with additional company context.
        
        Extra context helps the LLM understand implied requirements.
        E.g., knowing it's a startup vs enterprise changes interpretation.
        """
        context = ""
        if company_info:
            context = f"\n\nAdditional context about the company:\n{company_info}"
        
        messages = [
            SystemMessage(content=JD_PARSER_SYSTEM_PROMPT),
            HumanMessage(content=f"Parse this job description:{context}\n\n{jd_text}"),
        ]
        
        return self.structured_llm.invoke(messages)