"""
Web Researcher Agent — Enriches analysis with web data.

PART 2+4 COMBINATION:
Uses tools (Part 2) within an agent (Part 4).

This agent uses Tavily web search to:
1. Research companies mentioned in candidate profiles
2. Look up industry trends for better matching
3. Verify skills and technologies mentioned
"""

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from src.llm import get_llm
from src.tools import get_web_search_tool
from src.config import TAVILY_API_KEY


WEB_RESEARCHER_PROMPT = """You are a talent research analyst. You use web search to 
gather additional context for candidate evaluation.

Your search goals:
1. Industry trends — what skills are most valued right now?
2. Company research — what do companies mentioned in candidate profiles do?
3. Technology validation — are the technologies listed current or outdated?
4. Salary/market data — what's the market rate for this role?

RULES:
- Make focused, specific searches
- Don't search for candidates personally (privacy)
- Summarize findings concisely
- Focus on what's RELEVANT to the hiring decision"""


class WebResearcherAgent:
    """Uses web search to enrich candidate evaluation context."""
    
    def __init__(self):
        self.llm = get_llm("analysis")
        self.search_tool = get_web_search_tool() if TAVILY_API_KEY else None
    
    def research_role(self, job_title: str, industry: str = "") -> str:
        """
        Research market context for a specific role.
        
        This implements the manual tool execution loop from Part 2:
        1. LLM decides what to search
        2. We execute the search
        3. LLM summarizes findings
        """
        if not self.search_tool:
            return "Web search unavailable (no TAVILY_API_KEY)"
        
        llm_with_tools = self.llm.bind_tools([self.search_tool])
        tool_map = {self.search_tool.name: self.search_tool}
        
        messages = [
            SystemMessage(content=WEB_RESEARCHER_PROMPT),
            HumanMessage(content=f"""Research the following role to understand market context:
            
Role: {job_title}
Industry: {industry or 'Not specified'}

Search for:
1. What skills are most in demand for this role in 2024-2025?
2. What's the typical salary range?
3. What are emerging trends in this space?

Make 1-2 focused searches and summarize your findings."""),
        ]
        
        # Tool execution loop (Part 2 concept)
        max_iterations = 3
        for _ in range(max_iterations):
            response = llm_with_tools.invoke(messages)
            messages.append(response)
            
            if not response.tool_calls:
                # LLM is done — return its final response
                return response.content
            
            # Execute each tool call
            for tc in response.tool_calls:
                tool_name = tc["name"]
                if tool_name in tool_map:
                    result = tool_map[tool_name].invoke(tc["args"])
                    messages.append(ToolMessage(
                        content=str(result),
                        tool_call_id=tc["id"],
                    ))
        
        # If we hit max iterations, get a final response
        return llm_with_tools.invoke(messages).content