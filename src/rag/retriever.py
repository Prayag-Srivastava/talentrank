"""
RAG chain construction for candidate retrieval.

PART 3 CONCEPT: RAG Chain
─────────────────────────
RAG = Retrieval-Augmented Generation

The flow:
  1. User asks: "Find me Python developers with ML experience"
  2. Retriever finds relevant candidate documents from ChromaDB
  3. Those documents are stuffed into the LLM's context
  4. LLM generates an answer grounded in the retrieved data

This prevents hallucination — the LLM can only reference real candidates.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from src.llm import get_llm
from src.rag.vectorstore import CandidateVectorStore


def format_docs(docs):
    """Format retrieved documents into a single string for the LLM."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        formatted.append(f"--- Candidate {i} ---\n{doc.page_content}")
    return "\n\n".join(formatted)


def build_candidate_rag_chain(
    vectorstore: CandidateVectorStore,
    search_type: str = "mmr",
    k: int = 10,
):
    """
    Build a RAG chain for querying candidates.
    
    This chain:
    1. Takes a query (JD requirements, skill search, etc.)
    2. Retrieves matching candidates from ChromaDB
    3. Passes them to the LLM for analysis
    4. Returns a grounded, factual response
    
    Args:
        vectorstore: The candidate vector store
        search_type: "similarity" or "mmr"
        k: Number of candidates to retrieve
    
    Returns:
        A runnable chain: query → response
    """
    retriever = vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a talent analyst. You have access to candidate profiles 
retrieved from our database. Analyze them carefully and answer the user's question.

IMPORTANT:
- Only reference candidates that appear in the retrieved data
- If the data doesn't contain relevant candidates, say so
- Be specific — mention candidate names, skills, experience levels
- Don't make up candidates or skills

Retrieved Candidates:
{context}"""),
        ("human", "{question}"),
    ])
    
    llm = get_llm("analysis")
    
    # PART 3 CONCEPT: Chain composition
    # RunnablePassthrough passes the question through unchanged
    # The retriever runs in parallel to fetch documents
    # Then both feed into the prompt template
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain


def build_jd_matching_chain(vectorstore: CandidateVectorStore, k: int = 15):
    """
    Specialized RAG chain for matching candidates to a JD.
    
    This is the core of TalentRank:
    - Input: Full JD text
    - Output: Matched candidates with analysis
    
    The prompt instructs the LLM to:
    1. Understand the JD requirements
    2. Match each retrieved candidate
    3. Score and explain the matches
    """
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": k * 2},
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert recruiter AI. Given a job description and 
a set of candidate profiles, analyze how well each candidate matches the role.

For each candidate, consider:
1. Skills match (required vs preferred)
2. Experience level appropriateness
3. Role fit beyond just skills (culture, growth trajectory)
4. Notable strengths and gaps

Retrieved Candidates:
{context}

Provide your analysis in a structured format."""),
        ("human", """Job Description:
{jd_text}

Analyze these candidates against this JD. For each candidate, provide:
- Match quality (Strong/Good/Partial/Weak)
- Key matching skills
- Notable gaps
- Brief reasoning"""),
    ])
    
    llm = get_llm("analysis")
    
    chain = (
        {
            "context": retriever | format_docs,
            "jd_text": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain