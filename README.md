# TalentRank AI — Updated README

Here's the cleaned-up, updated README that includes everything we've fixed and learned. Save this as `README.md` in your project root:

```markdown
# TalentRank AI 🎯

AI-powered candidate ranking system that reads a job description, understands what the role truly needs, and ranks candidates by genuine fit — not keyword matching.

Built for the **India Runs Data & AI Challenge** by Redrob.

## What This Does

You give it:
1. A **Job Description** (text file)
2. A **Candidates Dataset** (JSON/JSONL from the challenge)

It returns:
1. A **Ranked CSV** (`data/output/ranked_candidates.csv`) with scores, explanations, and recommendations
2. A **Text Report** with insights about the candidate pool
3. **Real-time streaming** of the pipeline as it works

## Current Status

✅ **Fully working end-to-end** on the real Redrob dataset (50 candidates from `sample_candidates.json`).  
✅ Successfully ranked all 25 retrieved candidates with scores, strengths, gaps, and recommendations.  
✅ Output CSV ready for submission format adaptation.

## How It Works (Architecture)

```
JD Text File
    │
    ▼
┌──────────────┐
│  JD Parser   │ → Understands role beyond keywords
│  Agent       │   Separates required vs preferred skills
└──────────────┘   Identifies implied qualities
    │
    ▼
┌──────────────┐
│  Data Loader │ → Reads candidates from JSON/JSONL/CSV
│              │   Handles nested structures (career, skills, signals)
└──────────────┘
    │
    ▼
┌──────────────┐
│  Vector      │ → Semantic search via ChromaDB
│  Search      │   Finds candidates similar to JD requirements
│  (RAG)       │   Uses MMR for diversity
└──────────────┘
    │
    ▼
┌──────────────┐
│  Web         │ → Tavily search for market context
│  Researcher  │   (Optional — runs if TAVILY_API_KEY exists)
└──────────────┘
    │
    ▼
┌──────────────┐
│  Semantic    │ → LLM scores each candidate (1-by-1)
│  Matcher     │   Uses 8B model for speed/cost efficiency
│  Agent       │   Considers behavioral signals
└──────────────┘
    │
    ▼
┌──────────────┐
│  Ranking     │ → Final ranking with pool insights
│  Agent       │   Uses 70B model for quality
└──────────────┘   Falls back to direct sort if LLM fails
    │
    ▼
┌──────────────┐
│  Report      │ → Generates text report + saves CSV
│  Generator   │
└──────────────┘
    │
    ▼
data/output/ranked_candidates.csv
```

All agents are orchestrated by **LangGraph**.

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| LLM (Scoring) | Groq Llama 3.1 8B Instant | Fast, cheap on tokens |
| LLM (Ranking) | Groq Llama 3.3 70B Versatile | Higher quality for final ranking |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Free, local, no API needed |
| Vector Store | ChromaDB | Lightweight, file-based |
| Orchestration | LangGraph | Multi-agent graph workflows |
| Framework | LangChain | LLM abstraction layer |
| Web Search | Tavily | Optional — for market context |
| Language | Python 3.11+ | Required |

## Quick Start

### 1. Clone the Repo

```bash
git clone https://github.com/YOUR_USERNAME/talentrank.git
cd talentrank
```

### 2. Install Dependencies

```bash
pip install langchain langchain-groq langchain-community langchain-chroma langchain-huggingface langgraph tavily-python chromadb pandas pydantic python-dotenv rich sentence-transformers python-docx
```

### 3. Set Up API Keys

Create a `.env` file in project root:

```env
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here
LANGSMITH_TRACING=false
LANGCHAIN_TRACING_V2=false
```

**Get keys:**
- **Groq** (required): https://console.groq.com/keys — FREE (100K tokens/day)
- **Tavily** (optional): https://tavily.com — FREE tier (1000 searches/month)

> **Note on Groq limits:** Free tier gives 100K tokens/day. One full pipeline run uses ~30K tokens. So you can run it ~3 times per day. If you hit limits, create another Groq account with a different email for more tokens.

### 4. Get the Challenge Dataset

Download from the challenge link. Unzip it. You'll have:
```
India_runs_data_and_ai_challenge/
├── candidates.jsonl          # 465MB, full candidate database
├── sample_candidates.json    # 294KB, 50 candidates (we use this by default)
├── job_description.docx      # The actual JD
├── candidate_schema.json     # Schema documentation
├── sample_submission.xlsx    # Expected output format
└── submission_spec.docx      # Submission rules
```

### 5. Prepare the Data

```bash
python scripts/prepare_data.py --source "PATH/TO/India_runs_data_and_ai_challenge"
```

This converts the challenge dataset into our format:
- `data/candidates.csv` — Flattened candidate data with rich `profile_text` field
- `data/job_descriptions/challenge_jd.txt` — JD extracted from .docx

To use the full JSONL dataset (more candidates, more API tokens):
```bash
python scripts/prepare_data.py --source "PATH" --full --max 200
```

### 6. Verify Everything Works

```bash
python scripts/test_parts.py --part 1
python scripts/test_parts.py --part 2
python scripts/test_parts.py --part 3
python scripts/test_parts.py --part 4
python scripts/test_parts.py --part 5
python scripts/test_parts.py --part 6
```

All should print `✅ PART X COMPLETE`. Part 3 will download ~80MB HuggingFace embedding model on first run.

### 7. Run the Pipeline

```bash
# With streaming (recommended)
python scripts/run_pipeline.py --jd data/job_descriptions/challenge_jd.txt --stream updates

# Pretty live-updating display
python scripts/run_pipeline.py --jd data/job_descriptions/challenge_jd.txt --stream rich

# No streaming, just final result
python scripts/run_pipeline.py --jd data/job_descriptions/challenge_jd.txt --stream none
```

**Expected runtime: 3-5 minutes** for 25 candidates.

### 8. Check Output

- **Ranked CSV**: `data/output/ranked_candidates.csv` ← **THIS IS THE FINAL DELIVERABLE**
- **Pipeline graph visualization**: `data/output/graph.png`

## Project Structure

```
talentrank/
├── .env                        # API keys (NEVER commit)
├── .gitignore
├── README.md                   # This file
│
├── data/
│   ├── candidates.csv          # Processed candidates (generated)
│   ├── job_descriptions/
│   │   └── challenge_jd.txt    # JD (generated)
│   └── output/
│       ├── ranked_candidates.csv   # FINAL OUTPUT
│       └── graph.png
│
├── src/
│   ├── config.py               # All settings (models, paths, thresholds)
│   ├── models.py               # Pydantic schemas for LLM outputs
│   ├── llm.py                  # LLM init + retry logic
│   ├── tools.py                # @tool definitions
│   ├── data_loader.py          # Loads challenge dataset (JSONL/JSON/docx)
│   │
│   ├── rag/                    # Retrieval-Augmented Generation
│   │   ├── loader.py           # Candidates → Documents
│   │   ├── embeddings.py       # HuggingFace embedding setup
│   │   ├── vectorstore.py      # ChromaDB wrapper
│   │   └── retriever.py        # RAG chains
│   │
│   ├── agents/                 # Individual AI agents
│   │   ├── jd_parser.py        # JD → structured format
│   │   ├── skills_extractor.py # Normalize candidate skills
│   │   ├── semantic_matcher.py # Score candidates against JD
│   │   ├── ranking_agent.py    # Final ranking (with fallback)
│   │   ├── web_researcher.py   # Market research via Tavily
│   │   └── report_generator.py # Report + CSV generation
│   │
│   ├── graph/                  # LangGraph orchestration
│   │   ├── state.py            # Shared state TypedDict
│   │   ├── nodes.py            # Node functions
│   │   └── workflow.py         # Graph construction
│   │
│   └── streaming/
│       └── handler.py          # Streaming modes
│
├── scripts/
│   ├── prepare_data.py         # Convert challenge dataset to our format
│   ├── run_pipeline.py         # Main runner
│   ├── run_streaming.py        # Streaming demo
│   └── test_parts.py           # Part-by-part tests
│
└── chroma_db/                  # Generated, gitignored
```

## How Each Part Works

### Part 1: Foundation (`src/llm.py`, `src/models.py`)

LLM setup and Pydantic schemas for structured output.

```python
# Instead of parsing raw text:
response = llm.invoke("Parse this JD...")  # returns string

# We get typed Python objects:
structured = llm.with_structured_output(ParsedJobDescription)
result = structured.invoke("Parse this JD...")
print(result.title)  # "Senior AI Engineer"
```

`src/llm.py` also has `invoke_with_retry()` — automatically retries on rate limits with delays.

---

### Part 2: Tools (`src/tools.py`)

`@tool` decorator turns functions into LLM-callable tools. Available tools:
- `load_candidates`, `search_candidates_by_skill`, `get_candidate_details`
- `analyze_skill_distribution`, `compare_candidates`
- `TavilySearchResults` (web search)

---

### Part 3: RAG Pipeline (`src/rag/`)

Semantic search for candidates using ChromaDB + HuggingFace embeddings.

**Why semantic search:** JD says "containerization" and candidate says "Docker, Kubernetes" — keyword search fails, semantic search succeeds.

**MMR (Maximal Marginal Relevance):** Returns diverse results, not just the most similar ones.

---

### Part 4: Agents (`src/agents/`)

| Agent | Input | Output | Key Logic |
|-------|-------|--------|-----------|
| `JDParserAgent` | JD text | `ParsedJobDescription` | Required vs preferred, implied qualities |
| `SemanticMatcherAgent` | Candidate + JD | `CandidateScore` | Uses 8B model, considers behavioral signals |
| `RankingAgent` | All scores | `RankingReport` | Uses 70B model, has fallback if LLM fails |
| `WebResearcherAgent` | Job title | Market context | Optional, Tavily-based |
| `ReportGeneratorAgent` | Ranking | Text + CSV | Recruiter-friendly output |

The system prompt is everything. Tweak `MATCHER_PROMPT` in `semantic_matcher.py` to change how candidates are scored.

---

### Part 5: LangGraph (`src/graph/`)

Connects all agents into a controlled pipeline.

```
START → parse_jd → load_candidates → vector_search
                                          │
                              ┌───────────┴───────────┐
                              ▼ (if TAVILY_API_KEY)   ▼ (if not)
                        web_research           score_candidates
                              │
                              ▼
                        score_candidates
                              │
                              ▼
                        rank_candidates
                              │
                              ▼
                        generate_report → END
```

- `src/graph/state.py` — Shared state that flows through the graph
- `src/graph/nodes.py` — Each node is a function processing the state
- `src/graph/workflow.py` — Graph construction + compilation

---

### Part 6: Streaming (`src/streaming/`)

Real-time pipeline progress visualization. Modes:
- `updates` — What each node produced (recommended)
- `values` — Full state after each step
- `events` — Token-by-token LLM streaming
- `rich` — Beautiful terminal UI

---

## The Challenge Dataset Schema

Real candidates have rich nested data:

```
candidate_id              — "CAND_0000001"

profile:
  anonymized_name         — "Ira Vora"
  headline                — "Backend Engineer | SQL, Spark, Cloud"
  summary                 — Long text about themselves
  current_title, current_company, current_industry
  years_of_experience     — 6.9

career_history:           — Array of past jobs with descriptions
education:                — Array with degrees, tiers, grades
skills:                   — Array with proficiency + endorsements
certifications, languages

redrob_signals:           ← UNIQUE TO THIS CHALLENGE
  profile_completeness_score    — 0-100
  open_to_work_flag             — true/false
  recruiter_response_rate       — 0.0-1.0
  github_activity_score         — 0-10
  notice_period_days
  preferred_work_mode
  willing_to_relocate
  expected_salary_range_inr_lpa
  verified_email/phone/linkedin
  skill_assessment_scores
```

Our `data_loader.py` flattens this AND builds a rich `profile_text` field that the LLM uses for evaluation. Behavioral signals are factored into scoring.

---

## Key Configuration (`src/config.py`)

```python
DEFAULT_MODEL = "groq:llama-3.1-8b-instant"      # For scoring (cheap)
HEAVY_MODEL = "groq:llama-3.3-70b-versatile"     # For final ranking
DEFAULT_MAX_TOKENS = 2048                         # Per response
TOP_K_CANDIDATES = 25                             # How many to score
LLM_DELAY_SECONDS = 2                             # Between calls (rate limit)
MAX_RETRIES = 3                                   # On failures
```

Change ONE line to switch models. The rest of the code adapts.

---

## What's DONE (Parts 1-6)

- [x] LLM setup with Groq (8B for scoring, 70B for ranking)
- [x] Pydantic structured output everywhere
- [x] Tool definitions + Tavily web search
- [x] RAG with HuggingFace embeddings + ChromaDB + MMR
- [x] 6 specialized agents
- [x] LangGraph multi-agent orchestration
- [x] 4 streaming modes
- [x] Real Redrob dataset loading (JSONL/JSON + docx)
- [x] Behavioral signals (redrob_signals) integrated into scoring
- [x] Rate limit handling with auto-retry
- [x] Ranking fallback (works even if LLM step fails)
- [x] CSV output generation
- [x] Part-by-part testing
- [x] Successfully ran on real challenge dataset

## What's LEFT

### 🔴 Must-Do for Submission

1. **Match `sample_submission.xlsx` format**  
   Open it, see the expected columns, update `report_generator.py → save_csv()` to match exactly.

2. **Process more candidates (currently 50)**  
   Run with `--full --max 200` (or higher) for larger candidate pools. May need multiple Groq accounts due to daily token limits.

3. **Create the presentation PDF**  
   Required for submission. Should explain:
   - What you built (architecture)
   - Why you built it that way (design decisions)
   - How it works (the agent pipeline)
   - Use the architecture diagram from this README

### 🟡 Nice-to-Have Improvements

- **Hybrid scoring**: Combine vector similarity score + LLM score for more robust ranking
- **Prompt tuning**: Improve `MATCHER_PROMPT` for better accuracy on edge cases
- **Better submission format**: Match exact column names from `sample_submission.xlsx`
- **Caching**: Skip re-scoring if same JD + candidates seen before
- **Batch scoring**: Score multiple candidates in one LLM call to save tokens

### 🟢 Future Roadmap (Parts 7-15)

These are NOT needed for the challenge submission but would make this production-ready:

- **Part 7**: Memory & Persistence (PostgreSQL checkpoints, conversation history)
- **Part 8**: Human-in-the-Loop (recruiter approval workflows)
- **Part 9**: Production features (advanced rate limiting, cost tracking, guardrails)
- **Part 10**: Observability (LangSmith tracing)
- **Part 11**: MCP integrations
- **Parts 12-15**: Full-stack (FastAPI backend, Next.js frontend, deployment)

---

## Common Commands

```bash
# Test a specific part
python scripts/test_parts.py --part 3

# Test everything
python scripts/test_parts.py --part all

# Prepare data
python scripts/prepare_data.py --source "PATH/TO/dataset"

# Prepare with full JSONL (more candidates)
python scripts/prepare_data.py --source "PATH" --full --max 200

# Run pipeline (recommended)
python scripts/run_pipeline.py --jd data/job_descriptions/challenge_jd.txt --stream updates

# Streaming demo
python scripts/run_streaming.py --mode rich
```

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: No module named 'src'` | Wrong directory | `cd talentrank` first |
| `GROQ_API_KEY not found` | Missing/wrong .env | Check `.env` exists in project root |
| `429 Rate limit (per minute)` | Too many requests | Just wait — `invoke_with_retry` handles this |
| `429 Rate limit (per day)` | Hit 100K daily tokens | Wait ~1 hour OR create new Groq account |
| `tool_use_failed` (ranking) | Response too big | Ranking agent has fallback — CSV still generated |
| `ChromaDB error` | Corrupted index | Delete `chroma_db/` folder, re-run |
| Tavily errors | Bad/missing key | Remove `TAVILY_API_KEY` from `.env` — web research auto-skipped |
| `â€"` characters in JD preview | Encoding issue (cosmetic) | Pipeline works fine, only the preview looks weird |
| Slow first run | HuggingFace model download | One-time ~80MB download, then cached |

---

## How to Modify Things

**Change the LLM:**
```python
# src/config.py
DEFAULT_MODEL = "groq:llama-3.1-8b-instant"     # Cheap/fast for scoring
HEAVY_MODEL = "groq:llama-3.3-70b-versatile"    # Quality for ranking
```

**Change scoring logic:**
Edit `MATCHER_PROMPT` in `src/agents/semantic_matcher.py`. This controls how the LLM evaluates each candidate.

**Change number of candidates scored:**
```python
# src/config.py
TOP_K_CANDIDATES = 25   # Lower = faster + cheaper, Higher = more thorough
```

**Add a new agent:**
1. Create `src/agents/your_agent.py`
2. Add a node function in `src/graph/nodes.py`
3. Add the node + edges in `src/graph/workflow.py`

**Change output CSV format:**
Edit `save_csv()` in `src/agents/report_generator.py`.

---

## Important Notes for Teammates

1. **NEVER commit `.env`** — it's in `.gitignore`. Each person needs their own Groq API key.

2. **Generated data is gitignored** — After cloning, run `prepare_data.py` to generate `data/candidates.csv` and `data/job_descriptions/challenge_jd.txt`.

3. **First-time setup downloads ~80MB** — HuggingFace embedding model. One-time only, cached after.

4. **Groq daily limit is 100K tokens** — One full pipeline run = ~30K tokens. So ~3 runs/day per account. Create multiple Groq accounts if you need more.

5. **The ranking step has a fallback** — Even if the LLM ranking call fails (token limits, etc.), the pipeline uses pre-computed scores to generate the CSV. Your output is safe.

6. **CSV is the deliverable** — `data/output/ranked_candidates.csv` is what the challenge wants. Format may need tweaking to match `sample_submission.xlsx`.
```

---

