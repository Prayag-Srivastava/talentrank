"""
Dedicated streaming demo script.

Shows all streaming modes in action.

Usage:
  python scripts/run_streaming.py
  python scripts/run_streaming.py --mode events  (async event streaming)
"""

import argparse
import asyncio
import sys
sys.path.insert(0, ".")

from rich.console import Console
from rich.panel import Panel

console = Console()

DEMO_JD = """
Senior Python Developer

We need a senior Python developer to build and maintain our 
core platform services. You'll work on high-throughput APIs,
data pipelines, and cloud infrastructure.

Required:
- 5+ years Python
- FastAPI or Django
- PostgreSQL
- AWS (EC2, S3, Lambda)
- Docker

Preferred:
- Kubernetes
- Redis
- Machine Learning basics
- Mentoring experience

Fast-paced fintech startup, team of 10 engineers. Remote-first.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["updates", "values", "events", "rich", "all"],
                       default="updates")
    args = parser.parse_args()
    
    # Ensure test data exists
    from src.config import CANDIDATES_CSV
    if not CANDIDATES_CSV.exists():
        console.print("[yellow]Creating sample candidate data...[/yellow]")
        # Import and run data creation from test
        import pandas as pd
        sample_data = pd.DataFrame({
            "candidate_id": [f"C{i:03d}" for i in range(1, 11)],
            "name": [
                "Alice Chen", "Bob Kumar", "Carol Smith", "David Lee", "Eve Johnson",
                "Frank Wilson", "Grace Park", "Henry Brown", "Iris Davis", "Jack Taylor"
            ],
            "title": [
                "Senior Python Dev", "ML Engineer", "Full Stack Dev", "Data Scientist",
                "Backend Engineer", "DevOps Engineer", "Tech Lead", "Data Engineer",
                "Cloud Architect", "SRE"
            ],
            "skills": [
                "Python, Django, PostgreSQL, AWS, Docker, Redis",
                "Python, TensorFlow, PyTorch, ML, Statistics",
                "JavaScript, React, Node.js, Python, MongoDB",
                "Python, R, SQL, Tableau, Machine Learning",
                "Python, FastAPI, Kubernetes, Redis, Go",
                "Docker, Kubernetes, Terraform, AWS, CI/CD",
                "Python, System Design, AWS, Mentoring",
                "Python, Spark, Airflow, SQL, Snowflake",
                "AWS, GCP, Terraform, Kubernetes, Networking",
                "Prometheus, Grafana, Linux, Python, SRE"
            ],
            "experience_years": [7, 5, 4, 6, 8, 6, 9, 5, 10, 5],
            "education": ["MS CS", "PhD ML", "BS CS", "MS Stats", "MS CS",
                         "BS CS", "MS CS", "MS DE", "MS CS", "BS CS"],
            "location": ["SF", "NYC", "Remote", "Seattle", "Austin",
                        "Chicago", "NYC", "Denver", "Remote", "Seattle"],
            "summary": [
                "Built scalable payment systems at fintech company",
                "ML research engineer specializing in NLP",
                "Full stack developer with clean UI focus",
                "Data scientist turning data into business insights",
                "Backend engineer building high-throughput systems",
                "DevOps engineer automating everything",
                "Tech lead mentoring teams of 8+ engineers",
                "Data engineer building reliable pipelines",
                "Cloud architect designing multi-region systems",
                "SRE maintaining 99.99% uptime"
            ]
        })
        sample_data.to_csv(CANDIDATES_CSV, index=False)
        console.print(f"  ✅ Created {len(sample_data)} sample candidates")
    
    if args.mode in ("updates", "all"):
        console.print(Panel("Mode: Updates", style="bold cyan"))
        from src.streaming.handler import stream_pipeline_updates
        stream_pipeline_updates(DEMO_JD)
    
    if args.mode in ("values", "all"):
        console.print(Panel("Mode: Values", style="bold cyan"))
        from src.streaming.handler import stream_pipeline_values
        stream_pipeline_values(DEMO_JD)
    
    if args.mode in ("events", "all"):
        console.print(Panel("Mode: Async Events", style="bold cyan"))
        from src.streaming.handler import astream_pipeline_events
        asyncio.run(astream_pipeline_events(DEMO_JD))
    
    if args.mode in ("rich", "all"):
        console.print(Panel("Mode: Rich Display", style="bold cyan"))
        from src.streaming.handler import stream_with_rich_display
        stream_with_rich_display(DEMO_JD)


if __name__ == "__main__":
    main()