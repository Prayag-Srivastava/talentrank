"""
Main runner script for TalentRank AI.

Usage:
  python scripts/run_pipeline.py --jd "path/to/jd.txt"
  python scripts/run_pipeline.py --jd-text "Senior Python Developer..."
  python scripts/run_pipeline.py --jd-text "..." --stream updates
  python scripts/run_pipeline.py --jd-text "..." --stream rich
"""

import argparse
import sys
sys.path.insert(0, ".")

from rich.console import Console
from rich.panel import Panel
from pathlib import Path

console = Console()


def main():
    parser = argparse.ArgumentParser(description="TalentRank AI Pipeline")
    parser.add_argument("--jd", type=str, help="Path to JD text file")
    parser.add_argument("--jd-text", type=str, help="JD text directly")
    parser.add_argument("--candidates", type=str, help="Path to candidates CSV")
    parser.add_argument("--stream", type=str, choices=["none", "updates", "values", "rich"],
                       default="updates", help="Streaming mode")
    args = parser.parse_args()
    
    # Get JD text
    if args.jd:
        jd_text = Path(args.jd).read_text()
    elif args.jd_text:
        jd_text = args.jd_text
    else:
        # Default sample JD
        jd_text = """
        Senior Backend Engineer - Python
        
        We're looking for an experienced backend engineer to join our 
        infrastructure team. You'll design and build the core services 
        that power our platform.
        
        Requirements:
        - 5+ years Python development
        - Experience with Django or FastAPI
        - PostgreSQL, Redis
        - AWS services (EC2, S3, Lambda, SQS)
        - Docker, CI/CD pipelines
        - Strong system design fundamentals
        
        Nice to have:
        - Kubernetes
        - Message queues (RabbitMQ, Kafka)
        - ML/Data pipeline experience
        - Open source contributions
        
        We're a Series B startup with 50 employees and a team of 12 engineers.
        Remote-first with quarterly offsites.
        """
    
    console.print(Panel(f"JD Preview:\n{jd_text[:200]}...", title="Input", style="blue"))
    
    # Run based on streaming mode
    if args.stream == "none":
        from src.graph.workflow import run_pipeline
        final_state = run_pipeline(jd_text, args.candidates)
        
        console.print(Panel("Results", style="green"))
        for msg in final_state.get("messages", []):
            console.print(f"  {msg}")
        
        if final_state.get("final_report"):
            console.print(f"\n{final_state['final_report']}")
        
        if final_state.get("csv_path"):
            console.print(f"\n📁 CSV saved to: {final_state['csv_path']}")
    
    elif args.stream == "updates":
        from src.streaming.handler import stream_pipeline_updates
        stream_pipeline_updates(jd_text, args.candidates)
    
    elif args.stream == "values":
        from src.streaming.handler import stream_pipeline_values
        stream_pipeline_values(jd_text, args.candidates)
    
    elif args.stream == "rich":
        from src.streaming.handler import stream_with_rich_display
        stream_with_rich_display(jd_text, args.candidates)


if __name__ == "__main__":
    main()