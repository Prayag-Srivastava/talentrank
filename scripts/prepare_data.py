"""
One-time setup: prepares the real dataset.

Run this ONCE before using the pipeline with real data.

Usage:
    python scripts/prepare_data.py --source "C:/Users/sriva/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge"
    
    # For more candidates (uses the big JSONL file):
    python scripts/prepare_data.py --source "..." --full --max 1000
"""

import argparse
import sys
sys.path.insert(0, ".")

from src.data_loader import prepare_dataset, extract_jd_from_dataset
from src.config import CANDIDATES_CSV, JD_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, 
                       help="Path to dataset folder containing candidates.jsonl, job_description.docx, etc.")
    parser.add_argument("--full", action="store_true",
                       help="Use full candidates.jsonl instead of sample (slow + lots of API calls)")
    parser.add_argument("--max", type=int, default=100,
                       help="Max candidates to process (default: 100 for safety)")
    args = parser.parse_args()
    
    print("="*60)
    print("PREPARING DATASET")
    print("="*60)
    
    # Step 1: Convert candidates
    print("\n[1/2] Converting candidates...")
    df = prepare_dataset(
        source_dir=args.source,
        output_csv=str(CANDIDATES_CSV),
        max_candidates=args.max,
        use_sample=not args.full,
    )
    print(f"\nFirst 3 candidates preview:")
    print(df.head(3).to_string())
    
    # Step 2: Extract JD
    print("\n[2/2] Extracting job description...")
    jd_path = JD_DIR / "challenge_jd.txt"
    jd_text = extract_jd_from_dataset(args.source, str(jd_path))
    print(f"\nJD preview:\n{jd_text[:500]}...")
    
    print("\n" + "="*60)
    print("✅ DATASET READY")
    print("="*60)
    print(f"\nCandidates CSV: {CANDIDATES_CSV}")
    print(f"Job Description: {jd_path}")
    print(f"\nNext step:")
    print(f"  python scripts/run_pipeline.py --jd {jd_path} --stream updates")


if __name__ == "__main__":
    main()