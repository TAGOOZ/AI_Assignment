#!/usr/bin/env python3
import json
import click
import dspy
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))

from agent.graph_hybrid import run_agent, load_optimized_modules


def setup_dspy():
    import os
    # Set environment variables for GPU usage
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['OLLAMA_NUM_GPU'] = '1'

    lm = dspy.LM("ollama/phi3.5:3.8b-mini-instruct-q4_K_M")
    dspy.configure(lm=lm)

    # Load optimized DSPy modules if available
    load_optimized_modules()


@click.command()
@click.option("--batch", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path())
def main(batch: str, out: str):
    setup_dspy()
    
    with open(batch, "r") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    
    results = []
    for q in questions:
        print(f"\nProcessing: {q['id']}")
        try:
            result = run_agent(q["question"], q["format_hint"])
            output = {
                "id": q["id"],
                "final_answer": result["final_answer"],
                "sql": result["sql"],
                "confidence": result["confidence"],
                "explanation": result["explanation"][:200] if result["explanation"] else "",
                "citations": result["citations"]
            }
        except Exception as e:
            print(f"Error: {e}")
            output = {
                "id": q["id"],
                "final_answer": None,
                "sql": "",
                "confidence": 0.0,
                "explanation": f"Error: {str(e)[:100]}",
                "citations": []
            }
        results.append(output)
        print(f"  Answer: {output['final_answer']}")
    
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    
    print(f"\nWrote {len(results)} results to {out}")


if __name__ == "__main__":
    main()
