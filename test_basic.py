#!/usr/bin/env python3
"""
Basic test without LLM - tests the agent logic with fallback patterns.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Patch DSPy to avoid needing LLM
import dspy

class MockLM:
    def __call__(self, *args, **kwargs):
        return {"sql": "SELECT 1"}

# Configure mock
dspy.configure(lm=MockLM())

from agent.graph_hybrid import run_agent

def test_question(q_id, question, format_hint):
    print(f"\n{'='*60}")
    print(f"Testing: {q_id}")
    print(f"Question: {question}")
    print(f"{'='*60}")

    try:
        result = run_agent(question, format_hint)
        print(f"\nResult:")
        print(f"  Answer: {result['final_answer']}")
        print(f"  SQL: {result['sql'][:100]}...")
        print(f"  Confidence: {result['confidence']}")
        print(f"  Citations: {result['citations']}")
        return result
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    # Load test questions
    with open("sample_questions_hybrid_eval.jsonl") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    results = []
    for q in questions[:2]:  # Test first 2 questions
        result = test_question(q["id"], q["question"], q["format_hint"])
        if result:
            results.append({
                "id": q["id"],
                "final_answer": result["final_answer"],
                "sql": result["sql"],
                "confidence": result["confidence"],
                "explanation": result["explanation"],
                "citations": result["citations"]
            })

    print(f"\n\n{'='*60}")
    print(f"SUMMARY: {len(results)}/{len(questions[:2])} tests passed")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
