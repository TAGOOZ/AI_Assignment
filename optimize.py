#!/usr/bin/env python3
"""
DSPy optimization script for SQL Generator module.
Uses BootstrapFewShot optimizer for few-shot example optimization.

Note: MIPROv2 was considered but requires larger LLMs (7B+) to generate
structured instruction proposals. Phi-3.5 (3.8B) fails to produce valid JSON
for MIPROv2's instruction generation step.
"""
import json
import dspy
from pathlib import Path
from tools.sqlite_tool import get_schema, execute_query
from agent.dspy_signatures import SQLGenerator

# Configure DSPy with local LLM
def setup_dspy():
    import os
    # Set environment variables for GPU usage
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['OLLAMA_NUM_GPU'] = '1'

    lm = dspy.LM("ollama/phi3.5:3.8b-mini-instruct-q4_K_M")
    dspy.configure(lm=lm)


def load_training_data(filepath: str = "training_data.json") -> list:
    """Load training examples from JSON file."""
    with open(filepath, "r") as f:
        data = json.load(f)

    # Use a compact schema to avoid context length issues with small LLMs
    schema = get_schema()
    # Truncate schema to essential parts (first 1500 chars)
    if len(schema) > 1500:
        schema = schema[:1500] + "\n... (truncated)"
    
    examples = []
    for item in data:
        example = dspy.Example(
            question=item["question"],
            db_schema=schema,
            constraints=item["constraints"],
            sql=item["sql"]
        ).with_inputs("question", "db_schema", "constraints")
        examples.append(example)

    return examples


def validate_sql(sql: str) -> bool:
    """Check if SQL is syntactically valid by executing it."""
    try:
        result = execute_query(sql)
        return result["success"]
    except:
        return False


def fix_table_names(sql: str) -> str:
    """Robust fixing of Order Details table name variations."""
    import re
    if not sql:
        return sql
    
    # Pattern 1: OrderDetails (no space) -> "Order Details"
    sql = re.sub(r'\bOrderDetails\b', '"Order Details"', sql, flags=re.IGNORECASE)
    
    # Pattern 2: Order_Details (underscore) -> "Order Details"
    sql = re.sub(r'\bOrder_Details\b', '"Order Details"', sql, flags=re.IGNORECASE)
    
    # Pattern 3: [Order Details] (SQL Server style) -> "Order Details"
    sql = sql.replace('[Order Details]', '"Order Details"')
    
    # Pattern 4: `Order Details` (MySQL style) -> "Order Details"
    sql = sql.replace('`Order Details`', '"Order Details"')
    
    # Pattern 5: 'Order Details' (single quotes) -> "Order Details"
    sql = sql.replace("'Order Details'", '"Order Details"')
    
    # Pattern 6: Unquoted "Order Details" after JOIN/FROM keywords
    sql = re.sub(r'\bJOIN\s+Order\s+Details\b(?!")', 'JOIN "Order Details"', sql, flags=re.IGNORECASE)
    sql = re.sub(r'\bFROM\s+Order\s+Details\b(?!")', 'FROM "Order Details"', sql, flags=re.IGNORECASE)
    
    # Pattern 7: Fix double-quoted that got double-processed
    sql = sql.replace('""Order Details""', '"Order Details"')
    
    return sql


def sql_metric(example, pred, trace=None) -> float:
    """
    Metric for SQL generation quality:
    - 1.0 if SQL executes successfully with results
    - 0.7 if SQL executes but no results
    - 0.3 if SQL has structure but fails
    - 0.0 if completely invalid
    """
    try:
        # Extract SQL from prediction
        if hasattr(pred, 'sql'):
            predicted_sql = pred.sql
        elif hasattr(pred, 'answer'):
            predicted_sql = pred.answer
        elif isinstance(pred, str):
            predicted_sql = pred
        else:
            predicted_sql = str(pred)

        # Clean up SQL
        predicted_sql = predicted_sql.strip().strip("`").replace("```sql", "").replace("```", "").strip()
        
        # Apply robust table name fixing
        predicted_sql = fix_table_names(predicted_sql)

        # Basic validation - must have SELECT and FROM
        if not ("SELECT" in predicted_sql.upper() and "FROM" in predicted_sql.upper()):
            return 0.2

        # Check if SQL executes
        result = execute_query(predicted_sql)
        if result["success"] and len(result.get("rows", [])) > 0:
            return 1.0
        elif result["success"]:
            # Executes but no results (might be OK for some queries)
            return 0.7
        else:
            # Has correct structure but fails
            return 0.3
    except Exception as e:
        # Check for basic structure even if execution fails
        try:
            if "SELECT" in str(pred).upper() and "FROM" in str(pred).upper():
                return 0.2
        except:
            pass
        return 0.0

def evaluate_module(module, examples, name="Module") -> dict:
    """Evaluate a DSPy module on examples."""
    total = 0
    success = 0
    scores = []

    schema = get_schema()
    # Truncate schema to avoid context overflow
    if len(schema) > 1500:
        schema = schema[:1500] + "\n... (truncated)"

    for ex in examples:
        try:
            # Generate SQL - handle both old and new return types
            result = module(
                question=ex.question,
                db_schema=schema,
                constraints=ex.constraints
            )
            
            # Handle both Prediction object and string return
            if hasattr(result, 'sql'):
                pred_sql = result.sql
            else:
                pred_sql = str(result)
            
            # Apply robust table name fixing
            pred_sql = fix_table_names(pred_sql)

            # Create prediction object for metric
            class Pred:
                def __init__(self, sql):
                    self.sql = sql

            score = sql_metric(ex, Pred(pred_sql))
            scores.append(score)
            if score >= 0.9:
                success += 1
            total += 1
        except Exception as e:
            scores.append(0.0)
            total += 1

    avg_score = sum(scores) / len(scores) if scores else 0.0
    success_rate = (success / total * 100) if total > 0 else 0.0

    return {
        "name": name,
        "avg_score": round(avg_score, 3),
        "success_rate": round(success_rate, 1),
        "total": total,
        "success": success
    }


def main():
    print("=" * 60)
    print("DSPy SQL Generator Optimization (BootstrapFewShot)")
    print("=" * 60)

    # Setup
    setup_dspy()

    # Load training data
    print("\n[1/5] Loading training data...")
    examples = load_training_data()
    print(f"Loaded {len(examples)} training examples")

    # Split into train/test (80/20)
    n = len(examples)
    train_set = examples[:int(n * 0.8)]   # 80% for training
    test_set = examples[int(n * 0.8):]    # 20% for testing
    print(f"Train: {len(train_set)}, Test: {len(test_set)}")

    # Baseline evaluation
    print("\n[2/5] Evaluating baseline (unoptimized) module...")
    baseline_module = SQLGenerator()
    baseline_metrics = evaluate_module(baseline_module, test_set, "Baseline")

    print(f"\nBaseline Results:")
    print(f"  Average Score: {baseline_metrics['avg_score']}")
    print(f"  Success Rate: {baseline_metrics['success_rate']}% ({baseline_metrics['success']}/{baseline_metrics['total']})")

    # Optimize with BootstrapFewShot
    print("\n[3/5] Running BootstrapFewShot optimizer...")
    print("(Bootstraps few-shot examples from successful traces)")
    print("(This works well with small local LLMs like Phi-3.5)")

    optimized_module = None
    optimizer_used = None

    try:
        from dspy.teleprompt import BootstrapFewShot
        
        optimizer = BootstrapFewShot(
            metric=sql_metric,
            max_bootstrapped_demos=2,  # Keep demos small for context limits
            max_labeled_demos=2,
            max_rounds=1,
            max_errors=10
        )
        
        optimized_module = optimizer.compile(
            SQLGenerator(),
            trainset=train_set
        )
        optimizer_used = "BootstrapFewShot"
        print("  BootstrapFewShot complete!")
        
    except Exception as e:
        print(f"  BootstrapFewShot failed: {e}")
        print("  Trying LabeledFewShot as fallback...")
        
        try:
            from dspy.teleprompt import LabeledFewShot
            
            labeled_optimizer = LabeledFewShot(k=2)
            optimized_module = labeled_optimizer.compile(
                SQLGenerator(),
                trainset=train_set[:10]
            )
            optimizer_used = "LabeledFewShot"
            print("  LabeledFewShot complete!")
            
        except Exception as e2:
            print(f"  All optimizers failed: {e2}")
            import traceback
            traceback.print_exc()
            optimized_module = baseline_module
            optimizer_used = "None (using baseline)"

    # Evaluate optimized module
    print(f"\n[4/5] Evaluating optimized module ({optimizer_used})...")
    optimized_metrics = evaluate_module(optimized_module, test_set, "Optimized")

    print(f"\nOptimized Results:")
    print(f"  Optimizer: {optimizer_used}")
    print(f"  Average Score: {optimized_metrics['avg_score']}")
    print(f"  Success Rate: {optimized_metrics['success_rate']}% ({optimized_metrics['success']}/{optimized_metrics['total']})")

    # Only save if optimized is better than baseline
    print("\n[5/5] Saving best module...")
    
    # Determine which module to save
    if optimized_metrics['avg_score'] >= baseline_metrics['avg_score']:
        module_to_save = optimized_module
        saved_type = f"optimized ({optimizer_used})"
        print(f"  Optimized module is better or equal - saving {optimizer_used} version")
    else:
        module_to_save = baseline_module
        saved_type = "baseline"
        print("  WARNING: Optimized module is worse - saving baseline instead")
        print("  (This ensures we don't regress performance)")
    
    try:
        import pickle
        with open("compiled_sql_generator.pkl", "wb") as f:
            pickle.dump(module_to_save, f)
        print(f"Saved to: compiled_sql_generator.pkl ({saved_type})")
    except Exception as e:
        print(f"Could not save module: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("OPTIMIZATION SUMMARY")
    print("=" * 60)
    print(f"\nOptimizer Used: {optimizer_used}")
    print(f"Model Saved: {saved_type}")
    print(f"\n{'Metric':<20} {'Before':<15} {'After':<15} {'Delta':<10}")
    print("-" * 60)

    avg_delta = optimized_metrics['avg_score'] - baseline_metrics['avg_score']
    success_delta = optimized_metrics['success_rate'] - baseline_metrics['success_rate']

    print(f"{'Average Score':<20} {baseline_metrics['avg_score']:<15} {optimized_metrics['avg_score']:<15} {'+' if avg_delta >= 0 else ''}{round(avg_delta, 3):<10}")
    print(f"{'Success Rate (%)':<20} {baseline_metrics['success_rate']:<15} {optimized_metrics['success_rate']:<15} {'+' if success_delta >= 0 else ''}{round(success_delta, 1):<10}")

    print("\n" + "=" * 60)
    print("Optimization complete! Use run_agent_hybrid.py to test.")
    print("=" * 60)


if __name__ == "__main__":
    main()
