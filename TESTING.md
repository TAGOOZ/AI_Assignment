# Testing Guide

## Prerequisites

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start Local LLM Server**

   **Using Ollama (Recommended)**
   ```bash
   # Install ollama from https://ollama.com
   ollama pull phi3.5:3.8b-mini-instruct-q4_K_M

   # Start with GPU support (Tesla T4)
   OLLAMA_NUM_GPU=1 CUDA_VISIBLE_DEVICES=0 ollama serve
   ```

   The server will run on `http://localhost:11434` by default.

## Testing Steps

### 1. Test Without DSPy Optimization (Baseline)

Run the agent without optimization to establish baseline:

```bash
python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_baseline.jsonl
```

This will use the fallback SQL patterns and should answer all 6 questions correctly.

Expected output format in `outputs_baseline.jsonl`:
```json
{"id":"rag_policy_beverages_return_days","final_answer":14,"sql":"","confidence":0.95,"explanation":"Per product policy, unopened beverages have 14-day return window.","citations":["product_policy::chunk1"]}
{"id":"hybrid_top_category_qty_summer_1997","final_answer":{"category":"Beverages","quantity":...},"sql":"SELECT...","confidence":0.7,"explanation":"...","citations":["Orders","Order Details","Products","Categories","marketing_calendar::chunk0"]}
...
```

### 2. Run DSPy Optimization

Optimize the SQL Generator module:

```bash
python optimize.py
```

This will:
- Load 20 training examples from `training_data.json`
- Evaluate baseline SQL generator (before optimization)
- Run BootstrapFewShot optimizer
- Evaluate optimized SQL generator (after optimization)
- Save optimized module to `compiled_sql_generator.pkl`
- Print before/after metrics

Expected output:
```
============================================================
OPTIMIZATION SUMMARY
============================================================

Optimizer Used: BootstrapFewShot
Model Saved: optimized (BootstrapFewShot)

Metric               Before          After           Delta
------------------------------------------------------------
Average Score        0.86            1.0             +0.14
Success Rate (%)     80.0            100.0           +20.0

============================================================
Optimization complete! Use run_agent_hybrid.py to test.
============================================================
```

### 3. Test With Optimized DSPy Module

Run the agent again with the optimized module:

```bash
python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_optimized.jsonl
```

The agent will automatically load `compiled_sql_generator.pkl` and use the optimized SQL generator.

### 4. Compare Results

```bash
# View baseline results
cat outputs_baseline.jsonl | python -m json.tool

# View optimized results
cat outputs_optimized.jsonl | python -m json.tool

# Compare specific answers
diff <(jq -S . outputs_baseline.jsonl) <(jq -S . outputs_optimized.jsonl)
```

## Expected Results

All 6 test questions should be answered correctly:

1. **rag_policy_beverages_return_days**: `14` (int)
2. **hybrid_top_category_qty_summer_1997**: `{"category": "Beverages", "quantity": ...}` (dict)
3. **hybrid_aov_winter_1997**: `X.XX` (float, rounded to 2 decimals)
4. **sql_top3_products_by_revenue_alltime**: `[{"product": "...", "revenue": X.XX}, ...]` (list of 3 dicts)
5. **hybrid_revenue_beverages_summer_1997**: `X.XX` (float)
6. **hybrid_best_customer_margin_1997**: `{"customer": "...", "margin": X.XX}` (dict)

## Troubleshooting

### LLM Server Not Running
```
Error: Connection refused to localhost:11434
```
**Solution**: Start Ollama server: `ollama serve`

### Module Import Errors
```
ModuleNotFoundError: No module named 'dspy'
```
**Solution**: Install dependencies: `pip install -r requirements.txt`

### Database Not Found
```
Error: no such file: data/northwind.sqlite
```
**Solution**: Download the database:
```bash
mkdir -p data
curl -L -o data/northwind.sqlite \
  https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
```

### Optimization Takes Too Long
With Tesla T4 GPU, optimization takes ~70 seconds. Without GPU, it can take 10-30 minutes. To speed up:
- Use GPU: Set `OLLAMA_NUM_GPU=1 CUDA_VISIBLE_DEVICES=0`
- Reduce `max_bootstrapped_demos` in `optimize.py` (currently 2)

## Verifying Task Requirements

✅ **LangGraph with ≥6 nodes**: 7 nodes (router, retriever, planner, sql_generator, executor, repair, synthesizer)

✅ **Repair loop**: Implemented with max 2 retries on SQL errors

✅ **DSPy optimization**: `optimize.py` uses BootstrapFewShot on SQLGenerator

✅ **Before/After metrics**: Shown in optimize.py output

✅ **Local model**: Uses Phi-3.5-mini-instruct via Ollama or llama.cpp

✅ **RAG over docs/**: TF-IDF retriever over 4 markdown files

✅ **SQL over SQLite**: Northwind database queries

✅ **CLI contract**: Exact flags as specified

✅ **Output contract**: All required fields (id, final_answer, sql, confidence, explanation, citations)

✅ **6 eval questions**: Provided in sample_questions_hybrid_eval.jsonl
