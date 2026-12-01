<p align="center"><img src="assets/banner.svg" alt="ModelArena Banner" width="100%" /></p>
<h1 align="center">ModelArena</h1>
<p align="center"><strong>Comprehensive LLM Evaluation &amp; Benchmarking Platform: Structured Output, Hallucination Grounding, Retrieval Recall/MRR, Tool-Calling Accuracy, Pairwise Elo Leaderboard, and Regression Testing.</strong></p>

## Preview
<p align="center"><img src="assets/arena_overview.png" alt="ModelArena Leaderboard" width="100%" /></p>

## Features & Verification
- **Multi-Dimensional Scorers**: `jsonschema` validation, context-claim grounding precision, retrieval Recall@K & MRR, and tool-calling name/argument accuracy.
- **Pairwise Human Arena & Elo Rating**: Logistic Elo update ($K=32$) with live leaderboard.
- **Prompt Regression Testing**: Compares candidate vs baseline prompt pass rates.

```bash
pip install -e ".[dev]"
cd frontend && npm install && npm run build && cd ..
uvicorn model_arena.main:app --host 127.0.0.1 --port 8007
pytest -v && python benchmarks/run_benchmarks.py
```

*Note: Built-in `*-sim` models are deterministic local simulators clearly marked `is_simulated: true`.*

## Documentation
- [PRD](docs/PRD.md) · [Architecture](docs/ARCHITECTURE.md) · [Interview Guide](docs/INTERVIEW_GUIDE.md)
