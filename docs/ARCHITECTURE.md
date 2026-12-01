# System Architecture — ModelArena
```text
Custom Datasets + Prompt Variants + Model Configs (OfflineSim / OpenAI-Compatible)
        │
        ▼
Evaluation Engine (evaluator.py)
  ├── Structured Output Validator (jsonschema)
  ├── Hallucination & Grounding Scorer (context-claim alignment)
  ├── Retrieval Evaluator (Recall@K, MRR)
  ├── Tool-Calling Accuracy Checker
  └── Configurable Rubric / LLM-as-Judge
        │
        ├──► Pairwise Elo Leaderboard & Human Voting (arena.py)
        ├──► Regression Diff Gate (v1 vs v2 pass-rate delta)
        └──► Exportable Markdown/JSON Benchmark Reports
```
