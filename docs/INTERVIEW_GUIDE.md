# Interview Preparation Guide — ModelArena
- **Evaluation Dimensions**: `jsonschema` strict validation (`structured_json`), context token grounding (`hallucination`), `Recall@K` & `MRR` (`retrieval`), exact tool name & argument parity (`tool_calling`), and Elo rating $R'_A = R_A + K(S_A - E_A)$ for pairwise human votes.
- **Truthful Resume Bullets**: Built **ModelArena** (FastAPI, `jsonschema`, `tiktoken`, React, TypeScript) automating structured output, grounding, retrieval MRR, tool-calling, regression checks, and pairwise Elo leaderboards.
