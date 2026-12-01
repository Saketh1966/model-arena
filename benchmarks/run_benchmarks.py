"""Benchmark for ModelArena multi-model evaluation throughput."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_arena.evaluator import ArenaService, EvalRunRequest


def main() -> None:
    svc = ArenaService()
    t0 = time.perf_counter()
    res = svc.run_evaluation(EvalRunRequest())
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(json.dumps({"total_eval_ms": ms, "models": [{k: m[k] for k in ("model_id", "pass_rate_pct", "avg_score", "avg_latency_ms")} for m in res["models"]]}, indent=2))


if __name__ == "__main__":
    main()
