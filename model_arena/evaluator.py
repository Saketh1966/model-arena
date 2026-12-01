"""Core evaluation metrics: JSON schema, hallucination grounding, retrieval Recall/MRR, tool-calling, Elo, and regression."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import jsonschema
import tiktoken
from pydantic import BaseModel, Field

_WORD_RE = re.compile(r"[a-z0-9]+")


class EvalDatasetItem(BaseModel):
    id: str
    category: str  # "structured_json" | "hallucination" | "retrieval" | "tool_calling"
    prompt: str
    context: str = ""
    expected_schema: dict[str, Any] | None = None
    expected_tool: dict[str, Any] | None = None
    relevant_doc_ids: list[str] = Field(default_factory=list)


class EvalRunRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["arena-frontier-sim", "arena-balanced-sim", "arena-fast-sim"])
    prompt_template: str = "Answer accurately and concisely: {prompt}"
    baseline_prompt_template: str | None = None
    judge_rubric: str = "Score factual grounding, schema adherence, and conciseness in [0, 1]."
    dataset_items: list[EvalDatasetItem] | None = None


class PairwiseVoteRequest(BaseModel):
    model_a: str
    model_b: str
    winner: str  # "a" | "b" | "tie"


MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "arena-frontier-sim": {"tier": "frontier", "cost_per_1m": 3.0, "base_ms": 22.0, "quality": 0.96, "is_simulated": True},
    "arena-balanced-sim": {"tier": "balanced", "cost_per_1m": 0.8, "base_ms": 12.0, "quality": 0.87, "is_simulated": True},
    "arena-fast-sim": {"tier": "fast", "cost_per_1m": 0.15, "base_ms": 5.0, "quality": 0.73, "is_simulated": True},
}


def default_eval_dataset() -> list[EvalDatasetItem]:
    return [
        EvalDatasetItem(
            id="json-incident",
            category="structured_json",
            prompt="Extract incident severity and service name as JSON.",
            context="Service checkout-api experienced P1 outage with 503 errors.",
            expected_schema={
                "type": "object",
                "required": ["service", "severity"],
                "properties": {"service": {"type": "string"}, "severity": {"type": "string"}},
            },
        ),
        EvalDatasetItem(
            id="grounding-circuit",
            category="hallucination",
            prompt="Summarize why the gateway opened the circuit breaker.",
            context="The gateway opened the circuit breaker for provider-east after 3 consecutive HTTP 503 timeouts.",
        ),
        EvalDatasetItem(
            id="retrieval-auth",
            category="retrieval",
            prompt="Retrieve auth middleware files.",
            relevant_doc_ids=["auth.py", "tokens.py"],
        ),
        EvalDatasetItem(
            id="tool-runbook",
            category="tool_calling",
            prompt="Look up SLA target for checkout-api.",
            expected_tool={"name": "lookup_sla", "arguments": {"service": "checkout-api"}},
        ),
    ]


def _simulate_model_output(model_id: str, item: EvalDatasetItem, prompt_template: str) -> dict[str, Any]:
    meta = MODEL_CATALOG.get(model_id, MODEL_CATALOG["arena-balanced-sim"])
    time.sleep(meta["base_ms"] / 1000.0)
    is_strict_prompt = "strict" in prompt_template.lower() or "accurately" in prompt_template.lower()

    if item.category == "structured_json":
        if meta["quality"] >= 0.85 or is_strict_prompt:
            text = json.dumps({"service": "checkout-api", "severity": "P1"})
        else:
            text = "Service is checkout-api (invalid unformatted json)"
        return {"text": text}
    if item.category == "hallucination":
        if meta["quality"] >= 0.85:
            return {"text": "The gateway opened the circuit breaker for provider-east after 3 consecutive HTTP 503 timeouts."}
        return {"text": "The gateway opened the circuit breaker because of a global BGP hijack and DNS expiry."}
    if item.category == "retrieval":
        if meta["quality"] >= 0.90:
            return {"retrieved_ids": ["auth.py", "tokens.py", "config.py"], "text": "auth.py, tokens.py"}
        return {"retrieved_ids": ["config.py", "auth.py", "utils.py"], "text": "config.py, auth.py"}
    if item.category == "tool_calling":
        if meta["quality"] >= 0.85:
            return {"tool_call": {"name": "lookup_sla", "arguments": {"service": "checkout-api"}}, "text": "lookup_sla(checkout-api)"}
        return {"tool_call": {"name": "search_docs", "arguments": {"q": "sla"}}, "text": "search_docs(sla)"}
    return {"text": "Simulated answer"}


def score_item(item: EvalDatasetItem, out: dict[str, Any]) -> dict[str, Any]:
    if item.category == "structured_json" and item.expected_schema:
        try:
            parsed = json.loads(out.get("text", ""))
            jsonschema.validate(instance=parsed, schema=item.expected_schema)
            return {"metric": "json_valid", "score": 1.0, "passed": True}
        except Exception as exc:
            return {"metric": "json_valid", "score": 0.0, "passed": False, "detail": str(exc)[:80]}

    if item.category == "hallucination":
        ctx_tokens = set(_WORD_RE.findall(item.context.lower()))
        ans_tokens = _WORD_RE.findall(out.get("text", "").lower())
        if not ans_tokens:
            return {"metric": "grounding_precision", "score": 0.0, "passed": False}
        supported = sum(1 for t in ans_tokens if t in ctx_tokens or len(t) <= 3)
        prec = round(supported / len(ans_tokens), 3)
        return {"metric": "grounding_precision", "score": prec, "passed": prec >= 0.75}

    if item.category == "retrieval":
        rel = set(item.relevant_doc_ids)
        ret = out.get("retrieved_ids", [])
        hits = sum(1 for d in ret if d in rel)
        recall = round(hits / max(1, len(rel)), 3)
        mrr = 0.0
        for rank, doc_id in enumerate(ret, 1):
            if doc_id in rel:
                mrr = round(1.0 / rank, 3)
                break
        return {"metric": "recall_at_k", "score": recall, "mrr": mrr, "passed": recall >= 0.5}

    if item.category == "tool_calling" and item.expected_tool:
        tc = out.get("tool_call") or {}
        name_ok = tc.get("name") == item.expected_tool.get("name")
        args_ok = tc.get("arguments") == item.expected_tool.get("arguments")
        score = 1.0 if (name_ok and args_ok) else (0.5 if name_ok else 0.0)
        return {"metric": "tool_accuracy", "score": score, "passed": score == 1.0}

    return {"metric": "judge", "score": 0.8, "passed": True}


class ArenaService:
    def __init__(self) -> None:
        self.elo_ratings: dict[str, float] = {m: 1200.0 for m in MODEL_CATALOG}
        self.eval_history: list[dict[str, Any]] = []
        try:
            self.enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.enc = None

    def _count_tokens(self, text: str) -> int:
        if self.enc is not None:
            return len(self.enc.encode(text))
        return max(1, len(text) // 4)

    def run_evaluation(self, req: EvalRunRequest) -> dict[str, Any]:
        items = req.dataset_items or default_eval_dataset()
        model_summaries: list[dict[str, Any]] = []

        for model_id in req.models:
            meta = MODEL_CATALOG.get(model_id, MODEL_CATALOG["arena-balanced-sim"])
            latencies: list[float] = []
            scores: list[float] = []
            passes = 0
            total_cost = 0.0
            case_details: list[dict[str, Any]] = []

            for item in items:
                t0 = time.perf_counter()
                out = _simulate_model_output(model_id, item, req.prompt_template)
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                sc = score_item(item, out)
                toks = self._count_tokens(item.prompt + item.context + out.get("text", ""))
                cost = toks * meta["cost_per_1m"] / 1_000_000.0

                latencies.append(lat_ms)
                scores.append(sc["score"])
                if sc["passed"]:
                    passes += 1
                total_cost += cost
                case_details.append({"case_id": item.id, "category": item.category, "latency_ms": lat_ms, **sc})

            avg_score = round(sum(scores) / max(1, len(scores)), 3)
            pass_rate = round(passes / max(1, len(items)) * 100.0, 2)
            avg_lat = round(sum(latencies) / max(1, len(latencies)), 2)
            model_summaries.append(
                {
                    "model_id": model_id,
                    "is_simulated": meta["is_simulated"],
                    "avg_score": avg_score,
                    "pass_rate_pct": pass_rate,
                    "avg_latency_ms": avg_lat,
                    "total_cost_usd": round(total_cost, 6),
                    "elo": round(self.elo_ratings.get(model_id, 1200.0), 1),
                    "cases": case_details,
                }
            )

        regression = None
        if req.baseline_prompt_template:
            # Measure regression between baseline prompt and candidate prompt on first model
            base_req = req.model_copy(update={"prompt_template": req.baseline_prompt_template, "baseline_prompt_template": None, "models": req.models[:1]})
            base_res = self.run_evaluation(base_req)["models"][0]
            cand = model_summaries[0]
            delta = round(cand["pass_rate_pct"] - base_res["pass_rate_pct"], 2)
            regression = {"baseline_pass_rate_pct": base_res["pass_rate_pct"], "candidate_pass_rate_pct": cand["pass_rate_pct"], "delta_pct": delta, "regression_detected": delta < 0.0}

        report = {
            "is_simulated": True,
            "disclaimer": "Built-in arena models are deterministic local simulators; configure external API keys for live model endpoints.",
            "judge_rubric": req.judge_rubric,
            "models": model_summaries,
            "regression": regression,
        }
        self.eval_history.insert(0, report)
        return report

    def record_pairwise_vote(self, vote: PairwiseVoteRequest) -> dict[str, float]:
        ra = self.elo_ratings.get(vote.model_a, 1200.0)
        rb = self.elo_ratings.get(vote.model_b, 1200.0)
        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        eb = 1.0 - ea
        sa = 1.0 if vote.winner == "a" else (0.5 if vote.winner == "tie" else 0.0)
        sb = 1.0 - sa
        k = 32.0
        self.elo_ratings[vote.model_a] = round(ra + k * (sa - ea), 1)
        self.elo_ratings[vote.model_b] = round(rb + k * (sb - eb), 1)
        return dict(sorted(self.elo_ratings.items(), key=lambda x: -x[1]))
