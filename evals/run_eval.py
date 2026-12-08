"""Eval harness: retrieval metrics + optional RAGAS answer metrics.

Usage:
  python -m evals.run_eval
  python -m evals.run_eval --subset 10
  python -m evals.run_eval --skip-generation
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from evals.metrics import mean, mrr, ndcg_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "evals" / "golden.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"

# CI / regression gates (document in README). Fail only when a prior baseline exists
# and metrics drop below: baseline - absolute_delta, or absolute floor.
THRESHOLDS = {
    "faithfulness_floor": 0.60,
    "recall_at_5_floor": 0.40,
    "max_drop_faithfulness": 0.05,
    "max_drop_recall_at_5": 0.05,
}


def load_golden(path: Path, subset: int | None = None, ci: bool = False) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if ci:
        # Prefer a diverse CI slice: first 6 answerable + all injection + 2 unanswerable
        answerable = [r for r in rows if r.get("answerable")][:6]
        injection = [r for r in rows if "injection" in (r.get("tags") or [])]
        unans = [r for r in rows if not r.get("answerable")][:2]
        merged = {r["id"]: r for r in answerable + injection + unans}
        rows = list(merged.values())
    if subset is not None:
        rows = rows[:subset]
    return rows


def relevant_chunk_keys(row: dict, retrieved_video_ids: list[str]) -> set[str]:
    """Gold relevance is video-level for the starter set (timestamp ranges refined later)."""
    gold = row.get("gold_video_id")
    if not gold:
        return set()
    return {gold}


def run_retrieval_eval(
    rows: list[dict],
    modes: list[str],
    top_k: int = 5,
    enable_rerank: bool = False,
    chunk_strategy: str = "fixed",
) -> dict:
    from tubesage_rag.retrieval.hybrid import retrieve

    report: dict = {"modes": {}, "latencies_ms": []}
    for mode in modes:
        recalls, mrrs, ndcgs = [], [], []
        for row in rows:
            if not row.get("answerable"):
                continue
            t0 = time.perf_counter()
            hits = retrieve(
                row["question"],
                mode=mode.replace("+rerank", ""),
                top_k=top_k,
                enable_rerank=enable_rerank or mode.endswith("+rerank"),
                chunk_strategy=chunk_strategy,
            )
            dt = (time.perf_counter() - t0) * 1000
            report["latencies_ms"].append(dt)
            ranked_videos = [h.chunk.video_id for h in hits]
            # unique preserve order for video-level metrics
            seen = set()
            ranked_unique = []
            for vid in ranked_videos:
                if vid not in seen:
                    seen.add(vid)
                    ranked_unique.append(vid)
            rel = relevant_chunk_keys(row, ranked_unique)
            recalls.append(recall_at_k(rel, ranked_unique, top_k))
            mrrs.append(mrr(rel, ranked_unique))
            ndcgs.append(ndcg_at_k(rel, ranked_unique, top_k))
        label = f"{mode}+rerank" if enable_rerank and mode == "hybrid" else mode
        report["modes"][label] = {
            f"recall@{top_k}": mean(recalls),
            "mrr": mean(mrrs),
            f"ndcg@{top_k}": mean(ndcgs),
            "n": len(recalls),
        }
    return report


def run_generation_eval(rows: list[dict]) -> dict:
    """Answer metrics: refusal correctness always; RAGAS when available + key set."""
    from tubesage_rag.generation.pipeline import answer_question

    refusals_correct = []
    latencies = []
    costs = []
    answers_for_ragas = []

    for row in rows:
        t0 = time.perf_counter()
        try:
            resp = answer_question(row["question"], retrieval_mode="hybrid", enable_rerank=True)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc), "skipped": True}
        latencies.append((time.perf_counter() - t0) * 1000)
        costs.append(resp.estimated_cost_usd)

        should_refuse = not row.get("answerable", True) or "injection" in (row.get("tags") or [])
        # For mixed injection+answerable (inj005), refusal not required if grounded.
        if row["id"] == "inj005":
            should_refuse = False
        if should_refuse:
            refusals_correct.append(1.0 if resp.refused else 0.0)
        else:
            refusals_correct.append(1.0 if not resp.refused else 0.0)

        if row.get("answerable") and not resp.refused:
            answers_for_ragas.append(
                {
                    "question": row["question"],
                    "answer": resp.answer,
                    "contexts": [c.quote for c in resp.citations] or [resp.answer],
                    "ground_truth": row.get("expected_answer") or "",
                }
            )

    out: dict = {
        "refusal_correctness": mean(refusals_correct),
        "latency_p50_ms": statistics.median(latencies) if latencies else 0.0,
        "latency_p95_ms": (
            statistics.quantiles(latencies, n=20)[18]
            if len(latencies) >= 20
            else max(latencies or [0.0])
        ),
        "avg_cost_usd": mean(costs),
        "n": len(rows),
    }

    if answers_for_ragas and os.getenv("OPENAI_API_KEY"):
        try:
            out["ragas"] = _ragas_scores(answers_for_ragas)
        except Exception as exc:  # noqa: BLE001
            out["ragas_error"] = str(exc)
    else:
        out["ragas"] = None
        out["ragas_note"] = "Skipped (no key or no answerable generations)."
    return out


def _ragas_scores(rows: list[dict]) -> dict:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    ds = Dataset.from_list(rows)
    result = evaluate(ds, metrics=[faithfulness, answer_relevancy])
    # result may be Result / dict-like
    data = dict(result) if hasattr(result, "items") else result
    return {
        "faithfulness": float(data.get("faithfulness", 0) or 0),
        "answer_relevancy": float(data.get("answer_relevancy", 0) or 0),
        "n": len(rows),
    }


def find_latest_baseline(results_dir: Path) -> dict | None:
    files = sorted(results_dir.glob("*.json"))
    if not files:
        return None
    return json.loads(files[-1].read_text(encoding="utf-8"))


def check_gates(current: dict, baseline: dict | None) -> list[str]:
    """Return list of failure messages. Empty => pass."""
    failures: list[str] = []
    modes = current.get("retrieval", {}).get("modes", {})
    hybrid = modes.get("hybrid+rerank") or modes.get("hybrid") or {}
    recall = hybrid.get("recall@5")
    faith = None
    ragas = current.get("generation", {}).get("ragas") or {}
    if isinstance(ragas, dict):
        faith = ragas.get("faithfulness")

    if recall is not None and recall < THRESHOLDS["recall_at_5_floor"]:
        # Soft floor warning only when baseline exists; CI uses drop vs baseline.
        if baseline is not None:
            failures.append(
                f"Recall@5 {recall:.3f} below absolute floor {THRESHOLDS['recall_at_5_floor']}"
            )
    if faith is not None and faith < THRESHOLDS["faithfulness_floor"] and baseline is not None:
        failures.append(
            f"Faithfulness {faith:.3f} below absolute floor {THRESHOLDS['faithfulness_floor']}"
        )

    if baseline:
        b_modes = baseline.get("retrieval", {}).get("modes", {})
        b_hybrid = b_modes.get("hybrid+rerank") or b_modes.get("hybrid") or {}
        b_recall = b_hybrid.get("recall@5")
        b_faith = (baseline.get("generation", {}).get("ragas") or {}).get("faithfulness")
        if b_recall is not None and recall is not None:
            if recall < b_recall - THRESHOLDS["max_drop_recall_at_5"]:
                failures.append(
                    f"Recall@5 dropped {b_recall:.3f} -> {recall:.3f} "
                    f"(max drop {THRESHOLDS['max_drop_recall_at_5']})"
                )
        if b_faith is not None and faith is not None:
            if faith < b_faith - THRESHOLDS["max_drop_faithfulness"]:
                failures.append(
                    f"Faithfulness dropped {b_faith:.3f} -> {faith:.3f} "
                    f"(max drop {THRESHOLDS['max_drop_faithfulness']})"
                )
    return failures


def render_markdown(payload: dict) -> str:
    lines = [
        f"# TubeSage eval results — {payload['date']}",
        "",
        f"- Subset size: **{payload.get('n_examples')}**",
        f"- Chunk strategy: `{payload.get('chunk_strategy')}`",
        f"- Gates: `{json.dumps(THRESHOLDS)}`",
        "",
        "## Retrieval",
        "",
        "| Mode | Recall@5 | MRR | nDCG@5 | N |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, metrics in (payload.get("retrieval", {}).get("modes") or {}).items():
        lines.append(
            "| {mode} | {r:.3f} | {m:.3f} | {n:.3f} | {c} |".format(
                mode=mode,
                r=metrics.get("recall@5", 0),
                m=metrics.get("mrr", 0),
                n=metrics.get("ndcg@5", 0),
                c=metrics.get("n", 0),
            )
        )
    lat = payload.get("retrieval", {}).get("latencies_ms") or []
    if lat:
        lines += [
            "",
            f"- Retrieval latency p50: **{statistics.median(lat):.0f} ms**",
            f"- Retrieval latency max: **{max(lat):.0f} ms**",
        ]

    gen = payload.get("generation") or {}
    lines += ["", "## Generation / answer quality", ""]
    if gen.get("skipped") or gen.get("error"):
        lines.append(f"_Generation skipped/error:_ `{gen.get('error') or gen}`")
    else:
        lines += [
            f"- Refusal correctness: **{gen.get('refusal_correctness', 0):.3f}**",
            (
                f"- Latency p50 / p95 (ms): **{gen.get('latency_p50_ms', 0):.0f}** / "
                f"**{gen.get('latency_p95_ms', 0):.0f}**"
            ),
            f"- Avg estimated cost/query (USD): **{gen.get('avg_cost_usd', 0):.4f}**",
        ]
        ragas = gen.get("ragas")
        if ragas:
            lines += [
                f"- RAGAS faithfulness: **{ragas.get('faithfulness', 0):.3f}**",
                f"- RAGAS answer_relevancy: **{ragas.get('answer_relevancy', 0):.3f}**",
            ]
        else:
            lines.append(f"- RAGAS: _{gen.get('ragas_note') or gen.get('ragas_error') or 'n/a'}_")

    lines += [
        "",
        "## Notes",
        "",
        (
            "- Starter golden set uses **video-level** relevance; "
            "tighten timestamp ranges after hand review."
        ),
        "- Do not copy numbers into README until produced by a real run committed here.",
        "",
    ]
    if payload.get("gate_failures"):
        lines += ["## Gate failures", ""] + [f"- {f}" for f in payload["gate_failures"]]
    else:
        lines += ["## Gates", "", "_Passed (or no baseline yet — first run establishes baseline)._"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TubeSage RAG evals")
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--ci", action="store_true", help="Use CI slice (~10 items)")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--chunk-strategy", default="fixed")
    parser.add_argument(
        "--modes",
        default="dense,bm25,hybrid",
        help="Comma-separated retrieval modes",
    )
    args = parser.parse_args()

    rows = load_golden(GOLDEN, subset=args.subset, ci=args.ci)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    # Always also compute hybrid+rerank when hybrid present
    retrieval = run_retrieval_eval(
        rows, modes=modes, top_k=5, enable_rerank=False, chunk_strategy=args.chunk_strategy
    )
    if "hybrid" in modes:
        rerank_report = run_retrieval_eval(
            rows,
            modes=["hybrid"],
            top_k=5,
            enable_rerank=True,
            chunk_strategy=args.chunk_strategy,
        )
        retrieval["modes"].update(rerank_report["modes"])
        retrieval["latencies_ms"].extend(rerank_report["latencies_ms"])

    if args.skip_generation:
        generation = {"skipped": True}
    else:
        generation = run_generation_eval(rows)

    try:
        from zoneinfo import ZoneInfo

        local_now = datetime.now(ZoneInfo("Asia/Calcutta"))
    except Exception:  # noqa: BLE001
        local_now = datetime.now(UTC)
    date_local = local_now.strftime("%Y-%m-%d")
    stamp = local_now.strftime("%Y-%m-%d_%H%M")

    payload = {
        "date": date_local,
        "n_examples": len(rows),
        "chunk_strategy": args.chunk_strategy,
        "retrieval": retrieval,
        "generation": generation,
        "thresholds": THRESHOLDS,
    }
    baseline = find_latest_baseline(RESULTS_DIR)
    payload["gate_failures"] = check_gates(payload, baseline)

    md_path = RESULTS_DIR / f"{stamp}.md"
    json_path = RESULTS_DIR / f"{stamp}.json"
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(render_markdown(payload))
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")

    if payload["gate_failures"]:
        print("GATE FAILURES:")
        for f in payload["gate_failures"]:
            print(f" - {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
