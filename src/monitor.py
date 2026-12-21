"""Model monitoring: feature drift (mean shift in reference std units),
prediction-rate shift and measured scoring latency."""
from __future__ import annotations
import time
from .data import FEATURES

def monitor(model, reference_stats, rows, reference_fault_rate=0.30) -> dict:
    start = time.perf_counter()
    probs = [model.predict_proba(r["features"]) for r in rows]
    latency_ms = (time.perf_counter() - start) * 1000 / max(len(rows), 1)
    drift = {}
    for name in FEATURES:
        mean = sum(r["features"][name] for r in rows) / len(rows)
        ref = reference_stats[name]
        drift[name] = round(abs(mean - ref["mean"]) / ref["std"], 3)
    max_drift = max(drift.values())
    fault_rate = sum(p >= 0.5 for p in probs) / len(probs)
    status = "ALERT" if max_drift >= 0.7 else "WARN" if max_drift >= 0.3 else "OK"
    return {"status": status, "samples": len(rows),
            "max_feature_drift_std": max_drift,
            "drift_by_feature_std": drift,
            "predicted_fault_rate": round(fault_rate, 4),
            "reference_fault_rate": reference_fault_rate,
            "avg_fault_probability": round(sum(probs) / len(probs), 4),
            "avg_latency_ms_per_row": round(latency_ms, 4),
            "action": {"OK": "none", "WARN": "watch; schedule retrain review",
                       "ALERT": "investigate sensors/data; retrain challenger, gate before promotion"}[status]}
