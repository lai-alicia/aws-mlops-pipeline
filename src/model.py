"""Pure-stdlib logistic regression: runs anywhere, no installs, easy CI."""
from __future__ import annotations
import math
from .data import FEATURES, feature_stats

def _sigmoid(z): return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))

class Model:
    def __init__(self, weights=None, bias=0.0, stats=None):
        self.weights = weights or [0.0] * len(FEATURES)
        self.bias = bias
        self.stats = stats or {}

    def _vec(self, features):
        return [(float(features.get(f, self.stats[f]["mean"])) - self.stats[f]["mean"])
                / self.stats[f]["std"] for f in FEATURES]

    def predict_proba(self, features) -> float:
        x = self._vec(features)
        return _sigmoid(sum(w * v for w, v in zip(self.weights, x)) + self.bias)

    def predict(self, features) -> dict:
        p = self.predict_proba(features)
        return {"label": "FAULT_RISK" if p >= 0.5 else "NORMAL",
                "fault_probability": round(p, 4),
                "severity": "HIGH" if p >= 0.8 else "MEDIUM" if p >= 0.5 else "LOW"}

    def to_dict(self):
        return {"features": FEATURES, "weights": self.weights,
                "bias": self.bias, "stats": self.stats}

    @classmethod
    def from_dict(cls, d):
        return cls(d["weights"], d["bias"], d["stats"])

def train(rows, epochs: int = 300, lr: float = 0.15, l2: float = 0.001) -> Model:
    stats = feature_stats(rows)
    m = Model(stats=stats)
    X = [m._vec(r["features"]) for r in rows]; y = [r["label"] for r in rows]
    for _ in range(epochs):
        gw = [0.0] * len(FEATURES); gb = 0.0
        for x, label in zip(X, y):
            err = _sigmoid(sum(w * v for w, v in zip(m.weights, x)) + m.bias) - label
            for i, v in enumerate(x): gw[i] += err * v
            gb += err
        n = len(rows)
        m.weights = [w - lr * (g / n + l2 * w) for w, g in zip(m.weights, gw)]
        m.bias -= lr * gb / n
    return m

def evaluate(model: Model, rows) -> dict:
    tp = fp = tn = fn = 0
    for r in rows:
        pred = int(model.predict_proba(r["features"]) >= 0.5)
        if pred and r["label"]: tp += 1
        elif pred: fp += 1
        elif r["label"]: fn += 1
        else: tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": round((tp + tn) / len(rows), 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4), "samples": len(rows),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}}
