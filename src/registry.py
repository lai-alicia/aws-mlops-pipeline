"""File-based model registry: versioned artifacts + champion promotion gate.

On AWS this maps to S3 (artifacts) + SageMaker Model Registry / DynamoDB
(metadata); the local layout keeps the same contract for CI and demos.
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MIN_F1 = 0.80          # absolute quality gate
MIN_GAIN = 0.0         # challenger must at least match the champion

def _registry_path(base=None): return (base or MODELS) / "registry.json"

def load_registry(base=None) -> dict:
    p = _registry_path(base)
    return json.loads(p.read_text()) if p.exists() else {"champion": None, "versions": []}

def register(model, metrics, dataset_fingerprint, config, base=None) -> dict:
    base = base or MODELS; base.mkdir(parents=True, exist_ok=True)
    reg = load_registry(base)
    version = f"v{len(reg['versions']) + 1}"
    vdir = base / version; vdir.mkdir(exist_ok=True)
    (vdir / "model.json").write_text(json.dumps(model.to_dict(), indent=2))
    meta = {"version": version, "created_utc": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics, "dataset_fingerprint": dataset_fingerprint,
            "config": config, "artifact": f"models/{version}/model.json", "status": "candidate"}
    (vdir / "metadata.json").write_text(json.dumps(meta, indent=2))
    reg["versions"].append(meta)
    _registry_path(base).write_text(json.dumps(reg, indent=2))
    return meta

def promotion_decision(meta, reg) -> dict:
    champ = next((v for v in reg["versions"] if v["version"] == reg["champion"]), None)
    f1, champ_f1 = meta["metrics"]["f1"], champ["metrics"]["f1"] if champ else None
    if f1 < MIN_F1:
        return {"promote": False, "reason": f"F1 {f1} below gate {MIN_F1}"}
    if champ_f1 is not None and f1 < champ_f1 + MIN_GAIN:
        return {"promote": False, "reason": f"F1 {f1} does not beat champion {champ['version']} F1 {champ_f1}"}
    return {"promote": True, "reason": f"F1 {f1} passes gate" + (f" and beats champion {champ_f1}" if champ else " (first champion)")}

def promote(version, base=None) -> dict:
    base = base or MODELS; reg = load_registry(base)
    meta = next(v for v in reg["versions"] if v["version"] == version)
    decision = promotion_decision(meta, reg)
    if decision["promote"]:
        for v in reg["versions"]:
            v["status"] = "champion" if v["version"] == version else (
                "archived" if v["status"] == "champion" else v["status"])
        reg["champion"] = version
        _registry_path(base).write_text(json.dumps(reg, indent=2))
    return {**decision, "version": version, "champion": reg["champion"]}

def load_champion(base=None):
    from .model import Model
    base = base or MODELS; reg = load_registry(base)
    if not reg["champion"]: raise RuntimeError("no champion model; run train first")
    return reg["champion"], Model.from_dict(
        json.loads((base / reg["champion"] / "model.json").read_text()))
