"""CLI: train / predict / monitor / status / demo (full lifecycle)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from .data import generate, split, fingerprint, feature_stats
from .model import train as train_model, evaluate
from .registry import register, promote, load_registry, load_champion
from .monitor import monitor

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

def train_and_register(n=2400, seed=42, epochs=300) -> dict:
    config = {"n": n, "seed": seed, "epochs": epochs, "model": "logistic_regression_l2"}
    rows = generate(n=n, seed=seed)
    train_rows, test_rows = split(rows)
    model = train_model(train_rows, epochs=epochs)
    metrics = evaluate(model, test_rows)
    meta = register(model, metrics, fingerprint(rows, config), config)
    decision = promote(meta["version"])
    return {"version": meta["version"], "metrics": metrics,
            "dataset_fingerprint": meta["dataset_fingerprint"], "promotion": decision}

def demo() -> dict:
    REPORTS.mkdir(exist_ok=True)
    # Start clean so the demo is reproducible.
    import shutil
    if (ROOT / "models").exists(): shutil.rmtree(ROOT / "models")
    v1 = train_and_register(n=1600, seed=42, epochs=250)
    v2 = train_and_register(n=3200, seed=7, epochs=350)   # challenger: more data
    version, model = load_champion()
    normal = generate(n=500, seed=99)
    drifted = generate(n=500, seed=99, drift=1.0)
    ref_stats = model.stats
    mon_ok = monitor(model, ref_stats, normal)
    mon_drift = monitor(model, ref_stats, drifted)
    examples = {
        "normal_sensor": model.predict(normal[0]["features"]),
        "faulty_sensor": model.predict({"temperature_c": 84, "vibration_mm_s": 7.2,
            "pressure_kpa": 620, "rpm": 1350, "motor_current_a": 30,
            "humidity_pct": 56, "acoustic_db": 86, "oil_particles_ppm": 390}),
    }
    result = {"project": "aws-mlops-pipeline", "champion": version,
              "training_runs": [v1, v2], "live_examples": examples,
              "monitoring": {"normal_batch": mon_ok, "drifted_batch": mon_drift},
              "registry": load_registry()}
    (REPORTS / "demo.json").write_text(json.dumps(result, indent=2))
    (REPORTS / "evaluation.json").write_text(json.dumps(
        {"champion": version, "metrics": v2["metrics"]}, indent=2))
    (REPORTS / "monitoring.json").write_text(json.dumps(result["monitoring"], indent=2))
    return result

def main():
    ap = argparse.ArgumentParser(prog="aws-mlops-pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--n", type=int, default=2400)
    t.add_argument("--seed", type=int, default=42); t.add_argument("--epochs", type=int, default=300)
    p = sub.add_parser("predict"); p.add_argument("--json", required=True)
    m = sub.add_parser("monitor"); m.add_argument("--drift", type=float, default=0.0)
    sub.add_parser("status"); sub.add_parser("demo")
    args = ap.parse_args()
    if args.cmd == "train":
        print(json.dumps(train_and_register(args.n, args.seed, args.epochs), indent=2))
    elif args.cmd == "predict":
        version, model = load_champion()
        print(json.dumps({"model_version": version, **model.predict(json.loads(args.json))}, indent=2))
    elif args.cmd == "monitor":
        version, model = load_champion()
        print(json.dumps({"model_version": version,
                          **monitor(model, model.stats, generate(n=500, seed=99, drift=args.drift))}, indent=2))
    elif args.cmd == "status":
        print(json.dumps(load_registry(), indent=2))
    elif args.cmd == "demo":
        r = demo()
        for run in r["training_runs"]:
            print(f"{run['version']}: F1={run['metrics']['f1']} acc={run['metrics']['accuracy']} "
                  f"-> {run['promotion']['reason']} (champion={run['promotion']['champion']})")
        print(f"Champion: {r['champion']}")
        print(f"Live faulty sensor: {r['live_examples']['faulty_sensor']}")
        print(f"Monitoring normal: {r['monitoring']['normal_batch']['status']} "
              f"(max drift {r['monitoring']['normal_batch']['max_feature_drift_std']} std)")
        print(f"Monitoring drifted: {r['monitoring']['drifted_batch']['status']} "
              f"(max drift {r['monitoring']['drifted_batch']['max_feature_drift_std']} std)")
        print("Reports: reports/demo.json, reports/evaluation.json, reports/monitoring.json")

if __name__ == "__main__":
    main()
