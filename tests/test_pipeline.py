"""Run: python3 tests/test_pipeline.py  (also pytest-compatible)."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import generate, split, FEATURES
from src.model import train, evaluate
from src.registry import register, promote, load_registry, promotion_decision
from src.monitor import monitor

def test_data_deterministic_and_shaped():
    a, b = generate(100, seed=1), generate(100, seed=1)
    assert a == b and len(a) == 100
    assert set(a[0]["features"]) == set(FEATURES) and a[0]["label"] in (0, 1)

def test_training_learns():
    tr, te = split(generate(1600, seed=42))
    metrics = evaluate(train(tr, epochs=250), te)
    assert metrics["f1"] > 0.85 and metrics["accuracy"] > 0.85, metrics

def test_registry_versions_and_gate():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        tr, te = split(generate(1200, seed=3))
        model = train(tr, epochs=200)
        good = register(model, evaluate(model, te), "fp-good", {}, base=base)
        assert good["version"] == "v1" and promote("v1", base=base)["promote"]
        weak = register(model, {"f1": 0.50}, "fp-weak", {}, base=base)
        decision = promote(weak["version"], base=base)
        assert not decision["promote"] and load_registry(base)["champion"] == "v1"
        assert promotion_decision({"metrics": {"f1": 0.99}}, load_registry(base))["promote"]

def test_monitor_detects_drift():
    tr, _ = split(generate(1600, seed=42))
    model = train(tr, epochs=250)
    ok = monitor(model, model.stats, generate(500, seed=99))
    bad = monitor(model, model.stats, generate(500, seed=99, drift=1.0))
    assert ok["status"] == "OK", ok
    assert bad["status"] == "ALERT" and bad["max_feature_drift_std"] > ok["max_feature_drift_std"], bad

def test_predict_probability_range():
    tr, _ = split(generate(800, seed=5))
    model = train(tr, epochs=150)
    out = model.predict(tr[0]["features"])
    assert 0.0 <= out["fault_probability"] <= 1.0 and out["label"] in ("NORMAL", "FAULT_RISK")

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print(f"PASS {t.__name__}")
    print(f"{len(tests)}/{len(tests)} tests pass")
