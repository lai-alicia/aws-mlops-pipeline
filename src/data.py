"""Synthetic OT sensor data. No real plant/OT data is used anywhere."""
from __future__ import annotations
import hashlib, json, random

FEATURES = ["temperature_c", "vibration_mm_s", "pressure_kpa", "rpm",
            "motor_current_a", "humidity_pct", "acoustic_db", "oil_particles_ppm"]

def _row(rng, fault: bool, drift: float = 0.0) -> dict:
    d = drift  # sensor drift shifts several channels together
    if fault:
        f = dict(temperature_c=rng.gauss(79, 9), vibration_mm_s=rng.gauss(6.0, 2.2),
                 pressure_kpa=rng.gauss(595, 80), rpm=rng.gauss(1380, 140),
                 motor_current_a=rng.gauss(28, 5), humidity_pct=rng.gauss(57, 10),
                 acoustic_db=rng.gauss(83, 6), oil_particles_ppm=rng.gauss(320, 160))
    else:
        f = dict(temperature_c=rng.gauss(64, 8), vibration_mm_s=rng.gauss(3.2, 1.4),
                 pressure_kpa=rng.gauss(530, 60), rpm=rng.gauss(1460, 90),
                 motor_current_a=rng.gauss(23, 4), humidity_pct=rng.gauss(52, 9),
                 acoustic_db=rng.gauss(76, 5), oil_particles_ppm=rng.gauss(185, 95))
    f["temperature_c"] += 9 * d; f["vibration_mm_s"] += 2.2 * d
    f["acoustic_db"] += 5 * d; f["oil_particles_ppm"] += 110 * d
    return {k: round(max(0.0, v), 4) for k, v in f.items()}

def generate(n: int = 2400, seed: int = 42, fault_rate: float = 0.3, drift: float = 0.0):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        fault = rng.random() < fault_rate
        rows.append({"features": _row(rng, fault, drift), "label": int(fault)})
    rng.shuffle(rows)
    return rows

def split(rows, test_frac: float = 0.25):
    cut = int(len(rows) * (1 - test_frac))
    return rows[:cut], rows[cut:]

def fingerprint(rows, config: dict) -> str:
    payload = json.dumps({"n": len(rows), "config": config,
                          "head": rows[:5]}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]

def feature_stats(rows) -> dict:
    stats = {}
    for name in FEATURES:
        vals = [r["features"][name] for r in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        stats[name] = {"mean": round(mean, 4), "std": round(var ** 0.5, 4) or 1.0}
    return stats
