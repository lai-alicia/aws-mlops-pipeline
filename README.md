# End-to-End MLOps Pipeline

Train → version → gate → promote → monitor, built as Project 3 of a
four-project AWS/cloud-security portfolio. The model predicts **OT sensor
fault risk** (temperature, vibration, pressure, RPM, motor current, humidity,
acoustics, oil particles) on **synthetic data only** — no real plant or OT
data anywhere.

## What it does

- **Training**: pure-stdlib logistic regression (no installs, CI-friendly),
  deterministic synthetic dataset, held-out evaluation
  (accuracy / precision / recall / F1 / confusion matrix).
- **Version tracking**: every run is registered as `models/vN/` with
  `model.json` + `metadata.json` (metrics, config, dataset fingerprint,
  timestamp) and indexed in `models/registry.json`. On AWS this maps to
  S3 artifacts + SageMaker Model Registry metadata — same contract.
- **Promotion gate**: a challenger becomes champion only if F1 ≥ 0.80
  **and** it beats the current champion. Weak models are registered but
  never promoted (covered by tests).
- **Monitoring**: per-feature drift (mean shift in reference std units),
  predicted fault-rate shift, and measured scoring latency, with
  OK / WARN / ALERT status and a recommended action.
- **CI/CD (GitHub Actions)**:
  - `ci.yml` — tests + demo lifecycle on every push/PR, reports uploaded
    as artifacts.
  - `train-and-deploy.yml` — manual/weekly retrain, gate, package the
    champion as a zip artifact; Lambda deployment to `ap-southeast-1`
    runs only if repo variable `ENABLE_AWS_DEPLOY=true` and AWS secrets
    are set (off by default, nothing deploys itself).

## Demo results (synthetic, held-out test sets)

| Run | Train data | Accuracy | F1 | Outcome |
|---|---|---|---|---|
| v1 | 1,600 rows | 0.9500 | 0.9123 | First champion |
| v2 | 3,200 rows | 0.9637 | 0.9414 | Beats v1 → promoted to champion |

Monitoring demo: normal batch **OK** (max drift 0.092σ, predicted fault
rate 0.308); sensor-drifted batch **ALERT** (max drift 0.95σ, predicted
fault rate 0.648) → action: investigate sensors, retrain a challenger,
gate before promotion. Live example: faulty sensor → `FAULT_RISK`,
probability 0.9992, severity HIGH; normal sensor → `NORMAL`, 0.0289, LOW.

> Synthetic-data results prove the pipeline end to end; they are not a
> claim about real-world fault-detection rates.

## Run it (Python 3.10+, no installs)

```bash
python3 -m src.cli demo                  # full lifecycle: v1 -> v2 -> monitor
python3 -m src.cli train --n 3200 --seed 7
python3 -m src.cli status                # registry: versions + champion
python3 -m src.cli predict --json '{"temperature_c": 84, "vibration_mm_s": 7.2}'
python3 -m src.cli monitor --drift 1.0   # simulate sensor drift
python3 tests/test_pipeline.py           # 5/5 tests
docker build -t aws-mlops-pipeline . && docker run aws-mlops-pipeline
```

## Architecture

```
synthetic sensors -> train -> evaluate -> registry (vN + fingerprint)
                                          |  F1 gate vs champion
                                          v
                              champion -> predict (Lambda-ready zip)
                                          |
                              monitoring: drift / fault-rate / latency
                                          |  ALERT
                                          v
                              retrain challenger -> gate -> promote
```

Next steps: S3/SageMaker registry backend, PSI drift, scheduled retraining
on real (public) datasets, and wiring the champion scorer behind the
Project 1 security automation — audit-only, free tier.
