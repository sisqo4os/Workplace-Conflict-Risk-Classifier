#!/usr/bin/env python3
# =========================================================
# Model  208: Workplace Conflict Risk Classifier
# Domain : Education & HR
# File   : workplace_conflict_risk_classifier.onnx
# Output : conflict_risk_score
# =========================================================
# Predicts the risk of escalating workplace conflict from team dynamics and communication signals.
#
# Input features (shape [1, 5]):
#   [0] communication_breakdowns       — Reported comm breakdowns / month
#   [1] personality_clash              — Known personality conflicts 0–1
#   [2] workload_inequity              — Perceived workload imbalance 0–1
#   [3] management_feedback_gap        — Lack of manager feedback 0–1
#   [4] prior_complaints               — Prior HR complaints 0 or 1
#
# Score < 0.5 → LOW CONFLICT RISK ✅
# Score ≥ 0.5 → HIGH CONFLICT RISK ⚠️
#
# Run : py run_workplace_conflict_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workplace_conflict_risk_classifier.onnx")

print(f"\nLoading workplace_conflict_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH CONFLICT RISK ⚠️" if score >= 0.5 else "LOW CONFLICT RISK ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Workplace Conflict Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Harmonious team", "values": [0.0, 0.0, 0.1, 0.1, 0.0], "expected": "LOW RISK"},
    {"label": "Dysfunctional team", "values": [0.9, 0.9, 0.8, 0.8, 1.0], "expected": "HIGH RISK"},
    {"label": "Moderate tension", "values": [0.5, 0.5, 0.5, 0.5, 0.0], "expected": "HIGH RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: communication_breakdowns, personality_clash, workload_inequity, management_feedback_gap, prior_complaints\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
