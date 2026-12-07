"""Generate the built-in labeled sample file (data/samples.jsonl).

Surface-inspection samples for a scratch classifier. Features are normalized
to [0, 1]. Two samples are deliberately mislabeled so the drill has something
to correct: their features clearly belong to the opposite class.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "samples.jsonl"
FEATURES = ["length_mm", "width_mm", "depth_um", "contrast", "edge_sharpness"]
N = 64
SEED = 7


def make_sample(rng: random.Random, scratch: bool) -> dict:
    center = 0.72 if scratch else 0.28
    feats = {
        k: round(min(1.0, max(0.0, rng.gauss(center, 0.09))), 4) for k in FEATURES
    }
    return {"features": feats, "label": 1 if scratch else 0}


def main() -> None:
    rng = random.Random(SEED)
    samples = [make_sample(rng, True) for _ in range(N // 2)]
    samples += [make_sample(rng, False) for _ in range(N // 2)]
    rng.shuffle(samples)

    # Deliberate label errors for the drill (features say one thing, the
    # stored label says the other). The inspector corrects these via the API.
    mislabeled = {"s0014", "s0045"}

    lines = []
    for i, s in enumerate(samples, start=1):
        sid = f"s{i:04d}"
        label = s["label"]
        if sid in mislabeled:
            label = 1 - label
        lines.append(json.dumps({
            "sample_id": sid,
            "features": s["features"],
            "label": label,
        }))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} samples to {OUT}")
    for sid in sorted(mislabeled):
        pos = next(i for i, l in enumerate(lines) if f'"sample_id": "{sid}"' in l)
        print(f"mislabeled {sid}: position {pos} (0-based), batch {pos // 8} (batch_size=8)")


if __name__ == "__main__":
    main()
