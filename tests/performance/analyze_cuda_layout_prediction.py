"""Replay layout predictions against saved timings; never executes GPU work.

Run with JAX_PLATFORMS=cpu python -m tests.performance.analyze_cuda_layout_prediction
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from beamz.simulation.cuda.tuning import predict_layout


def analyze():
    fixture = Path(__file__).with_name("fixtures") / "rtx3090-layout.json"
    records = []
    for profile in json.loads(fixture.read_text()):
        shape = profile["shape"]
        samples = profile["samples_s"]
        timings = {key: statistics.median(values) for key, values in samples.items()}
        prediction = predict_layout(shape)
        choice = prediction["choice"]
        selected = "".join(map(str, choice["axes"])) + "/" + choice["shell_tile"]
        best = min(timings, key=timings.get)
        records.append(
            dict(
                source=profile["source"],
                shape=shape,
                selected=selected,
                measured_fastest=best,
                selected_time_s=timings[selected],
                slowdown_from_fastest_pct=100 * (timings[selected] / timings[best] - 1),
                throughput_gain_over_canonical_pct=100
                * (timings["012/64x4"] / timings[selected] - 1),
                prediction=prediction,
            )
        )
    return dict(
        note="Retrospective replay, not independent held-out validation or new timings",
        profiles=len(records),
        distinct_shapes=len({tuple(r["shape"]) for r in records}),
        worst_slowdown_from_fastest_pct=max(
            r["slowdown_from_fastest_pct"] for r in records
        ),
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["records"]:
        print(
            f"{row['source']}: {row['selected']}, "
            f"gain {row['throughput_gain_over_canonical_pct']:.2f}%, "
            f"gap to fastest {row['slowdown_from_fastest_pct']:.2f}%"
        )
    print(
        f"{result['profiles']} profiles, {result['distinct_shapes']} distinct shapes; "
        f"worst gap {result['worst_slowdown_from_fastest_pct']:.3f}%"
    )


if __name__ == "__main__":
    main()
