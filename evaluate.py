import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from simulator import Robot, scenes, simulate

SEED = 2026
SCENE_COUNT = 1000
OUTCOMES = ("success", "collision", "angle", "timeout")


def main():
    project = Path(__file__).resolve().parent
    params = json.loads((project / "gains.json").read_text(encoding="utf-8-sig"))
    gains = np.array([[params[key] for key in ("k_rho", "k_alpha", "k_beta")]])
    robot = Robot()
    cases = scenes(np.random.default_rng(SEED), SCENE_COUNT, robot)
    status, elapsed = simulate(gains, cases, robot)
    status, elapsed = status[0], elapsed[0]
    success = status == "success"
    times = elapsed[success]
    counts = np.array([np.count_nonzero(status == key) for key in OUTCOMES])
    rates = 100 * counts / SCENE_COUNT

    print(f"Seed {SEED} | {SCENE_COUNT} scenes | gains {gains[0].tolist()}")
    for label, count, rate in zip(OUTCOMES, counts, rates):
        print(f"{label:>10}: {count:4d} ({rate:.1f}%)")
    print(f"Mean duration across all outcomes: {elapsed.mean():.2f} s")
    if times.size:
        print(f"Successful runs: mean {times.mean():.2f} s | "
              f"median {np.median(times):.2f} s | P95 {np.percentile(times, 95):.2f} s")

    fig, (outcomes, timing, widths) = plt.subplots(1, 3, figsize=(12, 3.7),
                                                   layout="constrained")
    bars = outcomes.bar(["Success", "Collision", "Angle", "Timeout"], rates,
                        color=["#178477", "#cb553e", "#c89636", "#70829b"])
    outcomes.bar_label(bars, labels=[f"{rate:.1f}%" for rate in rates], padding=3)
    outcomes.set(title="Scenario outcomes", ylabel="Share of scenarios (%)", ylim=(0, 113))

    if times.size:
        timing.hist(times, bins=20, color="#178477", edgecolor="white")
        timing.axvline(times.mean(), color="#cb553e", linestyle="--", label="Mean")
        timing.legend()
    else:
        timing.text(0.5, 0.5, "No successful runs", transform=timing.transAxes,
                    ha="center")
    timing.set(title="Successful runs", xlabel="Time (s)", ylabel="Scenarios")

    gap = cases[3]
    edges = np.linspace(robot.width + 0.06, robot.width + 0.55, 6)
    totals, _ = np.histogram(gap, bins=edges)
    passed, _ = np.histogram(gap[success], bins=edges)
    rates_by_gap = np.divide(100.0 * passed, totals, where=totals > 0,
                             out=np.full(totals.shape, np.nan))
    centers = (edges[:-1] + edges[1:]) / 2
    bars = widths.bar(100 * centers, rates_by_gap, width=85 * np.diff(edges),
                      color="#53769a")
    widths.bar_label(bars, labels=[f"{p}/{n}" if n else ""
                                   for p, n in zip(passed, totals)], padding=3)
    widths.set(title="Success by opening width", xlabel="Opening width (cm)",
               ylabel="Success rate (%)", ylim=(0, 113))
    fig.suptitle(f"Saved gains | {SCENE_COUNT} scenarios | seed {SEED}")
    output = project / "evaluation.png"
    fig.savefig(output, dpi=160)
    print(f"Plot saved to {output}")
    plt.show()


if __name__ == "__main__":
    main()
