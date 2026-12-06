"""Exact accuracy of the mean-voltage statistic in the topology study.

usage: python studies/topology/mean_accuracy.py [--out results_mean_exact.json]

compare_statistics.py estimates each statistic's accuracy from 40 noisy draws
per pattern. For the mean voltage no sampling is needed. With independent
Gaussian noise of standard deviation sigma on each of n cells, the mean of a
noisy sample of pattern k is normally distributed about the pattern's mean
m_k with standard deviation sigma / sqrt(n). The sample is assigned to the
pattern whose mean is nearest, so it is assigned correctly when its mean
falls between the midpoints from m_k to the neighbouring pattern means. The
accuracy is that normal probability, averaged over the patterns.

The script prints the exact accuracy beside the sampled one from the
committed result files, for the two-pattern test (A, B) and the six-pattern
test (A to F), and the 95 % upper bound on an error rate that a run of
all-correct draws supports. It reads studies/basins/end_states.csv and
needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
END_STATES = HERE.parent / "basins" / "end_states.csv"
TESTS = {"two": (["A", "B"], "results.json"), "six": (list("ABCDEF"), "results_six.json")}


def phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def exact_accuracy(means: np.ndarray, sigma: float, n_cells: int) -> float:
    """Probability that a noisy sample's mean is nearest its own pattern's mean."""
    se = sigma / math.sqrt(n_cells)
    order = np.sort(means)
    if np.any(np.diff(order) == 0):
        raise ValueError("two patterns have the same mean; the statistic cannot separate them")
    total = 0.0
    for i, m in enumerate(order):
        lo = -math.inf if i == 0 else 0.5 * (order[i - 1] + m)
        hi = math.inf if i == len(order) - 1 else 0.5 * (m + order[i + 1])
        total += phi((hi - m) / se) - phi((lo - m) / se)
    return total / len(order)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    table = np.genfromtxt(END_STATES, delimiter=",", names=True)
    payload = {}
    for name, (patterns, results_file) in TESTS.items():
        means = np.array([np.asarray(table[p], float).mean() for p in patterns])
        n_cells = len(table)
        sampled = json.loads((HERE / results_file).read_text(encoding="utf-8"))
        draws = sampled["method"]["draws_per_state"] * len(patterns)
        print(f"{name}: patterns {', '.join(patterns)}; {n_cells} cells; "
              f"{draws} draws per sigma in {results_file}")
        print(f"{'sigma[mV]':>9s} {'exact':>7s} {'sampled':>8s} {'expected errors':>16s} "
              f"{'sampled errors':>15s}")
        rows = {}
        for key in sorted(sampled["by_sigma"], key=float):
            sigma = float(key)
            exact = exact_accuracy(means, sigma, n_cells)
            got = sampled["by_sigma"][key]["mean"]["accuracy"]
            rows[key] = dict(exact=exact, sampled=got)
            print(f"{sigma:9.1f} {exact:7.3f} {got:8.3f} {draws * (1 - exact):16.1f} "
                  f"{draws * (1 - got):15.1f}")
        bound = 1.0 - 0.05 ** (1.0 / draws)
        print(f"  all {draws} draws correct bounds an error rate below {bound:.3f} (95 %)\n")
        payload[name] = dict(patterns=patterns, n_cells=n_cells, draws_per_sigma=draws,
                             mean_voltage_mV=means.tolist(), by_sigma=rows,
                             zero_error_upper_bound_95=bound)

    if args.out is not None:
        args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
