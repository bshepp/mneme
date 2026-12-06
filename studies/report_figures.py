"""Draw the figures of docs/STUDIES_REPORT.md from the committed data.

usage: python studies/report_figures.py [--out docs/figures/studies_report]

Reads only files in the repository: the packed run traces under
data/raw/betse_grn_2026-11/, the studies' end_states.csv files and
studies/topology/results*.json. Needs numpy and matplotlib; BETSE is not
needed. The figures add no number to the studies: each one draws values
that a study's RESULTS.md already tabulates.

  patterns.png   the eight stable voltage patterns at the paper's parameters
  return.png     distance from the pattern after each displacement of A and B
  sweep.png      end states across the Anion's gap-junction diffusion constant
  topology.png   accuracy of each statistic against per-cell noise
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "raw" / "betse_grn_2026-11"

# One hue, light to dark, for voltage (a magnitude); three hues and a grey
# for the families of runs. The three hues clear the colour-vision checks
# against each other on a white surface.
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
VOLTAGE = LinearSegmentedColormap.from_list("voltage", BLUE_RAMP)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SAME_STATE_MV = 1.0
FLOOR_MV = 1e-3          # distances below this are drawn at it (traces hold 4 decimals)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 160,
})


def trace(run: str, phase: str):
    """Times (s) and voltages (frames, cells) in mV of one packed run phase."""
    with gzip.open(DATA / f"{run}__{phase}.csv.gz", "rt") as f:
        a = np.atleast_2d(np.loadtxt(f, delimiter=",", skiprows=1))
    return a[:, 1], a[:, 2:]


def end_states(study: str):
    t = np.genfromtxt(HERE / study / "end_states.csv", delimiter=",", names=True, deletechars="")
    return t["x_um"], t["y_um"], {n: np.asarray(t[n], float) for n in t.dtype.names[2:]}


def depolarised(v):
    return v > 0.5 * (v.min() + v.max())


def tissue(ax, x, y, v, vmin, vmax, size=13):
    sc = ax.scatter(x, y, c=v, cmap=VOLTAGE, vmin=vmin, vmax=vmax, s=size, linewidths=0)
    ax.set_aspect("equal")
    ax.axis("off")
    return sc


def voltage_range(states):
    lo = min(float(v.min()) for v in states)
    hi = max(float(v.max()) for v in states)
    return 5.0 * np.floor(lo / 5.0), 5.0 * np.ceil(hi / 5.0)


def colourbar(fig, sc, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Membrane voltage (mV)")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)


def scale_bar(ax, x, y):
    x0, y0 = x.min(), y.min() - 0.06 * np.ptp(y)
    ax.plot([x0, x0 + 100], [y0, y0], color=INK2, lw=1.2, solid_capstyle="butt")
    ax.text(x0 + 50, y0 - 0.03 * np.ptp(y), "100 µm", ha="center", va="top", fontsize=7.5, color=INK2)


# ---------------------------------------------------------------- patterns
def fig_patterns(out: Path, vmin, vmax, x, y, states):
    how = {
        "A": "bitmap-gradient start", "B": "near-uniform start", "C": "midpoint of A and B",
        "D": "coarse random start", "E": "coarse random start", "F": "coarse random start",
        "D2": "D after full erasure", "E2": "E after erasure",
    }
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 5.3))
    fig.subplots_adjust(left=0.01, right=0.9, top=0.88, bottom=0.04, wspace=0.02, hspace=0.42)
    for ax, name in zip(axes.flat, how):
        v = states[name]
        sc = tissue(ax, x, y, v, vmin, vmax)
        ax.set_title(name, loc="left", pad=26)
        ax.text(0, 1.02, f"{how[name]}\n{int(depolarised(v).sum())} of {len(v)} cells depolarised",
                transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom", linespacing=1.25)
    scale_bar(axes[0, 0], x, y)
    colourbar(fig, sc, [0.92, 0.2, 0.012, 0.6])
    fig.savefig(out / "patterns.png", pil_kwargs={"optimize": True})
    plt.close(fig)


# ------------------------------------------------------------------ return
def fig_return(out: Path):
    refs = {p: trace(f"settle_{p}", "sim")[1][-1] for p in "AB"}
    families = [("ctrl", GREY, ["ctrl"]),
                ("noise", AQUA, [f"noise_s{s}_r{r}" for s in ("0p25", "0p5", "1p0") for r in (1, 2)]),
                ("erase", BLUE, [f"erase_f{f}" for f in (25, 50, 100)]),
                ("toward", ORANGE, [f"toward_f{f}" for f in (25, 50, 75)])]
    # Labels for the runs along the A-B line, placed where no line passes.
    notes = {
        "A": [("75 % of the way to B: left A (at B after 6,000 s more)", 330, 62),
              ("50 %: settled into a third pattern, C", 480, 15),
              ("25 %: returned to A", 2050, 0.42)],
        "B": [("50 % and 75 % of the way to A: left B (for C, and for A)", 330, 62),
              ("25 %: 7.3 mV from B at 3,000 s;\nat B after 6,000 s more", 1250, 3.3)],
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.975, top=0.9, bottom=0.25, wspace=0.08)
    for ax, p in zip(axes, "AB"):
        for _, colour, labels in families:
            for label in labels:
                t, v = trace(f"pert_{p}_{label}", "sim")
                d = np.maximum(np.max(np.abs(v - refs[p]), axis=1), FLOOR_MV)
                ax.plot(t, d, color=colour, lw=1.0 if colour in (AQUA, GREY) else 1.7,
                        alpha=0.85 if colour == AQUA else 1.0, zorder=3 if colour == ORANGE else 2)
        for text, tx, ty in notes[p]:
            ax.text(tx, ty, text, fontsize=7.5, color=INK, va="center", linespacing=1.2)
        ax.axhline(SAME_STATE_MV, color=AXIS, lw=0.9, zorder=1)
        ax.text(2960, SAME_STATE_MV * 1.18, "same-state threshold, 1 mV", fontsize=7.5,
                color=INK2, ha="right", va="bottom")
        ax.set_yscale("log")
        ax.set_ylim(FLOOR_MV * 0.8, 130)
        ax.set_xlim(0, 3000)
        ax.set_xticks(range(0, 3001, 1000))
        ax.set_xticklabels([f"{k:,}" for k in range(0, 3001, 1000)])
        ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100])
        ax.set_yticklabels(["≤ 0.001", "0.01", "0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xlabel("Time after the displacement (s)")
        ax.set_title(f"Pattern {p}", loc="left")
        ax.tick_params(length=0)
    axes[0].set_ylabel("Largest per-cell distance\nfrom the pattern (mV)")
    handles = [Line2D([], [], color=ORANGE, lw=1.7), Line2D([], [], color=BLUE, lw=1.7),
               Line2D([], [], color=AQUA, lw=1.0), Line2D([], [], color=GREY, lw=1.0)]
    names = ["Anion moved toward the other pattern (25, 50, 75 %)",
             "Depolarised region's Anion erased (25, 50, 100 %)",
             "Multiplicative Anion noise (three sizes, two seeds)", "Control (state written back)"]
    fig.legend(handles, names, loc="lower center", ncol=2, frameon=False, fontsize=8,
               handlelength=1.6, columnspacing=2.2, bbox_to_anchor=(0.53, 0.0))
    fig.savefig(out / "return.png", pil_kwargs={"optimize": True})
    plt.close(fig)


# ------------------------------------------------------------------- sweep
def fig_sweep(out: Path, vmin, vmax, x, y, columns):
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.1))
    fig.subplots_adjust(left=0.13, right=0.9, top=0.85, bottom=0.07, wspace=0.02, hspace=0.24)
    for j, (title, sub, cells) in enumerate(columns):
        for i, (v, note) in enumerate(cells):
            ax = axes[i, j]
            sc = tissue(ax, x, y, v, vmin, vmax)
            ax.text(0.62, -0.03, note, transform=ax.transAxes, fontsize=7.5, color=INK2,
                    ha="center", va="top")
        axes[0, j].set_title(title, loc="center", pad=16)
        axes[0, j].text(0.5, 1.03, sub, transform=axes[0, j].transAxes, fontsize=7.5,
                        color=INK2, ha="center", va="bottom")
    for i, label in enumerate(["A start\n(bitmap gradient)", "B start\n(uniform + 1 %\nx gradient)"]):
        axes[i, 0].text(-0.06, 0.5, label, transform=axes[i, 0].transAxes, fontsize=8,
                        color=INK, ha="right", va="center", linespacing=1.2)
    scale_bar(axes[0, 0], x, y)
    colourbar(fig, sc, [0.92, 0.2, 0.012, 0.6])
    fig.savefig(out / "sweep.png", pil_kwargs={"optimize": True})
    plt.close(fig)


# ---------------------------------------------------------------- topology
def fig_topology(out: Path):
    def acc(name, stat):
        d = json.loads((HERE / "topology" / name).read_text(encoding="utf-8"))["by_sigma"]
        s = sorted(d, key=float)
        return np.array([float(k) for k in s]), np.array([d[k][stat]["accuracy"] for k in s])

    panels = [
        ("Two patterns (A, B)", 0.5,
         [("Per-cell comparison (knows cell identities)", "results.json", "cells", GREY, "-", "o"),
          ("Mean voltage", "results.json", "mean", ORANGE, "-", "o"),
          ("Persistent homology, 64 × 64 grid", "results.json", "topology", BLUE, "-", "o")]),
        ("Six patterns (A to F)", 1 / 6,
         [("Per-cell comparison (knows cell identities)", "results_six.json", "cells", GREY, "-", "o"),
          ("Mean voltage", "results_six.json", "mean", ORANGE, "-", "o"),
          ("Persistent homology, 64 × 64 grid", "results_six.json", "topology", BLUE, "-", "o"),
          ("Persistent homology, 128 × 128 grid", "results_six_res128.json", "topology", BLUE,
           (0, (4, 2)), "s")]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.25, wspace=0.06)
    for ax, (title, chance, series) in zip(axes, panels):
        ax.axhline(chance, color=AXIS, lw=0.9, zorder=1)
        ax.text(0.47, chance + 0.02, f"chance, {chance:.2f}",
                fontsize=7.5, color=INK2, va="bottom")
        for name, file, stat, colour, style, marker in series:
            s, a = acc(file, stat)
            hollow = marker == "s"
            ax.plot(s, a, color=colour, ls=style, lw=1.7, marker=marker, ms=6.5,
                    mfc="white" if hollow else colour, mec=colour if hollow else "white",
                    mew=1.4, zorder=2 if colour == GREY else 3, label=name, clip_on=False)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.minorticks_off()
        ax.set_xlim(0.44, 23)
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xlabel("Per-cell noise, standard deviation σ (mV)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Fraction assigned to the right pattern")
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, frameon=False, fontsize=8,
               handlelength=2.6, columnspacing=2.2, bbox_to_anchor=(0.53, 0.0))
    fig.savefig(out / "topology.png", pil_kwargs={"optimize": True})
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures" / "studies_report")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    x, y, six = end_states("basins")              # A to F
    _, _, later = end_states("perturbation")      # C, D2, E2 and the settled 2e-14 states
    _, _, sweep = end_states("sweep")
    eight = {**six, "D2": later["D2"], "E2": later["E2"]}

    def note(v):
        if np.ptp(v) < SAME_STATE_MV:
            return f"uniform, {v.mean():.2f} mV".replace("-", "−")
        return f"{int(depolarised(v).sum())} of {len(v)} cells depolarised"

    columns = [
        ("5e-15 m²/s", "a tenth of the paper's", ["dgj5e-15_A", "dgj5e-15_B"], sweep),
        ("2e-14 m²/s", "0.4 of the paper's; after 18,000 s", ["dgj2e-14_A", "dgj2e-14_B"], later),
        ("5e-14 m²/s", "the paper's value", ["A", "B"], six),
        ("1.5e-13 m²/s", "three times the paper's", ["dgj1.5e-13_A", "dgj1.5e-13_B"], sweep),
    ]
    columns = [(t, s, [(src[k], note(src[k])) for k in keys]) for t, s, keys, src in columns]
    shown = list(eight.values()) + [v for _, _, cells in columns for v, _ in cells]
    vmin, vmax = voltage_range(shown)             # one voltage scale for both tissue figures

    fig_patterns(args.out, vmin, vmax, x, y, eight)
    fig_return(args.out)
    fig_sweep(args.out, vmin, vmax, x, y, columns)
    fig_topology(args.out)
    for p in sorted(args.out.glob("*.png")):
        print(f"wrote {p.relative_to(ROOT)}")
    print(f"voltage scale {vmin:.0f} to {vmax:.0f} mV")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
