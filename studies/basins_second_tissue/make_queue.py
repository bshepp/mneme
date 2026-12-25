"""Write the run queue for studies/run_queue.sh, leaving out finished runs.

usage: make_queue.py <run_dir> [--phase init|sim] [--list <file>]

A run is finished when its voltage export holds every frame. Any other run
is queued, and the log markers of a run that was cut off are removed, so the
same command starts the study and picks it up after a power cut or a
reboot. Use it only while no run is going: it cannot tell a run in progress
from one that was cut off.

--phase sim queues the extension runs listed in extend_runs.txt. --list names
another run list in <run_dir>; studies/perturbation_second_tissue uses it.
"""
import argparse
from pathlib import Path

FRAMES = {"init": 199, "sim": 199}       # 6,000 s sampled every 30 s
LISTS = {"init": "basin2_runs.txt", "sim": "extend_runs.txt"}


def n_frames(run_dir: Path, run: str, phase: str) -> int:
    d = run_dir / "RESULTS" / run / phase / "Vmem2D_TextExport"
    return len(list(d.glob("Vmem2D_*.csv"))) if d.is_dir() else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--phase", choices=["init", "sim"], default="init")
    ap.add_argument("--list", help="run list to use in place of the phase's own")
    a = ap.parse_args(argv)
    runs = (a.run_dir / (a.list or LISTS[a.phase])).read_text(encoding="utf-8").split()
    todo = [r for r in runs if n_frames(a.run_dir, r, a.phase) != FRAMES[a.phase]]
    for r in todo:
        for suffix in ("out", "done"):
            (a.run_dir / "logs" / f"{r}.{suffix}").unlink(missing_ok=True)
    lines = [f"{r}|{a.phase},plot {a.phase}|1" for r in todo]
    (a.run_dir / "queue.txt").write_text("".join(line + "\n" for line in lines),
                                         encoding="utf-8", newline="\n")
    print(f"{len(runs) - len(todo)} of {len(runs)} runs finished; {len(todo)} queued")


if __name__ == "__main__":
    main()
