"""Render the README figures and tables from the benchmark JSON files.

Reads only benchmarks/results/gh200.json for this work and gh200_objective.json for torcwa; writes docs/figures/*.png and *.svg.
No number is typed in here.

usage: python scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
OUT = ROOT / "docs" / "figures"

INK, INK2, GRID = "#1a1a1a", "#555555", "#d9d9d9"
BLUE, AQUA, GREY_C, RED = "#2a78d6", "#1baf7a", "#9a9a96", "#c0392b"
CLEAR = dict(facecolor="white", edgecolor="none", pad=1.0)             # behind a label, where a grid line would cross it

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "mathtext.fontset": "dejavusans", "svg.fonttype": "path", "savefig.dpi": 200,
    "legend.frameon": False,
})


def save(fig, stem, **kw):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", **{"bbox_inches": "tight", "facecolor": "white", **kw})
    plt.close(fig)


def fmt_s(t):
    return f"{t:.3g} s"


# ---------------------------------------------------------------------------------------------- data
GH, OBJECTIVE = (json.loads((RES / f"{name}.json").read_text(encoding="utf8")) for name in ("gh200", "gh200_objective"))


# ----------------------------------------------------------------------------------- stage breakdown
GROUPS = [("factors of the layer", "#eb6834", INK), ("elimination, boundary", "#6250d6", "white"), ("solves with the factors", "#1baf7a", INK),                       # name, colour, colour of the number on it
          ("defect, combination of the iterates", "#2a78d6", "white"), ("integral over the layer", "#7a5c3e", "white"), ("permittivity matrices, detector field, objective, rest", "#eda100", INK)]
STAGE_GROUP = {"fwd: assemble E, E^-1": 5, "fwd: detector field, wells": 5, "fwd: objective, autograd of the rest": 5, "bwd: integral over the layer": 4,             # both routes
               "fwd: factors of the layer (FP16)": 0, "fwd: elimination (FP16)": 1, "fwd: solves with the factors": 2, "fwd: defect (FP32)": 3,                       # FP16 factors
               "fwd: combination of the iterates": 3, "fwd: rest of the solve": 5, "bwd: solves with the factors": 2, "bwd: defect (FP32)": 3,
               "bwd: combination of the iterates": 3, "bwd: Taylor terms, rest of the solve": 4,
               "fwd: assemble A = P Q": 0, "fwd: cos, sin": 0, "fwd: thin layer in the reference basis": 0, "fwd: S-matrix doubling": 0, "fwd: boundary": 1,           # FP32 factors
               "fwd: solve for the two polarisations": 2, "bwd: fields on the ends, sweeps": 2, "bwd: fields on the planes": 2}


def fig_stages():
    bars = []
    for how in ("auto", "fp32"):
        fwd, bwd = [0.0] * len(GROUPS), [0.0] * len(GROUPS)
        for name, ms in GH["cases"]["stage"][how]["times_ms"].items():
            (bwd if name.startswith("bwd") else fwd)[STAGE_GROUP[name]] += ms
        bars += [fwd, bwd]
    longest = max(map(sum, bars))
    room = 0.016 * longest                                             # for a number
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    y = [3.1, 2.25, 0.85, 0.0]
    for yi, vals in zip(y, bars):
        left, x = 0.0, -0.4 * room
        for gi, v in enumerate(vals):
            ax.barh(yi, v, left=left, color=GROUPS[gi][1], height=0.62, edgecolor="white", linewidth=1.0)
            if v > room:
                ax.text(left + v / 2, yi, gi + 1, ha="center", va="center_baseline", fontsize=7, color=GROUPS[gi][2])
            elif v:                                                    # above a narrow segment, beside the number of its neighbour
                x = max(left + v / 2, x + room)
                ax.text(x, yi + 0.425, gi + 1, ha="center", va="center_baseline", fontsize=7, color=INK, bbox=CLEAR)
            left += v
        ax.text(left + 0.008 * longest, yi, f"{left:.0f} ms", va="center_baseline", fontsize=7.5, color=INK, bbox=CLEAR)
    ax.set_yticks(y, ["forward", "gradient"] * 2)
    for yi, name in ((2.675, "FP16 factors"), (0.425, "FP32 factors")):
        ax.text(-0.1, yi, name, transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK)
    ax.set_xlim(0, 1.08 * longest)
    ax.set_xlabel(f"time per evaluation on a {GH['device']} (ms)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=g[1], label=f"{i}  {g[0]}") for i, g in enumerate(GROUPS, 1)], ncol=3, fontsize=7, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    save(fig, "stage_breakdown")


# -------------------------------------------------------------------------------------- single solve
def fig_single():
    """Value + gradient per polarisation: 288 of them make an evaluation."""
    ours = GH["cases"]
    rows = [("torcwa, average of 144 solves", OBJECTIVE["torcwa"]["one_solve_value_grad_ms"] / 2, GREY_C), ("this work, one solve", ours["single_578_objective"]["auto"]["value_grad_ms"] / 2, BLUE),
            ("this work, 144 solves in one batch", ours["layer08_grey"]["auto"]["value_grad_s"] / 288 * 1e3, BLUE)]
    fig, ax = plt.subplots(figsize=(6.4, 2.0))
    y = list(range(len(rows)))[::-1]
    top = rows[0][1]
    ax.barh(y, [r[1] for r in rows], height=0.62, color=[r[2] for r in rows], zorder=3)                       # above the axis, which would hide the shortest ones
    for q, (_, t, _c) in zip(y, rows):
        ratio = f"{top / t:.1f}" if top / t < 9.95 else f"{float(f'{top / t:.3g}'):,.0f}"
        ax.text(t + 0.012 * top, q, (f"{t:#.3g} ms" if t < 99.5 else f"{t:,.0f} ms") + ("" if t == top else f"  ({ratio}x)"), va="center_baseline", fontsize=8, bbox=CLEAR)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.25)
    ax.set_xlabel(f"value + gradient per polarisation, complex64, {GH['device']} (ms)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "single_solve")


if __name__ == "__main__":
    fig_stages()
    fig_single()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
