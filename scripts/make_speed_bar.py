"""README speed figure: 144 solves with 578 x 578 layer matrices, 0.25 um layer, on one GH200, read from benchmarks/results: this work from gh200.json, the other codes from
other_rcwa_gh200.json (each at its fastest setting), S4 from gh200_objective.json.
(a) value, every code; (b) value and gradient, the differentiable codes. Ratios against the first bar, this work, on the same problem (for S4 the binary layer of gh200_objective.json).
Writes docs/figures/speed_comparison.png and .svg.   usage: python scripts/make_speed_bar.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "benchmarks" / "results", ROOT / "docs" / "figures"
gh, others, objective = (json.loads((R / f"{name}.json").read_text(encoding="utf8")) for name in ("gh200", "other_rcwa_gh200", "gh200_objective"))
s4 = objective["s4"]

LABEL = {"torchrdit": "TorchRDIT", "fmmax": "fmmax", "torcwa": "torcwa", "meent_torch": "Meent (torch)", "meent_jax": "Meent (JAX)", "grcwa": "grcwa (CPU)", "inkstone": "inkstone (CPU)",
         "rcwa": "rcwa (CPU)", "s4": f"S4 (CPU, {s4['processes']} cores)", "spectra": f"SPECTRA-RCWA {gh['version']}"}


def fastest(code):
    """The row of a code with the least time, value plus value and gradient.  Settings of TorchRDIT with an error of the value above 1e-4 do not count."""
    found = [r for r in others if r["code"] == code and r["thickness_um"] == 0.25 and (code != "torchrdit" or r["value_error"] <= 1e-4)]
    return min(found, key=lambda r: r["value_s"] + (r["value_grad_s"] or 0.0))


rows = [fastest(code) for code in LABEL if code not in ("s4", "spectra")] + [dict(code="s4", device="CPU", value_s=s4["value_s"])]
rows = [dict(gh["cases"]["compare_025um"]["auto"], code="spectra", device=gh["device"])] + sorted(rows, key=lambda r: r["value_s"])
BLUE, GREY, LIGHT = "#0072B2", "#9a9a9a", "#c8c8c8"


def panel(ax, key):
    for y, r in enumerate(rows):
        t, ours = r.get(key), r["code"] == "spectra"
        if not t:
            ax.text(0.012, y, "no gradient", va="center_baseline", fontsize=9, color="#666666")
            continue
        ax.barh(y, t, color=BLUE if ours else LIGHT if "CPU" in r["device"] else GREY, height=0.62)
        lab = f"{t:.3f} s" if t < 0.0995 else f"{t:.2f} s" if t < 1 else f"{t:.1f} s" if t < 100 else f"{t:.0f} s"
        if y > 0:
            base = objective["this_work"]["binary"] if r["code"] == "s4" else rows[0]
            ratio = float(f"{t / base[key]:.2g}")
            lab += f"  ({ratio:.1f}x)" if ratio < 10 else f"  ({ratio:,.0f}x)"
        ax.text(t * 1.2, y, lab, va="center_baseline", fontsize=9, fontweight="bold" if ours else "normal")
    ax.set_yticks(range(len(rows)), [LABEL[r["code"]] for r in rows])
    ax.set_xscale("log")
    ax.set_xlim(0.01, 2e4)
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(True)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.6), dpi=200, sharey=True)
panel(a, "value_s")
a.set_xlabel("Value only (s)")
a.invert_yaxis()
panel(b, "value_grad_s")
b.set_xlabel("Value and gradient (s)")
for ax, t in ((a, "a"), (b, "b")):
    ax.text(-0.02, 1.03, t, transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right")
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "speed_comparison.png")
fig.savefig(OUT / "speed_comparison.svg")
print("ok")
