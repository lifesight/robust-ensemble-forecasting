"""Supplementary figure: trimmed mean minus accumulating portfolio selection, by pool size,
with a LOWESS smooth. Negative values favour the trimmed mean, as elsewhere in the paper.
"""
import os
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
import statsmodels.api as sm
import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import RESULTS, FIGURES

mpl.rcParams.update({"figure.dpi":120,"savefig.dpi":300,"font.size":14,"font.family":"DejaVu Sans",
    "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":0.25,
    "axes.axisbelow":True,"legend.frameon":False,"axes.titlesize":15,"axes.labelsize":14})

L = pd.read_csv(RESULTS / "percell_test_metrics_v2.csv", index_col=[0, 1])
d = (L.ens_trimmed - L.acc_sel).values; x = L.pool.values
lo = sm.nonparametric.lowess(d, x, frac=0.4)
clip = 1.0
fig, ax = plt.subplots(figsize=(11, 5.2))
ax.scatter(x, np.clip(d, -clip, clip), s=14, color="#9a9a9a", alpha=0.55, label="cell")
ax.plot(lo[:, 0], lo[:, 1], color="#1a7a4f", lw=3, label="LOWESS smooth")
ax.axhline(0, ls="--", lw=1.2, color="#333")
ax.set_ylim(-0.6, 0.35)
ax.set_xlabel("Pool size (cells whose validation windows ended by the decision date)")
ax.set_ylabel("RelMAE difference\n(trimmed mean − accumulating selection)")

n_out = int(((d < -0.6) | (d > 0.35)).sum())
ax.set_title("Accumulating selection trails the trimmed mean at every pool size\n"
             f"({n_out} cells lie outside the plotted range; negative values favour the trimmed mean)",
             pad=10, fontsize=14)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
for e in ("png", "pdf"):
    fig.savefig(os.path.join(str(FIGURES), f"figure11.{e}"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote figure11.png and .pdf")
