"""Shared matplotlib style for all report figures."""
from pathlib import Path

import matplotlib as mpl

FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)

COL = {"clean": "#4C72B0", "anom": "#DD8452", "null": "0.75", "abl": "#8172B3", "base": "#55A868"}
KIND_COL = {"spike": "#4C72B0", "level": "#DD8452", "frequency": "#55A868", "variance": "#C44E52",
            "amplitude": "#8172B3"}
SCORE_COL = {"abs_err": "#C44E52", "sd": "#4C72B0", "z": "#8172B3", "lin_err": "0.55"}
SCORE_LAB = {"abs_err": "|error|", "sd": "sample sd", "z": "|error| / sd", "lin_err": "linear interp. |error|"}


def setup():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    })


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    print("saved", FIG / f"{name}.pdf")
