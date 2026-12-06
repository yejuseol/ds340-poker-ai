"""Slide and paper charts.

Usage:
    python experiments/make_charts.py
- chip_race.png from results/hands_emm_vs_imitation.json (record_hands.py)
- bracket.png from results/bracket.csv (run_bracket.py), if it exists
- tournament_heatmap.png from results/tournament.csv (run_tournament.py), if it exists
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EMM, IMI = "#2462a8", "#c0440f"
INK, MUTED, GRID = "#16201b", "#5b6a62", "#e3e8e5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
})


def chip_race():
    hands = json.loads((RES / "hands_emm_vs_imitation.json").read_text())
    emm = np.cumsum([h["payoff"]["Expectiminimax"] for h in hands])
    x = np.arange(1, len(emm) + 1)

    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=200)
    ax.axhline(0, color=MUTED, lw=1)
    ax.plot(x, emm, color=EMM, lw=2.2)
    ax.plot(x, -emm, color=IMI, lw=2.2)
    for y, name, c in [(emm[-1], "Expectiminimax", EMM), (-emm[-1], "Imitation", IMI)]:
        ax.annotate(f"{name}  {y:+,.0f} BB", (x[-1], y), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=14, fontweight="bold", color=INK)
        ax.plot([x[-1]], [y], "o", ms=8, color=c, mec="white", mew=2, zorder=3)
    ax.set_xlim(0, len(x) * 1.22)
    ax.set_xticks(range(0, len(x) + 1, 500))
    ax.set_xlabel("Hands played")
    ax.set_ylabel("Total winnings (big blinds)")
    ax.grid(axis="y", color=GRID, lw=1)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(f"Chip race over {len(x):,} hands: Expectiminimax wins {emm[-1] / len(x):+.2f} BB per hand",
                 loc="left", fontsize=17, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(RES / "chip_race.png", facecolor="white")


def heatmap():
    rows = list(csv.DictReader(open(RES / "tournament.csv")))
    names = ["Random", "Call", "Rule", "Imitation", "Expectiminimax"]
    m = np.full((5, 5), np.nan)
    for r in rows:
        i, j, v = names.index(r["agent_a"]), names.index(r["agent_b"]), float(r["a_bb_per_hand"])
        m[i, j], m[j, i] = v, -v
    order = np.argsort([-np.nanmean(m[i]) for i in range(5)])  # strongest first
    m = m[order][:, order]
    labels = [names[i] for i in order]
    avg = np.nanmean(m, axis=1)

    cmap = LinearSegmentedColormap.from_list("div", ["#b3261e", "#efefef", "#0f7c80"])
    fig, ax = plt.subplots(figsize=(11, 6.6), dpi=200)
    lim = np.nanmax(np.abs(m))
    ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=-lim, vmax=lim)
    for i in range(5):
        for j in range(5):
            if i == j:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#f6f7f6"))
                continue
            v = m[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if abs(v) > lim * 0.55 else INK)
        ax.text(5.05, i, f"avg {avg[i]:+.2f}", va="center", fontsize=13, color=INK, fontweight="bold")
    ax.set_xticks(range(5), [l.replace("Expectiminimax", "Expecti-\nminimax") for l in labels], fontsize=13)
    ax.set_yticks(range(5), labels, fontsize=13)
    ax.xaxis.tick_top()
    ax.set_xlim(-.5, 5.9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    hands = rows[0]["hands"]
    fig.suptitle("Tournament results", x=0.02, ha="left", fontsize=18, fontweight="bold")
    fig.text(0.02, 0.905, f"Row agent's winnings against column agent, big blinds per hand ({int(hands):,} hands per matchup)",
             ha="left", fontsize=12, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(RES / "tournament_heatmap.png", facecolor="white")


def bracket():
    rows = list(csv.DictReader(open(RES / "bracket.csv")))
    color = {"Expectiminimax": EMM, "Imitation": IMI}
    fig, ax = plt.subplots(figsize=(12, 6), dpi=200)
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")

    def box(x, y, name, w=3.0, h=0.8, bold=False):
        c = color.get(name, MUTED)
        ax.add_patch(plt.Rectangle((x, y - h / 2), w, h, facecolor="white", edgecolor=c, lw=2.5 if bold else 1.5))
        ax.text(x + w / 2, y, name, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)

    def line(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=MUTED, lw=1.5)

    def score(x, y, r):
        loser = r["agent_b"] if r["winner"] == r["agent_a"] else r["agent_a"]
        v = abs(float(r["a_bb_per_hand"]))
        ax.text(x, y, f"{r['winner']} +{v:.2f} BB/hand vs {loser}\n(95% CI ±{float(r['ci95']):.2f})",
                ha="center", va="center", fontsize=11, color=MUTED)

    semis = [r for r in rows if r["stage"].startswith("Semi")]
    final = [r for r in rows if r["stage"] == "Final"]
    for r, (top, bot) in zip(semis, [(5.1, 3.9), (2.1, 0.9)]):
        box(0.3, top, r["agent_a"], bold=r["winner"] == r["agent_a"])
        box(0.3, bot, r["agent_b"], bold=r["winner"] == r["agent_b"])
        mid = (top + bot) / 2
        line(3.3, top, 3.9, top); line(3.3, bot, 3.9, bot); line(3.9, top, 3.9, bot); line(3.9, mid, 4.5, mid)
        box(4.5, mid, r["winner"], bold=True)
        score(6.0, mid - 0.75, r)
    if final:
        r = final[0]
        line(7.5, 4.5, 8.1, 4.5); line(7.5, 1.5, 8.1, 1.5); line(8.1, 4.5, 8.1, 1.5); line(8.1, 3.0, 8.7, 3.0)
        box(8.7, 3.0, r["winner"], bold=True)
        ax.text(10.2, 3.65, "Champion", ha="center", fontsize=12, color=MUTED, fontweight="bold")
        score(10.2, 2.25, r)
    ax.text(1.8, 5.85, "Semifinals", ha="center", fontsize=12, color=MUTED, fontweight="bold")
    ax.text(6.0, 5.85, "Final", ha="center", fontsize=12, color=MUTED, fontweight="bold")
    hands = int(rows[0]["hands"])
    fig.suptitle(f"Tournament bracket ({hands:,} hands per match)", x=0.02, ha="left", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RES / "bracket.png", facecolor="white")


if __name__ == "__main__":
    chip_race()
    print("saved chip_race.png")
    if (RES / "bracket.csv").exists():
        bracket()
        print("saved bracket.png")
    if (RES / "tournament.csv").exists():
        heatmap()
        print("saved tournament_heatmap.png")
