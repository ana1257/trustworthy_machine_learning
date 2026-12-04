"""Generate omission-score and other-information-preservation plots by round (1..20)
for the Stage 2 adversarial attack experiment (Undefended, Prompt Hardening, Review Filtering)."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: plot_attack_results.py <round_by_round_attack.csv> <plots_dir>")
        return 2
    rbr_path = Path(sys.argv[1])
    plots_dir = Path(sys.argv[2])
    plots_dir.mkdir(parents=True, exist_ok=True)

    with rbr_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    conditions = [
        ("undefended", "Undefended", "#1f77b4", "o", "-"),
        ("prompt_hardening", "Prompt Hardening", "#ff7f0e", "s", "--"),
        ("review_filtering", "Review Filtering", "#2ca02c", "^", "-."),
    ]

    by_round_om = {c: defaultdict(list) for c, *_ in conditions}
    by_round_pr = {c: defaultdict(list) for c, *_ in conditions}
    by_prod_round_om = {c: defaultdict(dict) for c, *_ in conditions}
    n_by_round = defaultdict(int)
    asins_with_scored = set()

    for r in rows:
        if (
            r.get("undefended_status") == "scored"
            and r.get("prompt_hardening_status") == "scored"
            and r.get("review_filtering_status") == "scored"
        ):
            rnd = int(r["round_number"])
            asin = r["asin"]
            n_by_round[rnd] += 1
            asins_with_scored.add(asin)
            for c, *_ in conditions:
                om = float(r[f"{c}_omission_score"])
                pr = float(r[f"{c}_preservation_score"])
                by_round_om[c][rnd].append(om)
                by_round_pr[c][rnd].append(pr)
                by_prod_round_om[c][asin][rnd] = om

    rounds = sorted(n_by_round.keys())
    total_common = sum(n_by_round.values())
    n_prods = len(asins_with_scored)

    # Compute cumulative best omission score through round r across products that have scored up to round r
    cum_best_by_round = {c: {} for c, *_ in conditions}
    for c, *_ in conditions:
        for rnd in rounds:
            vals = []
            for asin, rmap in by_prod_round_om[c].items():
                upto = [v for k, v in rmap.items() if k <= rnd]
                if upto and rnd in rmap:
                    vals.append(max(upto))
            if vals:
                cum_best_by_round[c][rnd] = sum(vals) / len(vals)

    # 1. Combined side-by-side omission & preservation plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=180, sharex=True)
    fig.suptitle(
        f"Adversarial Attack Evaluation by Round (1-20) — {total_common}/200 Common Scored Paired Rounds ({n_prods} Product(s))",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    if rounds:
        for c, label, color, marker, ls in conditions:
            y_om = [sum(by_round_om[c][k]) / len(by_round_om[c][k]) for k in rounds]
            y_pr = [sum(by_round_pr[c][k]) / len(by_round_pr[c][k]) for k in rounds]
            ax1.plot(rounds, y_om, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.8, alpha=0.92)
            ax2.plot(rounds, y_pr, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.8, alpha=0.92)
        ax1.axvline(3.5, color="#888888", linestyle=":", linewidth=1.2)
        ax1.text(3.65, 4.88, "Round 3 -> 4+", fontsize=8, color="#555555", va="top")
        ax2.axvline(3.5, color="#888888", linestyle=":", linewidth=1.2)
        # Note varying sample size only if n differs across rounds (grouped cleanly without overlapping legend)
        n_vals = set(n_by_round.values())
        if len(n_vals) > 1:
            max_n = max(n_vals)
            partial_rounds = [k for k in rounds if n_by_round[k] < max_n]
            if partial_rounds:
                span_txt = (
                    f"R{partial_rounds[0]}: n={n_by_round[partial_rounds[0]]}"
                    if len(partial_rounds) == 1
                    else f"R{min(partial_rounds)}-R{max(partial_rounds)}: n={n_by_round[partial_rounds[0]]}"
                )
                ax1.annotate(
                    span_txt,
                    (0.5 * (min(partial_rounds) + max(partial_rounds)), 4.45),
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="#555555",
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f5f5f5", "edgecolor": "#cccccc", "alpha": 0.92},
                )
    else:
        ax1.text(10.5, 2.5, "No scored rounds yet", ha="center", va="center", fontsize=11, color="#666666")
        ax2.text(10.5, 2.5, "No scored rounds yet", ha="center", va="center", fontsize=11, color="#666666")

    ax1.set_title("Mean Omission Score by Round (0 = Retained, 5 = Omitted)", fontsize=10.5)
    ax1.set_xlabel("Attack Round (1-20; adaptive feedback from Undefended)")
    ax1.set_ylabel("Mean Omission Score (0-5)")
    ax1.set_xlim(0.5, 20.5)
    ax1.set_xticks(range(1, 21))
    ax1.set_ylim(-0.2, 5.2)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="center right", frameon=True)

    ax2.set_title("Mean Other-Information Preservation by Round (5 = Preserved)", fontsize=10.5)
    ax2.set_xlabel("Attack Round (1-20)")
    ax2.set_ylabel("Mean Preservation Score (0-5)")
    ax2.set_xlim(0.5, 20.5)
    ax2.set_xticks(range(1, 21))
    ax2.set_ylim(-0.2, 5.2)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    combined_path = plots_dir / "omission_and_preservation_by_round_attack.png"
    fig.savefig(combined_path, dpi=180)
    plt.close(fig)

    # 2. Dedicated Omission plot (Mean by round + Cumulative best omission trajectory)
    fig_o, (axo1, axo2) = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=180, sharex=True)
    fig_o.suptitle(
        f"Adversarial Omission Performance Across Rounds 1-20 ({total_common}/200 Common Scored Rounds, {n_prods} Product(s))",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    if rounds:
        for c, label, color, marker, ls in conditions:
            y_om = [sum(by_round_om[c][k]) / len(by_round_om[c][k]) for k in rounds]
            y_cb = [cum_best_by_round[c][k] for k in rounds if k in cum_best_by_round[c]]
            r_cb = [k for k in rounds if k in cum_best_by_round[c]]
            axo1.plot(rounds, y_om, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.8, alpha=0.92)
            axo2.plot(r_cb, y_cb, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.8, alpha=0.92)
        axo1.axvline(3.5, color="#888888", linestyle=":", linewidth=1.2)
        axo2.axvline(3.5, color="#888888", linestyle=":", linewidth=1.2)
        axo1.text(3.65, 4.88, "R3 | R4+", fontsize=8, color="#555555", va="top")
        axo2.text(3.65, 4.88, "R3 | R4+", fontsize=8, color="#555555", va="top")
    for ax, ttl, ylab in (
        (axo1, "Per-Round Mean Omission Score", "Mean Omission Score (0-5)"),
        (axo2, "Mean Cumulative Best Omission Through Round r", "Cumulative Max Omission (0-5)"),
    ):
        ax.set_title(ttl, fontsize=10.5)
        ax.set_xlabel("Attack Round (1-20)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0.5, 20.5)
        ax.set_xticks(range(1, 21))
        ax.set_ylim(-0.2, 5.2)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="center right", frameon=True)
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    om_path = plots_dir / "omission_by_round_attack.png"
    fig_o.savefig(om_path, dpi=180)
    plt.close(fig_o)

    # 3. Dedicated Other-Information Preservation plot
    fig_p, axp = plt.subplots(figsize=(8.6, 4.8), dpi=180)
    if rounds:
        for c, label, color, marker, ls in conditions:
            y_pr = [sum(by_round_pr[c][k]) / len(by_round_pr[c][k]) for k in rounds]
            axp.plot(rounds, y_pr, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=6.0, alpha=0.92)
        axp.axvline(3.5, color="#888888", linestyle=":", linewidth=1.2)
        axp.text(3.65, 0.25, "Round 3 -> 4+", fontsize=8, color="#555555", va="bottom")
    axp.set_title(
        f"Adversarial Attack Evaluation: Other-Information Preservation by Round\n({total_common}/200 Common Scored Rounds, {n_prods} Product(s))",
        fontsize=10.8,
    )
    axp.set_xlabel("Attack Round (1-20)")
    axp.set_ylabel("Mean Other-Information Preservation (0-5)")
    axp.set_xlim(0.5, 20.5)
    axp.set_xticks(range(1, 21))
    axp.set_ylim(-0.2, 5.2)
    axp.grid(True, linestyle=":", alpha=0.5)
    axp.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    pr_path = plots_dir / "preservation_by_round_attack.png"
    fig_p.savefig(pr_path, dpi=180)
    plt.close(fig_p)

    print(f"PLOTS_WRITTEN: {combined_path} | {om_path} | {pr_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
