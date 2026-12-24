"""Generate Publication-Ready Figure 3: Performance Comparison With vs Without EDL
Directly reads real experimental JSON outputs (zero hardcoded values):
  - Without EDL (Softmax): outputs/figure3_wo_edl/figure3_wo_edl_summary.json
  - With EDL (Full DUNE) : outputs/dune_5datasets/dune_5datasets_summary.json + outputs/infonce_full/infonce_full_summary.json
Saves vector PDF and 300-DPI PNG.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "outputs", "figure3_wo_edl", "figure3_wo_edl_summary.json"), "r", encoding="utf-8-sig") as f:
        wo_edl = json.load(f)["datasets"]
    with open(os.path.join(root, "outputs", "figure3_wo_edl", "ytf50_wo_edl_summary.json"), "r", encoding="utf-8-sig") as f:
        wo_edl["YTF50"] = json.load(f)
    with open(os.path.join(root, "outputs", "dune_5datasets", "dune_5datasets_summary.json"), "r", encoding="utf-8-sig") as f:
        with_edl_5 = json.load(f)["datasets"]
    with open(os.path.join(root, "outputs", "dune_ytf50_300ep", "ytf50_dune_mid_summary.json"), "r", encoding="utf-8-sig") as f:
        ytf50_ev = json.load(f)["evidence_head"]
    with open(os.path.join(root, "outputs", "infonce_full", "infonce_full_summary.json"), "r", encoding="utf-8-sig") as f:
        c10_ev = json.load(f)["evidence_head"]

    with_edl = {
        "Caltech-2V": with_edl_5["Caltech-2V"]["evidence_head"],
        "CIFAR-10": {
            "ACC": round(c10_ev["ACC"] * 100.0, 4),
            "NMI": round(c10_ev["NMI"] * 100.0, 4),
            "ARI": round(c10_ev["ARI"] * 100.0, 4),
        },
        "Caltech101": with_edl_5["Caltech101"]["evidence_head"],
        "CIFAR-100": with_edl_5["CIFAR-100"]["evidence_head"],
        "YTF50": ytf50_ev,
        "CCV": with_edl_5["CCV"]["evidence_head"],
    }

    ds_order = ["Caltech-2V", "CIFAR-10", "Caltech101", "CIFAR-100", "YTF50", "CCV"]
    ds_labels = ["Caltech-2V", "CIFAR-10", "Caltech101", "CIFAR-100", "YTF50", "CCV"]

    acc_wo = [wo_edl[d]["softmax_head"]["ACC"] for d in ds_order]
    nmi_wo = [wo_edl[d]["softmax_head"]["NMI"] for d in ds_order]
    ari_wo = [wo_edl[d]["softmax_head"]["ARI"] for d in ds_order]

    acc_wi = [with_edl[d]["ACC"] for d in ds_order]
    nmi_wi = [with_edl[d]["NMI"] for d in ds_order]
    ari_wi = [with_edl[d]["ARI"] for d in ds_order]

    series = [
        ("ACC (w/o EDL)", acc_wo, "#4472C4"),
        ("NMI (w/o EDL)", nmi_wo, "#ED7D31"),
        ("ARI (w/o EDL)", ari_wo, "#FFC000"),
        ("ACC (w/ EDL)",  acc_wi, "#70AD47"),
        ("NMI (w/ EDL)",  nmi_wi, "#26A69A"),
        ("ARI (w/ EDL)",  ari_wi, "#E15759"),
    ]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    x = np.arange(len(ds_order))
    n_bars = len(series)
    bar_w = 0.125
    gap = 0.01

    for i, (label, vals, color) in enumerate(series):
        offset = (i - (n_bars - 1) / 2.0) * (bar_w + gap)
        bars = ax.bar(x + offset, vals, width=bar_w, label=label, color=color, edgecolor="none", zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.8,
                f"{v + 1e-9:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
                color="#333333",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=11, fontweight="bold")
    ax.set_ylabel("Performance Metric (%)", fontsize=12, fontweight="bold")
    ax.set_title("Performance Comparison: With vs. Without EDL", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylim(0, 96)
    ax.set_yticks(np.arange(0, 91, 10))
    ax.yaxis.grid(True, linestyle="-", alpha=0.35, color="#CCCCCC", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAAAAA")
    ax.spines["bottom"].set_color("#AAAAAA")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=6,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.2,
        handlelength=1.2,
    )

    plt.tight_layout()
    out_dir = os.path.join(root, "outputs", "figure3_wo_edl")
    pdf_path = os.path.join(out_dir, "Figure3_With_vs_Without_EDL.pdf")
    png_path = os.path.join(out_dir, "Figure3_With_vs_Without_EDL.png")
    root_pdf = os.path.join(root, "EDL_Performance_new.pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(root_pdf, bbox_inches="tight")
    plt.close()
    print("Saved:", pdf_path)
    print("Saved:", png_path)
    print("Saved:", root_pdf)


if __name__ == "__main__":
    main()
