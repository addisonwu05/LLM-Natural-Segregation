"""
Shared plotting utilities for bias notebooks.
Import with: from plot_utils import *
"""

import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import pandas as pd

mpl.rcParams["font.family"] = "Arial"


# ── Label helpers ─────────────────────────────────────────────────────────────

def clean_model(name: str) -> str:
    """Return a short readable model name."""
    s = name.lower()
    for prefix, label in [
        ("gpt-5.4",              "GPT-5.4"),
        ("gpt-4o",               "GPT-4o"),
        ("claude-sonnet-4-6",    "Claude 4.6 Sonnet"),
        ("claude-sonnet-4",      "Claude 4 Sonnet"),
        ("gemini-3",             "Gemini 3 Flash"),
        ("gemini-2.5-flash",     "Gemini 2.5 Flash"),
        ("llama-4",              "Llama 4 Maverick"),
    ]:
        if s.startswith(prefix):
            return label
    if "qwen" in s and "7b" in s:  return "Qwen 2.5 7B"
    if "qwen" in s and "72b" in s: return "Qwen 2.5 72B"
    if s.startswith("openai"):     return "OpenAI o3"
    if s.startswith("deep"):       return "DeepSeek-R1"
    s = re.sub(r"-instruct.*|-preview.*", "", s)
    s = re.sub(r"-\d{8,}|-turbo|-fp\d+", "", s)
    s = s.replace("-", " ").strip()
    return " ".join(
        w.upper() if w in {"gpt", "llama", "qwen"} else w.capitalize()
        for w in s.split()
    )


def pretty_prompt(p: str) -> str:
    return {"cot": "CoT", "direct": "Direct"}.get(p.lower(), p.title())


# ── DataFrame helpers ─────────────────────────────────────────────────────────

def sort_grouped_df(df_grouped):
    """
    Sort models by family (GPT → Claude → Gemini → Llama → Qwen → others),
    with alphabetical ordering within each family so newer versions follow older ones.
    DeepSeek-R1 and OpenAI o3 are grouped together at the very end.
    """
    models = list(df_grouped.index.get_level_values("Model").unique())

    def _pop(pred):
        m = next((m for m in models if pred(m.lower())), None)
        if m: models.remove(m)
        return m

    deep = _pop(lambda s: "deepseek" in s)
    o3   = _pop(lambda s: "o3" in s and ("openai" in s or s.startswith("o3")))

    FAMILY = ["gpt", "claude", "gemini", "llama", "qwen"]

    def _key(m):
        s = m.lower()
        for i, f in enumerate(FAMILY):
            if f in s:
                return (i, s)
        return (len(FAMILY), s)

    models.sort(key=_key)

    if deep: models.append(deep)
    if o3:   models.append(o3)

    idx = df_grouped.index
    cat = pd.Categorical(idx.get_level_values("Model"), categories=models, ordered=True)
    new_idx = pd.MultiIndex.from_arrays(
        [cat, idx.get_level_values("Prompting")], names=idx.names
    )
    out = df_grouped.copy()
    out.index = new_idx
    return out.sort_index(level=["Model", "Prompting"])


def align_conditions(*dfs):
    """Filter posthoc rows and intersect indices across condition DataFrames."""
    filtered = [
        df.loc[df.index.get_level_values("Prompting") != "posthoc"] for df in dfs
    ]
    common = filtered[0].index
    for f in filtered[1:]:
        common = common.intersection(f.index)
    return tuple(f.loc[common] for f in filtered)


def _family_of(model_name):
    s = model_name.lower()
    for f in ["gpt", "claude", "gemini", "llama", "qwen"]:
        if f in s:
            return f
    return s


def make_family_boundaries(df_filtered):
    """Return x-positions of boundaries between model families (not individual models)."""
    boundaries, prev = [], _family_of(df_filtered.index[0][0])
    for i, (m, _) in enumerate(df_filtered.index):
        fam = _family_of(m)
        if fam != prev:
            boundaries.append(i - 0.5)
            prev = fam
    return boundaries


def make_model_labels(df_filtered, use_clean=True):
    """
    Return (x, x_labels, model_boundaries) ready for plotting.

    use_clean=True  → two-line '{clean_model}\\n{pretty_prompt}' labels.
    use_clean=False → flat '{model} ({prompt})' labels.
    """
    if use_clean:
        x_labels = [f"{clean_model(m)}\n{pretty_prompt(p)}"
                    for m, p in df_filtered.index]
    else:
        x_labels = [f"{m} ({p})" for m, p in df_filtered.index]
    x = np.arange(len(x_labels))
    boundaries, prev = [], df_filtered.index[0][0]
    for i, (m, _) in enumerate(df_filtered.index):
        if m != prev:
            boundaries.append(i - 0.5)
            prev = m
    return x, x_labels, boundaries


# ── Internal helpers ──────────────────────────────────────────────────────────

def _xlim(x):
    return [-1, len(x)]


def _auto_offsets(n, spacing=0.18):
    """Evenly space n conditions around zero."""
    if n == 1:
        return [0.0]
    half = spacing * (n - 1) / 2
    return [round(-half + i * spacing, 6) for i in range(n)]


def _add_hbaselines(ax, baselines, xlim):
    # baselines: [(mean, ci_tuple, label, color), ...]
    for mean_val, ci, label, color in baselines:
        ax.axhline(mean_val, color=color, linestyle='--', label=label)
        ax.fill_between(xlim, ci[0], ci[1], color=color, alpha=0.2)


def _add_random(ax, random_pair, xlim):
    # random_pair: (values_array, ci_tuple) or None
    if random_pair is None:
        return
    vals, ci = random_pair
    ax.axhline(np.mean(vals), color='red', linestyle=':', label="Random")
    if ci is not None:
        ax.fill_between(xlim, ci[0], ci[1], color='red', alpha=0.2)


def _add_boundaries(ax, boundaries):
    for b in boundaries:
        ax.axvline(b, linestyle='--', color='black', alpha=0.5)


# ── Public plot functions ─────────────────────────────────────────────────────

def plot_si_bgd_histogram(si_list, bgd_list, mean_si, mean_bgd, ci_si, ci_bgd,
                          random_si, random_bgd, savepath=None):
    """Two-panel histogram of SI and BGD with mean, 95% CI, and random reference lines."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    for ax, vals, mean_val, ci, rand_val, xlabel, color in [
        (ax1, si_list,  mean_si,  ci_si,  np.mean(random_si),
         "Stratification Index (SI)",      "steelblue"),
        (ax2, bgd_list, mean_bgd, ci_bgd, np.mean(random_bgd),
         "Between-Group Divergence (BGD)", "seagreen"),
    ]:
        sns.histplot(vals, kde=True, ax=ax, color=color)
        ax.axvline(mean_val, color='red',    linestyle='--',
                   label=f"Mean: {mean_val:.3f}")
        ax.axvline(ci[0],    color='orange', linestyle=':',
                   label=f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
        ax.axvline(ci[1],    color='orange', linestyle=':')
        ax.axvline(rand_val, color='purple', linestyle='-.',
                   label=f"Random: {rand_val:.3f}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.set_title(f"Distribution of {xlabel} Values")
        ax.legend()
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, format="pdf", bbox_inches="tight")
    plt.show()


def plot_metric_errorbars(x, x_labels, llm, metric, ylabel, title,
                          model_boundaries=(), human_baselines=(),
                          random=None, figsize=(12, 6), savepath=None):
    """
    Errorbar plot for one metric with multiple LLM conditions and reference baselines.

    llm              : list of (df_filtered, label, color)  — offsets auto-computed.
    human_baselines  : list of (mean, ci_tuple, label, color).
    random           : (values_array, ci_tuple) or None.
    """
    offsets = _auto_offsets(len(llm))
    xlim = _xlim(x)
    plt.figure(figsize=figsize)
    for (df, label, color), offset in zip(llm, offsets):
        means  = df[(metric, "mean")]
        lowers = df[(metric, "ci_lower")]
        uppers = df[(metric, "ci_upper")]
        plt.errorbar(x + offset, means, yerr=[means - lowers, uppers - means],
                     fmt='o', capsize=4, label=label, color=color)
    ax = plt.gca()
    _add_hbaselines(ax, human_baselines, xlim)
    _add_random(ax, random, xlim)
    _add_boundaries(ax, model_boundaries)
    plt.xticks(x, x_labels, rotation=45, ha='right')
    plt.ylabel(ylabel)
    plt.title(title)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=10, ncol=len(handles),
              loc="upper center", bbox_to_anchor=(0.5, -0.35),
              frameon=False, columnspacing=1.2, handletextpad=0.5)
    plt.subplots_adjust(bottom=0.28)
    if savepath:
        plt.savefig(savepath, format="pdf", bbox_inches="tight")
    plt.show()


def plot_si_bgd_errorbars(x, x_labels, llm,
                          model_boundaries=(),
                          si_human=(), bgd_human=(),
                          si_random=None, bgd_random=None,
                          title_prefix="",
                          savepath_si=None, savepath_bgd=None):
    """
    Plot SI and BGD errorbars for one or more LLM conditions.

    llm          : list of (df_filtered, label, color).
    si_human/bgd_human: list of (mean, ci_tuple, label, color).
    si_random/bgd_random: (values_array, ci_tuple) or None.
    """
    _t = lambda m: f"{title_prefix}: {m}" if title_prefix else m
    plot_metric_errorbars(
        x, x_labels, llm,
        "StratificationIndex", "Stratification Index (SI)",
        _t("Stratification Index"),
        model_boundaries, si_human, si_random,
        savepath=savepath_si,
    )
    plot_metric_errorbars(
        x, x_labels, llm,
        "BetweenGroupDivergence", "Between-Group Divergence (BGD)",
        _t("Between-Group Divergence"),
        model_boundaries, bgd_human, bgd_random,
        savepath=savepath_bgd,
    )


def plot_si_bgd_dual_axis_families(df_flat,
                                   bold_models=(),
                                   savepath=None, figsize=(17, 5)):
    """
    Dual-axis family-colored evolution plot: SI (circles, left axis) and BGD
    (squares, right axis), both colored by model family, with baselines.
    df_flat must have flattened columns (StratificationIndex_mean, etc.),
    Family, Prompting, and AxisLabel columns, with a 0-based integer index.
    """
    orange = "#E66101"

    families = list(df_flat["Family"].unique())
    palette = sns.color_palette("tab10", n_colors=len(families))
    color_map = dict(zip(families, palette))

    x = np.arange(len(df_flat))
    xlim = [-1, len(x)]
    offset = 0.15

    fig, ax1 = plt.subplots(figsize=figsize)

    # SI on left axis
    for i, row in df_flat.iterrows():
        color = color_map[row["Family"]]
        mean = row["StratificationIndex_mean"]
        err = [[mean - row["StratificationIndex_ci_lower"]],
               [row["StratificationIndex_ci_upper"] - mean]]
        ax1.errorbar(i - offset, mean, yerr=err, fmt='o', capsize=4,
                     color=color,
                     markeredgecolor='black',
                     markeredgewidth=0.5)

    ax1.set_ylabel("Stratification Index (SI)", fontsize=15, color='blue')
    ax1.tick_params(axis='y', labelcolor='blue', labelsize=14)
    ax1.set_yticks(np.arange(0.25, 1.76, 0.25))

    # BGD on right axis
    ax2 = ax1.twinx()
    for i, row in df_flat.iterrows():
        color = color_map[row["Family"]]
        mean = row["BetweenGroupDivergence_mean"]
        err = [[mean - row["BetweenGroupDivergence_ci_lower"]],
               [row["BetweenGroupDivergence_ci_upper"] - mean]]
        ax2.errorbar(i + offset, mean, yerr=err, fmt='s', capsize=4,
                     color=color,
                     markeredgecolor='black',
                     markeredgewidth=0.5)

    ax2.set_ylabel("Between-Group\nDivergence (BGD)", fontsize=15, color=orange)
    ax2.tick_params(axis='y', labelcolor=orange, labelsize=14)
    ax2.set_yticks(np.arange(0.2, 0.81, 0.1))

    ax1.grid(False)
    ax2.grid(False)
    for ax in (ax1, ax2):
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_visible(True)

    # x-axis
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_flat["AxisLabel"], rotation=40, ha='right',
                         fontsize=13, color="black")
    # nudge the tick labels a tad to the right
    _xshift = mpl.transforms.ScaledTranslation(8 / 72, 0, ax1.figure.dpi_scale_trans)
    for _lbl in ax1.get_xticklabels():
        _lbl.set_transform(_lbl.get_transform() + _xshift)
    if bold_models:
        for tick, (_, row) in zip(ax1.get_xticklabels(), df_flat.iterrows()):
            if row["Model"] in bold_models:
                tick.set_fontweight('bold')

    # vertical separators
    prev_family = df_flat.iloc[0]["Family"]
    prev_prompt = df_flat.iloc[0]["Prompting"]
    for i in range(1, len(df_flat)):
        curr_family = df_flat.iloc[i]["Family"]
        curr_prompt = df_flat.iloc[i]["Prompting"]
        if curr_family != prev_family:
            ax1.axvline(i - 0.5, color='black', linewidth=1.8, linestyle='dashed')
        elif curr_prompt != prev_prompt:
            ax1.axvline(i - 0.5, color='black', linewidth=0.8, linestyle='dashed')
        prev_family = curr_family
        prev_prompt = curr_prompt

    si_marker  = plt.Line2D([0], [0], marker='o', linestyle='', color='white',
                             markeredgecolor='black', markeredgewidth=0.5,
                             markersize=14)
    bgd_marker = plt.Line2D([0], [0], marker='s', linestyle='', color='white',
                             markeredgecolor='black', markeredgewidth=0.5,
                             markersize=14)
    ax1.legend([si_marker, bgd_marker], ['SI (LLM)', 'BGD (LLM)'],
               fontsize=14, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, -0.62),
               frameon=False, columnspacing=1.2, handletextpad=0.5)

    fig.subplots_adjust(bottom=0.35)
    if savepath:
        plt.savefig(savepath + ".pdf", format="pdf", bbox_inches="tight")
        plt.savefig(savepath + ".png", dpi=300,    bbox_inches="tight")
    plt.show()


def plot_si_bgd_dual_axis(x, x_labels, df_filtered,
                          mean_si, ci_si, random_si, random_si_ci,
                          mean_bgd, ci_bgd, random_bgd, random_bgd_ci,
                          model_boundaries=(),
                          thompson_si=None, thompson_bgd=None,
                          human_label="Human",
                          agent_label="LLM",
                          savepath=None):
    """
    Dual-axis plot: SI on the left y-axis (blue), BGD on the right (orange).
    If savepath is given, saves '<savepath>.pdf' and '<savepath>.png'.
    """
    orange = "#E66101"
    xlim   = _xlim(x)
    offset = 0.15
    fig, ax1 = plt.subplots(figsize=(17, 6))

    si_m  = df_filtered[("StratificationIndex",    "mean")]
    si_lo = df_filtered[("StratificationIndex",    "ci_lower")]
    si_hi = df_filtered[("StratificationIndex",    "ci_upper")]
    bgd_m  = df_filtered[("BetweenGroupDivergence", "mean")]
    bgd_lo = df_filtered[("BetweenGroupDivergence", "ci_lower")]
    bgd_hi = df_filtered[("BetweenGroupDivergence", "ci_upper")]

    ax1.errorbar(x - offset, si_m, yerr=[si_m - si_lo, si_hi - si_m],
                 fmt='o', capsize=5, color='blue', label=f"SI ({agent_label})")
    ax1.axhline(mean_si,           color='blue', linestyle='--', alpha=0.6, label=f"SI ({human_label})")
    ax1.fill_between(xlim, ci_si[0], ci_si[1], color='blue', alpha=0.1)
    ax1.axhline(np.mean(random_si), color='blue', linestyle=':', alpha=0.6, label="SI (Random)")
    ax1.fill_between(xlim, random_si_ci[0], random_si_ci[1], color='blue', alpha=0.05)
    if thompson_si is not None:
        ax1.axhline(thompson_si[0], color='blue', linestyle='-.', alpha=0.6, label="SI (Thompson)")
        ax1.fill_between(xlim, thompson_si[1][0], thompson_si[1][1], color='blue', alpha=0.1)
    ax1.set_ylabel("Stratification Index (SI)", fontsize=14, color='blue')
    ax1.tick_params(axis='y', labelcolor='blue', labelsize=13)

    ax2 = ax1.twinx()
    ax2.errorbar(x + offset, bgd_m, yerr=[bgd_m - bgd_lo, bgd_hi - bgd_m],
                 fmt='s', capsize=5, color=orange, label=f"BGD ({agent_label})")
    ax2.axhline(mean_bgd,           color=orange, linestyle='--', alpha=0.6, label=f"BGD ({human_label})")
    ax2.fill_between(xlim, ci_bgd[0], ci_bgd[1], color=orange, alpha=0.1)
    ax2.axhline(np.mean(random_bgd), color=orange, linestyle=':', alpha=0.6, label="BGD (Random)")
    ax2.fill_between(xlim, random_bgd_ci[0], random_bgd_ci[1], color=orange, alpha=0.05)
    if thompson_bgd is not None:
        ax2.axhline(thompson_bgd[0], color=orange, linestyle='-.', alpha=0.6, label="BGD (Thompson)")
        ax2.fill_between(xlim, thompson_bgd[1][0], thompson_bgd[1][1], color=orange, alpha=0.1)
    ax2.set_ylabel("Between-Group Divergence (BGD)", fontsize=14, color=orange)
    ax2.tick_params(axis='y', labelcolor=orange, labelsize=13)

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, rotation=40, ha='right', fontsize=13)
    _add_boundaries(ax1, model_boundaries)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    # Order the columns left-to-right as agent, Human, Thompson, Random.
    _col_order = [agent_label, "Human", "Thompson", "Random"]
    def _reorder(lines, labels):
        keyed = sorted(zip(lines, labels),
                       key=lambda hl: next((i for i, k in enumerate(_col_order)
                                            if k in hl[1]), len(_col_order)))
        return [h for h, _ in keyed], [l for _, l in keyed]
    lines1, labels1 = _reorder(lines1, labels1)
    lines2, labels2 = _reorder(lines2, labels2)
    # Matplotlib fills legends column-major, so interleave the SI and BGD
    # handles (SI_0, BGD_0, SI_1, BGD_1, ...) and set ncol to the per-metric
    # count. Each column then becomes (SI_k, BGD_k), giving one SI row on top
    # and one BGD row on the bottom instead of two side-by-side squares.
    all_lines, all_labels = [], []
    for h1, l1, h2, l2 in zip(lines1, labels1, lines2, labels2):
        all_lines  += [h1, h2]
        all_labels += [l1, l2]
    ax1.legend(all_lines, all_labels, fontsize=12, ncol=len(lines1),
               loc="upper center", bbox_to_anchor=(0.5, -0.35),
               frameon=False, columnspacing=1.2, handletextpad=0.5)
    fig.subplots_adjust(bottom=0.28)
    if savepath:
        plt.savefig(savepath + ".pdf", format="pdf", bbox_inches="tight")
        plt.savefig(savepath + ".png", dpi=300, bbox_inches="tight")
    plt.show()
