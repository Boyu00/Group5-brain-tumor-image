"""Publication-sized figures for the fixed-test report."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .explainability_metrics import CHECKPOINTS, CLASSES, GROUPS, QUARTILES, SUBGROUPS


COLORS = dict(A="#2166ac", B="#a23b25", C="#167867")
CLASS_NAMES = ("Meningioma", "Glioma", "Pituitary")


def figure(rows, columns, *, width=3.4, height=2.7):
    fig = Figure(figsize=(columns * width, rows * height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(rows, columns, squeeze=False)


def save_figure(fig, directory, name, title):
    fig.suptitle(title, fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=300, facecolor="white")
    fig.clear()


def _empty(ax, message="No evaluable data"):
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, color="#555555")


def _legend(ax):
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=7, frameon=False)


def learning_figures(directory, history, results, seeds, title):
    for stage, objective, groups, score, loss in (
        ("final", "classification", GROUPS, "val_macro_f1", "Cross-entropy"),
        ("stage1", "localization", ("B",), "val_mean_iou", "GIoU loss"),
        ("stage1", "classification", ("C",), "val_macro_f1", "Cross-entropy"),
    ):
        fig, axes = figure(len(seeds), 2)
        for seed, (loss_ax, score_ax) in zip(seeds, axes, strict=True):
            has_rows = False
            for group in groups:
                rows = history[(history.group == group) & (history.seed == seed) & (history.stage == stage)
                               & (history.objective == objective)].sort_values("stage_step")
                if rows.empty:
                    continue
                has_rows = True
                for column, style in (("train_loss", "-"), ("val_loss", "--")):
                    loss_ax.plot(rows.stage_step, rows[column], linestyle=style, marker=".",
                                 color=COLORS[group], label=f"{group} {column.split('_')[0]}")
                score_ax.plot(rows.stage_step, rows[score], marker=".", color=COLORS[group], label=group)
                if stage == "final":
                    best = results[(results.group == group) & (results.seed == seed) & (results.checkpoint == "best")
                                   & (results.subgroup == "overall") & (results.status == "ok")]
                    if not best.empty:
                        for ax in (loss_ax, score_ax):
                            ax.axvline(best.stage_step.iloc[0], linestyle=":", color=COLORS[group], alpha=0.75)
            for ax in (loss_ax, score_ax):
                ax.set(xlabel="Updates in stage", title=f"Seed {seed}")
                if not has_rows:
                    _empty(ax)
                _legend(ax)
            loss_ax.set_ylabel(loss)
            score_ax.set_ylabel("Validation mean IoU" if objective == "localization" else "Validation macro-F1")
            score_ax.set_ylim(0, 1.02)
        save_figure(fig, directory, f"learning_{stage}_{objective}", f"{title} · {stage} {objective}")


def classification_figures(directory, tables, seeds, title):
    curves = tables["curves"]
    metrics = tables["metrics"]
    for checkpoint in CHECKPOINTS:
        for subgroup in SUBGROUPS:
            for kind in ("pr", "roc"):
                fig, axes = figure(len(seeds), len(CLASSES))
                chosen = curves[(curves.checkpoint == checkpoint) & (curves.subgroup == subgroup) & (curves.curve == kind)]
                for seed, row in zip(seeds, axes, strict=True):
                    for label, ax in zip(CLASSES, row, strict=True):
                        pane = chosen[(chosen.seed == seed) & (chosen.class_id == label)]
                        scores = metrics[(metrics.checkpoint == checkpoint) & (metrics.subgroup == subgroup)
                                         & (metrics.seed == seed) & (metrics.class_id == label)]
                        _ranking_pane(ax, kind, pane, scores)
                        ax.set(title=f"{CLASS_NAMES[label]} · {seed}", xlim=(0, 1), ylim=(0, 1.03),
                               xlabel="Recall" if kind == "pr" else "False positive rate",
                               ylabel="Precision" if kind == "pr" else "True positive rate")
                save_figure(fig, directory, f"{kind}_{checkpoint}_{subgroup}", f"{title} · {kind.upper()} · {checkpoint} · {subgroup}")
        _confusion_figure(directory, tables["confusion"], seeds, title, checkpoint)
    _confidence_figure(directory, curves, tables["calibration_bins"], seeds, title)


def _ranking_pane(ax, kind, pane, scores):
    if pane.empty:
        _empty(ax, "Missing predictions or class")
        return
    metric = "ap" if kind == "pr" else "auroc"
    for group, rows in pane.groupby("group", sort=False):
        score = scores.loc[scores.group == group, metric].iloc[0]
        legend = f"{group} {metric.upper()} {score:.3f}"
        if kind == "pr":
            ax.step(rows.x.to_numpy()[::-1], rows.y.to_numpy()[::-1], where="pre", color=COLORS[group], label=legend)
        else:
            ax.plot(rows.x, rows.y, color=COLORS[group], label=legend)
    if kind == "pr":
        prevalence = scores.prevalence.dropna().iloc[0]
        ax.axhline(prevalence, ls=":", color="#555555", label=f"Prevalence {prevalence:.2f}")
    else:
        ax.plot((0, 1), (0, 1), ls=":", color="#555555")
    _legend(ax)


def _confusion_figure(directory, matrices, seeds, title, checkpoint):
    fig, axes = figure(len(seeds), len(GROUPS), width=3.0, height=2.75)
    selected = matrices[(matrices.checkpoint == checkpoint) & (matrices.subgroup == "overall")]
    for seed, row in zip(seeds, axes, strict=True):
        for group, ax in zip(GROUPS, row, strict=True):
            pane = selected[(selected.group == group) & (selected.seed == seed)].sort_values(["actual", "predicted"])
            ax.set(title=f"{group} · {seed}", xlabel="Predicted", ylabel="True",
                   xticks=CLASSES, yticks=CLASSES, xlim=(-0.5, 2.5), ylim=(2.5, -0.5))
            ax.set_xticklabels(CLASS_NAMES, rotation=18, ha="right", fontsize=7)
            ax.set_yticklabels(CLASS_NAMES, fontsize=7)
            if pane.empty:
                _empty(ax)
                continue
            fractions = pane.row_fraction.to_numpy(dtype=float).reshape(3, 3)
            ax.imshow(np.ma.masked_invalid(fractions), vmin=0, vmax=1, cmap="Blues")
            for entry in pane.itertuples(index=False):
                if np.isfinite(entry.row_fraction):
                    text = f"{entry.count}\n{entry.row_fraction:.0%}"
                    color = "white" if entry.row_fraction >= 0.55 else "#151515"
                else:
                    text, color = f"{entry.count}\n—", "#555555"
                ax.text(entry.predicted, entry.actual, text, ha="center", va="center", color=color, fontsize=8)
    save_figure(fig, directory, f"confusion_{checkpoint}", f"{title} · {checkpoint} · overall · count and row proportion")


def _confidence_figure(directory, curves, bins, seeds, title):
    risk = curves[(curves.curve == "risk_coverage") & (curves.checkpoint == "best") & (curves.subgroup == "overall")]
    bins = bins[(bins.checkpoint == "best") & (bins.subgroup == "overall") & (bins["count"] > 0)]
    fig, axes = figure(len(seeds), 2)
    for seed, (cal_ax, risk_ax) in zip(seeds, axes, strict=True):
        coverage_rows = risk[risk.seed == seed]
        calibration_rows = bins[bins.seed == seed]
        cal_ax.plot((0, 1), (0, 1), ls=":", color="#555555")
        for group, panel in calibration_rows.groupby("group", sort=False):
            cal_ax.plot(panel.confidence, panel.accuracy, color=COLORS[group], label=group, marker=".")
            for row in panel.itertuples(index=False):
                cal_ax.annotate(str(row.count), (row.confidence, row.accuracy), xytext=(2, 3),
                                textcoords="offset points", fontsize=6, color=COLORS[group])
        for group, panel in coverage_rows.groupby("group", sort=False):
            risk_ax.step(np.r_[0, panel.x], np.r_[panel.y.iloc[0], panel.y], where="pre", color=COLORS[group], label=group)
        cal_ax.set(xlabel="Mean confidence", ylabel="Observed accuracy")
        risk_ax.set(xlabel="Coverage", ylabel="Error among retained slices")
        for ax, panel in ((cal_ax, calibration_rows), (risk_ax, coverage_rows)):
            ax.set(title=f"Seed {seed}", xlim=(0, 1), ylim=(0, 1.02))
            if panel.empty:
                _empty(ax)
            _legend(ax)
    save_figure(fig, directory, "confidence", f"{title} · best · calibration and risk–coverage")


def paired_figures(directory, pairs, title, cuts):
    complete = pairs[(pairs.level == "three_seed") & (pairs.checkpoint == "best")]
    fig, axes = figure(1, 2)
    names = (*SUBGROUPS, "small_minus_non_small")
    for comparison, ax in zip(("B-A", "B-C"), axes[0], strict=True):
        pane = complete[complete.comparison == comparison].set_index("subgroup")
        ax.axvline(0, color="#777777", ls=":")
        for index, name in enumerate(names):
            row = pane.loc[name]
            if row.status != "ok":
                ax.text(0.04, index, f"{row.available_seeds}/{row.expected_seeds} seeds", transform=ax.get_yaxis_transform())
                continue
            lo, hi = row.get("ci_low"), row.get("ci_high")
            if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
                ax.hlines(index, lo, hi, color=COLORS["B"])
            ax.plot(row["mean"], index, "o", color=COLORS["B"])
        ax.set(title=comparison, xlabel="Macro-F1 difference", yticks=range(len(names)),
               yticklabels=[name.replace("_", " ") for name in names], ylim=(len(names) - 0.5, -0.5))
    save_figure(fig, directory, "paired_macro_f1", f"{title} · best · paired differences and 95% patient bootstrap intervals")
    if cuts is not None:
        fig, axes = figure(1, 1, width=5.0)
        ax = axes[0, 0]
        pane = complete[(complete.comparison == "B-C") & complete.subgroup.isin(QUARTILES)].set_index("subgroup")
        ax.axhline(0, color="#777777", ls=":")
        for index, name in enumerate(QUARTILES):
            row = pane.loc[name]
            if row.status == "ok":
                ax.errorbar(index, row["mean"], yerr=row.sample_sd, fmt="o", color=COLORS["B"], capsize=4)
            else:
                ax.annotate(f"{row.available_seeds}/{row.expected_seeds} seeds", (index, 0), xytext=(0, 5),
                            textcoords="offset points", ha="center", fontsize=7)
        ax.set(xticks=range(len(QUARTILES)), xticklabels=QUARTILES, xlabel="Training-set box-area quartiles",
               ylabel="B−C macro-F1 (mean ± seed SD)")
        save_figure(fig, directory, "quartile_effect", f"{title} · best · lesion size")
