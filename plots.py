import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import pandas as pd
import seaborn as sns
import numpy as np


def plots(results, names, destination):
    sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
    labels = {"accuracy": "Accuracy", "macro_precision": "Precision", "macro_recall": "Recall",
              "macro_f1": "F1"}
    rows = [{"Model": name, "Metric": label, "Score": score["mean"][key]}
            for name, score in results.items() for key, label in labels.items()]
    frame = pd.DataFrame(rows)
    columns = min(len(results), 3)
    row_count = (len(results) + columns - 1) // columns
    fig = plt.figure(figsize=(13, 4 + 3.8 * row_count), layout="constrained")
    grid = fig.add_gridspec(1 + row_count, columns, height_ratios=[1.0] + [1.15] * row_count)
    ax = fig.add_subplot(grid[0, :])
    sns.barplot(frame, x="Score", y="Metric", hue="Model", ax=ax)
    ax.set(xlim=(0, 1), xlabel="Mean test score across seeds", ylabel="")
    sns.move_legend(ax, "lower right", title=None)
    for index, (name, score) in enumerate(results.items()):
        matrix = np.asarray(score["first_seed"]["confusion_matrix"])
        norm = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax = fig.add_subplot(grid[1 + index // columns, index % columns])
        sns.heatmap(norm, vmin=0, vmax=1, annot=True, fmt=".0%", cmap="Blues",
                    cbar=False, xticklabels=names, yticklabels=names, ax=ax)
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
        ax.tick_params(axis="x", rotation=40)
        ax.tick_params(axis="y", rotation=0)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def resources_plot(results, destination):
    labels = {
        "depth": ("Transpiled depth", "Circuit layers"),
        "gate_count": ("Transpiled gate count", "Gates"),
        "fit_seconds": ("Final fit", "Seconds"),
        "inference_ms_per_sample": ("Inference latency", "Milliseconds per sample"),
    }
    sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), layout="constrained")
    for (key, (title, unit)), ax in zip(labels.items(), axes.flat):
        values = [score["resources"][key] if key in score["resources"] else score[key]
                  for score in results.values()]
        frame = pd.DataFrame({"Model": list(results), "Value": values})
        sns.barplot(frame, x="Value", y="Model", hue="Model", legend=False, ax=ax)
        ax.set(title=title, xlabel=unit, ylabel="")
        for series in ax.containers:
            ax.bar_label(series, fmt="%.3g", padding=4)
        ax.margins(x=.2)
    fig.savefig(destination, dpi=160)
    plt.close(fig)

def baseline_plot(results, names, destination):
    sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
    models = list(results)
    point = pd.DataFrame({
        "Model": models,
        "Latency": [score["inference_ms_per_sample"] for score in results.values()],
        "Macro F1": [score["mean"]["macro_f1"] for score in results.values()],
    })
    fig, (first, second) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.65]}, layout="constrained"
    )
    palette = sns.color_palette("colorblind", len(models))
    sns.scatterplot(point, x="Latency", y="Macro F1", hue="Model", palette=palette,
                    s=90, ax=first)
    first.errorbar(point["Latency"], point["Macro F1"],
                   yerr=[score["std"]["macro_f1"] for score in results.values()],
                   fmt="none", ecolor="0.35", capsize=3, zorder=0)
    first.set(xscale="log", xlabel="Inference milliseconds per sample",
              ylabel="Macro F1 (mean and SD)", title="Macro F1 and inference latency")
    first.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    first.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    first.xaxis.set_minor_formatter(NullFormatter())
    sns.move_legend(first, "lower center", bbox_to_anchor=(.5, -.47),
                    title=None, ncols=2, frameon=False)
    matrix = pd.DataFrame([score["mean"]["per_class_f1"] for score in results.values()],
                          index=models, columns=names)
    sns.heatmap(matrix, cmap="Blues", vmin=0, vmax=1, fmt=".2f", annot=True,
                cbar_kws={"label": "F1"}, ax=second)
    second.set(title="Mean F1 by fertilizer class")
    second.set_xticklabels(second.get_xticklabels(), rotation=38, ha="right")
    second.tick_params(axis="y", rotation=0)
    fig.savefig(destination, dpi=160)
    plt.close(fig)
