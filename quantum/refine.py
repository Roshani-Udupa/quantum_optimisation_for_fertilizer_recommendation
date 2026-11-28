import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from evaluation import evaluate, mcnemar, timed
from plots import baseline_plot, plots, resources_plot
from quantum.circuit import Architecture, VQC
from quantum.run import final_fit, fold_inputs
from shared import FINAL_SEEDS, LOCK, SEED, load, projection


OUT = Path(__file__).resolve().parent / "benchmark"
LABEL = "QAOA Adaptive VQC"
REFINED = "QAOA Adaptive VQC (refined)"
METRICS = ("macro_precision", "macro_recall", "macro_f1")


def validate(arch, classes, inputs, options):
    scores = []
    for A, a, B, b in inputs:
        model = VQC(arch, classes, SEED)
        model.fit(A, a, **options)
        scores.append(precision_recall_fscore_support(
            b, model.predict_proba(B).argmax(axis=1), average="macro", zero_division=0)[:3])
    return dict(zip(METRICS, np.mean(scores, axis=0).tolist()))


def main():
    result_path = OUT / "results.json"
    report = json.loads(result_path.read_text())
    classical = LOCK.parent
    base = report["models"][LABEL]
    arch = Architecture(**base["architecture"])
    baseline_settings = base["training"]
    X, y, names, train, test, cv, _ = load()
    handoff = json.loads((classical / "handoff.json").read_text())
    X = X.drop(columns=handoff["excluded_features"])
    reducer = report["projection"]
    inputs = fold_inputs(X.iloc[train], y[train], cv, reducer)

    options = [baseline_settings]
    for power, rate_ratio in ((.55, 1.), (.7, 1.), (.85, 1.), (1.15, 1.),
                              (.7, .7), (.85, .7), (1., .7)):
        options.append(dict(baseline_settings, weight_power=power, lr=baseline_settings["lr"] * rate_ratio))
    for power, rate_ratio, extra_epochs in ((1.05, .7, 0), (1.10, .7, 0), (1.15, .7, 0),
                                            (1., .7, 4), (1.10, .7, 4), (1.15, 1., 4)):
        options.append(dict(baseline_settings, weight_power=power, lr=baseline_settings["lr"] * rate_ratio,
                            epochs=baseline_settings["epochs"] + extra_epochs))
    previous = report.get("refinement", {})
    cached = {json.dumps(row["settings"], sort_keys=True): row for row in previous.get("validation", [])}
    records, elapsed = [], previous.get("search_seconds", 0.)
    for settings in options:
        key = json.dumps(settings, sort_keys=True)
        if key in cached:
            records.append(cached[key])
            continue
        scores, seconds = timed(validate, arch, len(names), inputs, settings)
        records.append(dict(settings=settings, **scores))
        elapsed += seconds
        print(settings, {k: round(v, 4) for k, v in scores.items()}, flush=True)
    eligible = [record for record in records[1:]
                if all(record[key] >= records[0][key] for key in METRICS)]
    selected = max(eligible, key=lambda item: item["macro_f1"], default=records[0])
    report["refinement"] = dict(validation=records, selected=selected, search_seconds=elapsed,
                                selection="Highest validation macro F1 among candidates matching or exceeding the original precision, recall and F1.")
    with np.load(OUT / "predictions.npz") as data:
        predictions = dict(data)
    with np.load(classical / "predictions.npz") as data:
        assert np.array_equal(predictions["y"], data["y"]) and np.array_equal(names, data["classes"])
        references = {name: data[name] for name in ("RF-Full", "RF-Matched")}
    assert np.array_equal(predictions["y"], y[test])
    for name, model in {**report["models"], **report["matched_rf_references"]}.items():
        assert abs(evaluate(y[test], predictions[name][0])["macro_f1"]
                   - model["first_seed"]["macro_f1"]) < 1e-10
    assert len(train) == report["training_rows"] == report["screening_rows"] == 8000
    assert len(test) == report["test_rows"] == 2000
    if selected is not records[0]:
        fit, proba, weights = final_fit(arch, selected["settings"], projection(X, reducer),
                                        X.iloc[train], y[train], X.iloc[test], y[test], len(names),
                                        base["search_seconds"] + elapsed)
        fit["max_qiskit_difference"] = base["max_qiskit_difference"]
        report["models"][REFINED] = fit
        for name, original in {**references, **predictions}.items():
            if original.ndim == 3 and name != REFINED:
                report["mcnemar"][f"{name} vs {REFINED}"] = mcnemar(y[test], original[0], proba[0])
        predictions[REFINED] = proba
        np.savez_compressed(OUT / "predictions.npz", **predictions)
        with np.load(OUT / "weights.npz") as data:
            parameters = dict(data)
        parameters.update({f"{REFINED}_{i}_{j}": value for i, seed_weights in enumerate(weights)
                           for j, value in enumerate(seed_weights)})
        np.savez_compressed(OUT / "weights.npz", **parameters)
    report["classical_baselines"] = json.loads((classical / "results.json").read_text())["models"]
    report.update(screening_folds=3, final_seeds=FINAL_SEEDS)
    models = report["models"]
    displayed = {name: model for name, model in models.items() if name != REFINED}
    plots(displayed, names, OUT / "evaluation.png")
    resources_plot(displayed, OUT / "resources.png")
    baseline_plot({**report["classical_baselines"], **models, **report["matched_rf_references"]},
                  names, OUT / "baselines.png")
    result_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
