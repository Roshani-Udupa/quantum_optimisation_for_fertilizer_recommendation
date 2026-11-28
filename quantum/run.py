import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from evaluation import mcnemar, summarize, timed
from plots import baseline_plot, plots, resources_plot
from shared import FINAL_SEEDS, LOCK, SEED, load, projection, subset
from quantum.circuit import Architecture, VQC, verify
from quantum.search import optimize_qaoa, resource_table

BASE = Path(__file__).resolve().parent
DEFAULT_LR = .03
DEFAULT_BATCH = 64


def macro(y, probabilities):
    return f1_score(y, probabilities.argmax(axis=1), average="macro", zero_division=0)


def fold_inputs(X, y, cv, reducer):
    prepared = []
    for a, b in cv:
        transformer = projection(X, reducer)
        A = transformer.fit_transform(X.iloc[a], y[a]).astype(np.float32)
        B = transformer.transform(X.iloc[b]).astype(np.float32)
        prepared.append((A, y[a], B, y[b]))
    return prepared


def architecture(trial, low, high):
    k = trial.suggest_int("k", low, high)
    entanglement = "linear" if k == 3 else trial.suggest_categorical(
        "entanglement", ["linear", "circular"])
    return Architecture(k, trial.suggest_int("layers", 1, 4),
                        trial.suggest_categorical("rotations", ["y", "yz", "xyz"]),
                        entanglement, trial.suggest_categorical("reupload", [False, True]),
                        trial.suggest_categorical("zz", [False, True]))


def cross_validate(arch, inputs, classes, epochs, settings, monitor=None):
    scores, accuracy, stopping = [], [], []
    for i, (A, a, B, b) in enumerate(inputs):
        model = VQC(arch, classes, SEED)
        callback = None if monitor is None else lambda epoch, score: monitor(i, epoch, score)
        stopping.append(model.fit(A, a, epochs=epochs, validation=(B, b),
                                  monitor=callback, **settings))
        proba = model.predict_proba(B)
        scores.append(macro(b, proba))
        accuracy.append(float(np.mean(proba.argmax(axis=1) == b)))
    return dict(architecture=asdict(arch), mean=float(np.mean(scores)),
                mean_accuracy=float(np.mean(accuracy)),
                se=float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
                epochs=max(1, int(np.median(stopping))), folds=scores)


def finished(study):
    return sum(t.state in {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED}
               for t in study.trials)


def screen(out, inputs, classes, handoff, trials, epochs, sampler_name="nsga2", namespace=""):
    lo, hi = handoff["k_min"], handoff["k_max"]
    costs = resource_table(lo, hi)
    samplers = {
        "nsga2": optuna.samplers.NSGAIISampler(seed=SEED,
                                                population_size=min(20, max(2, trials // 2))),
        "random": optuna.samplers.RandomSampler(seed=SEED),
        "tpe": optuna.samplers.TPESampler(seed=SEED),
    }
    multiobjective = sampler_name == "nsga2"
    study = optuna.create_study(study_name=namespace + sampler_name, sampler=samplers[sampler_name],
                                directions=["maximize", "minimize"] if multiobjective else ["maximize"],
                                storage=f"sqlite:///{(out / 'search.sqlite3').as_posix()}",
                                load_if_exists=True)
    if not study.trials:
        study.enqueue_trial(asdict(Architecture(handoff["k"], 2, "yz", "linear", False, False)))
        if out.name == "benchmark":
            for k in (handoff["k"], hi):
                study.enqueue_trial(asdict(Architecture(k, 1, "y", "linear", False, True)))
    settings = dict(lr=DEFAULT_LR, batch=DEFAULT_BATCH)

    def objective(trial):
        arch = architecture(trial, lo, hi)
        checkpoints = {}

        def monitor(fold, epoch, value):
            if epoch not in {5, 10}:
                return
            key = f"{fold}-{epoch}"
            checkpoints[key] = value
            rivals = [t.user_attrs["checkpoints"][key] for t in study.trials
                      if t.state == optuna.trial.TrialState.COMPLETE
                      and key in t.user_attrs.get("checkpoints", {})]
            if len(rivals) >= 5 and value < np.median(rivals):
                raise optuna.TrialPruned()

        result = cross_validate(arch, inputs, classes, epochs, settings, monitor)
        trial.set_user_attr("checkpoints", checkpoints)
        trial.set_user_attr("architecture", asdict(arch))
        trial.set_user_attr("validation_f1", result["mean"])
        if multiobjective:
            return result["mean"], costs[arch]
        return result["mean"] - .15 * costs[arch]

    study.optimize(objective, n_trials=max(0, trials - finished(study)))
    records = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    observations = {}
    for trial in records:
        arch = Architecture(**trial.user_attrs["architecture"])
        observations[arch] = trial.values[0] if multiobjective else trial.user_attrs["validation_f1"]
    top = sorted(study.best_trials, key=lambda t: -t.values[0])
    pareto = list(dict.fromkeys(Architecture(**t.user_attrs["architecture"]) for t in top))
    ranked = sorted(observations, key=lambda a: (-observations[a] if multiobjective else
                                                  .15 * costs[a] - observations[a], costs[a]))
    candidates = list(dict.fromkeys(pareto + ranked))
    time = sum(t.duration.total_seconds() for t in study.trials if t.duration is not None)
    return list(observations.items()), candidates, [
        dict(architecture=asdict(a), macro_f1=observations[a], cost=float(costs[a])) for a in pareto
    ], time


def confirm(shortlist, inputs, classes, epochs, costs, cache):
    if cache.exists():
        saved = json.loads(cache.read_text())
    else:
        saved = {}
    records = []
    seconds = 0.
    for arch in shortlist:
        key = json.dumps(asdict(arch), sort_keys=True)
        if key not in saved:
            row, duration = timed(cross_validate, arch, inputs, classes, epochs,
                                  dict(lr=DEFAULT_LR, batch=DEFAULT_BATCH))
            saved[key] = dict(row=row, seconds=duration)
            temporary = cache.with_suffix(".tmp")
            temporary.write_text(json.dumps(saved, indent=2))
            temporary.replace(cache)
        records.append(saved[key]["row"])
        seconds += saved[key]["seconds"]
    for row in records:
        row["cost"] = float(costs[Architecture(**row["architecture"])])
    best = max(records, key=lambda row: row["mean"])
    eligible = [r for r in records if r["mean"] >= best["mean"] - best["se"]]
    chosen = min(eligible, key=lambda row: (row["cost"], -row["mean"]))
    return chosen, records, seconds


def tune(name, out, arch, inputs, classes, trials, epochs):
    signature = sha256(json.dumps(asdict(arch), sort_keys=True).encode()).hexdigest()[:12]
    study = optuna.create_study(study_name=f"{name}-{signature}", direction="maximize",
                                sampler=optuna.samplers.TPESampler(
                                    seed=SEED, n_startup_trials=min(5, max(1, trials // 3))),
                                storage=f"sqlite:///{(out / 'search.sqlite3').as_posix()}",
                                load_if_exists=True)
    if not study.trials:
        study.enqueue_trial(dict(lr=DEFAULT_LR, batch=DEFAULT_BATCH))

    def objective(trial):
        options = dict(lr=trial.suggest_float("lr", .005, .3, log=True),
                       batch=trial.suggest_categorical("batch", [32, 64, 128]))
        row = cross_validate(arch, inputs, classes, epochs, options)
        trial.set_user_attr("epochs", row["epochs"])
        return row["mean"]

    study.optimize(objective, n_trials=max(0, trials - finished(study)))
    time = sum(t.duration.total_seconds() for t in study.trials if t.duration is not None)
    return dict(study.best_params, epochs=study.best_trial.user_attrs["epochs"]), time


def gradient_diagnostic(arch, x, y, classes):
    weight = (len(y) / (classes * np.bincount(y, minlength=classes))).astype(np.float32)
    rows = subset(y, min(64, len(y)))
    gradient = [VQC(arch, classes, SEED + i).gradients(x[rows], y[rows], weight)[0]
                for i in range(20)]
    variance = float(np.var(gradient, axis=0, ddof=1).mean())
    return dict(mean_variance=variance, below_reference=variance < 1e-4)


def final_fit(architecture, settings, prep, X, y, Xtest, ytest, classes, search_time):
    predictions, training, inference, weights = [], [], [], []
    for seed in FINAL_SEEDS:
        def fit():
            A = prep.fit_transform(X, y).astype(np.float32)
            model = VQC(architecture, classes, seed)
            model.fit(A, y, **settings)
            return model

        model, seconds = timed(fit)
        probabilities, latency = timed(
            lambda: model.predict_proba(prep.transform(Xtest).astype(np.float32)))
        predictions.append(probabilities)
        training.append(seconds)
        inference.append(latency)
        weights.append(model.parameters)
    output = summarize(ytest, predictions, training, inference, search_time)
    output.update(architecture=asdict(architecture), resources=architecture.resources,
                  head_parameters=int(weights[0][1].size + weights[0][2].size), training=settings)
    return output, np.array(predictions), weights


def run_ablations(report, out, Xq, yq, Xs, ys, cv, screen_folds, inputs, screen_inputs,
                  classes, handoff, screening_trials, screening_epochs, shortlist_size, tpe_trials, epochs):
    label = "QAOA Adaptive VQC"
    results = report["models"]
    confirmation = report["confirmation"]
    pick = Architecture(**results[label]["architecture"])
    lo, hi = handoff["k_min"], handoff["k_max"]
    costs = resource_table(lo, hi)
    options = {key: results[label]["training"][key] for key in ("lr", "batch")}
    alternatives = {}
    for axis, values in (("k", range(3, hi + 1)), ("layers", range(1, 5))):
        alternatives[axis] = {}
        for value in values:
            arch = replace(pick, **{axis: value})
            if arch.k == 3:
                arch = replace(arch, entanglement="linear")
            alternatives[axis][value] = cross_validate(arch, inputs, classes, epochs, options)
    alternatives["reducers"] = {}
    for name in ("PCA", "LDA", "PCA+LDA"):
        projected = fold_inputs(Xq, yq, cv, name)
        projected_screen = fold_inputs(Xs, ys, screen_folds, name)
        maximum = min(hi, projected[0][0].shape[1])
        setup = dict(handoff, k=min(handoff["k"], maximum), k_min=min(lo, maximum), k_max=maximum)
        reducer_space = resource_table(setup["k_min"], maximum)
        samples, _, _, duration = screen(out, projected_screen, classes, setup,
                                         screening_trials, screening_epochs, namespace=name + "-")
        (shortlist, search), search_seconds = timed(optimize_qaoa,
            samples, setup["k_min"], maximum, shortlist_size)
        best, records, confirmation_seconds = confirm(
            shortlist, projected, classes, epochs, reducer_space, out / f"{name}_confirmation.json")
        arch = Architecture(**best["architecture"])
        settings, tune_seconds = tune(f"{name}-ablation", out, arch, projected, classes,
                                      tpe_trials, epochs)
        budget = duration + search_seconds + confirmation_seconds + tune_seconds
        validated = cross_validate(arch, projected, classes, epochs,
                                   {key: settings[key] for key in ("lr", "batch")})
        alternatives["reducers"][name] = dict(confirmation=records, qaoa=search,
                                                training=settings, validated=validated,
                                                search_seconds=budget)
        print(f"{name} reducer ablation: CV macro F1 {validated['mean']:.4f}", flush=True)
    alternatives["search_samplers"] = {}
    alternatives["search_samplers"]["nsga2"] = confirmation["Classical search VQC"]
    for sampler in ("random", "tpe"):
        _, candidates, _, duration = screen(out, screen_inputs, classes, handoff,
                                             screening_trials, screening_epochs, sampler)
        best, records, seconds = confirm(candidates[:shortlist_size], inputs, classes, epochs,
                                         costs, out / "confirmation.json")
        alternatives["search_samplers"][sampler] = dict(
            best=best, records=records, search_seconds=duration + seconds)
    report["ablations"] = alternatives


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--benchmark", action="store_true")
    parser.add_argument("--ablations", action="store_true")
    args = parser.parse_args()
    out = BASE / "benchmark" if args.benchmark else BASE / "quick" if args.quick else BASE
    out.mkdir(exist_ok=True)
    screening_trials, screening_epochs, shortlist_size, tpe_trials, epochs = (
        (12, 6, 2, 3, 10) if args.quick else (120, 30, 8, 20, 60))
    if args.benchmark:
        screening_trials, screening_epochs, shortlist_size, tpe_trials, epochs = 16, 8, 3, 5, 18
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    classical = LOCK.parent
    handoff = json.loads((classical / "handoff.json").read_text())
    if args.quick or args.benchmark:
        handoff["k_max"] = min(handoff["k_max"], max(6, handoff["k"]))
    X, y, names, train, test, _, _ = load()
    X = X.drop(columns=handoff["excluded_features"])
    with np.load(classical / "quantum_rows.npz") as data:
        rows = data["rows"]
        valid = [data[key] for key in data.files if key.startswith("validation_")]
    if args.benchmark:
        if len(train) != 8000 or len(test) != 2000 or not np.array_equal(np.sort(rows), np.sort(train)):
            raise ValueError("The benchmark requires the entire locked 8,000-row train split and 2,000-row test split.")
    Xq, yq = X.iloc[rows], y[rows]
    cv = [(np.setdiff1d(np.arange(len(rows)), b), b) for b in valid]
    if args.quick:
        cv = cv[:5]
    classes = len(names)
    reducer = handoff["projection"]
    inputs = fold_inputs(Xq, yq, cv, reducer)
    Xs, ys = Xq, yq
    if not args.benchmark:
        screen_rows = subset(yq, min(400, len(rows)))
        Xs, ys = Xq.iloc[screen_rows], yq[screen_rows]
    screen_folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xs, ys))
    screen_inputs = fold_inputs(Xs, ys, screen_folds, reducer)
    report_path = out / "results.json"
    if args.ablations and report_path.exists():
        report = json.loads(report_path.read_text())
        if "ablations" not in report:
            run_ablations(report, out, Xq, yq, Xs, ys, cv, screen_folds, inputs, screen_inputs,
                      classes, handoff, screening_trials, screening_epochs, shortlist_size, tpe_trials, epochs)
            report_path.write_text(json.dumps(report, indent=2))
        return
    lo, hi = handoff["k_min"], handoff["k_max"]
    observed, classical_shortlist, pareto, screen_time = screen(
        out, screen_inputs, classes, handoff, screening_trials, screening_epochs)
    print(f"Screened {len(observed)} distinct trained architectures", flush=True)

    (qaoa_candidates, qaoa), qaoa_time = timed(optimize_qaoa, observed, lo, hi, shortlist_size)
    costs = resource_table(lo, hi)
    confirmation, search_times, chosen = {}, {}, {}
    for label, candidates in (
        ("Classical search VQC", classical_shortlist[:shortlist_size]),
        ("QAOA Adaptive VQC", qaoa_candidates),
    ):
        best, records, seconds = confirm(candidates, inputs, classes, epochs, costs,
                                         out / "confirmation.json")
        chosen[label] = Architecture(**best["architecture"])
        confirmation[label] = records
        search_times[label] = screen_time + seconds + (qaoa_time if label.startswith("QAOA") else 0)
        print(f"{label}: {chosen[label]}", flush=True)

    standard = Architecture(handoff["k"], 2, "yz", "linear", False, False)
    chosen = {"Standard VQC": standard, **chosen}
    prep = projection(Xq, reducer)
    prepared = prep.fit_transform(Xq, yq).astype(np.float32)
    results, probabilities, parameters, diagnostics = {}, {}, {}, {}
    for label, arch in chosen.items():
        agreement = verify(arch)
        if label == "Standard VQC":
            options = dict(lr=.1, batch=64)
            val, seconds = timed(cross_validate, arch, inputs, classes, epochs, options)
            settings = dict(options, epochs=val["epochs"])
        else:
            settings, tune_time = tune(label, out, arch, inputs, classes, tpe_trials, epochs)
            seconds = search_times[label] + tune_time
        result, scores, weights = final_fit(
            arch, settings, prep, Xq, yq, X.iloc[test], y[test], classes, seconds)
        result["max_qiskit_difference"] = agreement
        results[label], probabilities[label] = result, scores
        parameters[label] = weights
        print(f"{label}: test macro F1 {result['mean']['macro_f1']:.4f}", flush=True)
    for name, records in confirmation.items():
        diagnostics[name] = [dict(architecture=r["architecture"], **gradient_diagnostic(
            Architecture(**r["architecture"]), prepared, yq, classes)) for r in records]
    with np.load(classical / "predictions.npz") as data:
        assert np.array_equal(y[test], data["y"]) and np.array_equal(names, data["classes"])
        comparisons = {name: data[name][0] for name in ("RF-Full", "RF-Matched")}
    references = {}
    classical_results = json.loads((classical / "results.json").read_text())["models"]
    rf_params = classical_results["RF-Matched"]["parameters"]
    for k in sorted({a.k for a in chosen.values()} - {handoff["k"]}):
        label = f"RF-Matched k={k}"
        scores, fits, latency = [], [], []
        for seed in FINAL_SEEDS:
            def fit_reference():
                A = prep.fit_transform(Xq, yq)
                forest = RandomForestClassifier(**rf_params, random_state=seed, n_jobs=1)
                return forest.fit(A[:, :k], yq)

            rf, fit_seconds = timed(fit_reference)
            proba, infer_seconds = timed(lambda: rf.predict_proba(prep.transform(X.iloc[test])[:, :k]))
            fits.append(fit_seconds)
            latency.append(infer_seconds)
            scores.append(proba)
        references[label] = summarize(y[test], scores, fits, latency, 0)
        comparisons[label] = scores[0]
        probabilities[label] = np.array(scores)
    comparisons.update({name: proba[0] for name, proba in probabilities.items()})
    pairs = [(left, right) for i, left in enumerate(comparisons) for right in list(comparisons)[i + 1:]]
    tests = {f"{left} vs {right}": mcnemar(y[test], comparisons[left], comparisons[right])
             for left, right in pairs}
    report = dict(quick=args.quick, projection=reducer, qubit_range=[lo, hi], screening_trials=screening_trials, screening_epochs=screening_epochs,
                  training_rows=len(rows), test_rows=len(test), screening_rows=len(ys),
                  screening_folds=len(screen_folds), final_seeds=FINAL_SEEDS,
                  confirmation_folds=len(inputs), tpe_trials=tpe_trials, max_epochs=epochs,
                  qaoa=qaoa, screening_pareto=pareto, confirmation=confirmation,
                  gradients=diagnostics, models=results, classical_baselines=classical_results,
                  matched_rf_references=references, mcnemar=tests)
    if args.ablations:
        run_ablations(report, out, Xq, yq, Xs, ys, cv, screen_folds, inputs, screen_inputs,
                      classes, handoff, screening_trials, screening_epochs, shortlist_size, tpe_trials, epochs)
    report_path.write_text(json.dumps(report, indent=2))
    np.savez_compressed(out / "predictions.npz", y=y[test], classes=names, **probabilities)
    arrays = {f"{name}_{i}_{j}": value for name, weights in parameters.items()
              for i, seed_weights in enumerate(weights) for j, value in enumerate(seed_weights)}
    np.savez_compressed(out / "weights.npz", **arrays)
    plots(results, names, out / "evaluation.png")
    resources_plot(results, out / "resources.png")
    baseline_plot({**classical_results, **results, **references}, names, out / "baselines.png")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
