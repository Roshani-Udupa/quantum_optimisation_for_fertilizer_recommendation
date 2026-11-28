import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from evaluation import mcnemar, summarize, timed
from plots import plots
from shared import FINAL_SEEDS, SEED, folds, load, preprocess, projection, subset

OUT = Path(__file__).resolve().parent
SVM_GRID = list(product((1, 10), ("scale", "auto")))


def macro(y, pred):
    return f1_score(y, pred, average="macro", zero_division=0)


def fold_inputs(X, y, cv, transformer):
    return [(transformer.fit_transform(X.iloc[a], y[a]), y[a],
             transformer.transform(X.iloc[b]), y[b]) for a, b in cv]


def audit(X, y, cv):
    basic = []
    feature_scores = {column: [] for column in X}
    for a, b in cv:
        train, valid, prep = X.iloc[a], X.iloc[b], preprocess(X)
        A, B = prep.fit_transform(train, y[a]), prep.transform(valid)
        forest = RandomForestClassifier(random_state=SEED).fit(A, y[a])
        basic.append(macro(y[b], forest.predict(B)))
        nums = list(prep.transformers_[0][2])
        groups = {name: [i] for i, name in enumerate(nums)}
        offset = len(nums)
        encoder = prep.named_transformers_["category"].steps[-1][1]
        for name, values in zip(prep.transformers_[1][2], encoder.categories_):
            groups[name] = list(range(offset, offset + len(values)))
            offset += len(values)
        for name, cols in groups.items():
            tree = DecisionTreeClassifier(max_depth=5, random_state=SEED)
            tree.fit(A[:, cols], y[a])
            feature_scores[name].append(balanced_accuracy_score(y[b], tree.predict(B[:, cols])))
    return float(np.mean(basic)), {name: float(np.mean(scores)) for name, scores in feature_scores.items()}


def svm_scores(inputs, k, settings, size=None):
    C, gamma = settings
    scores = []
    for A, y, B, valid in inputs:
        row = subset(y, size) if size else slice(None)
        model = SVC(C=C, gamma=gamma, class_weight="balanced", cache_size=256)
        model.fit(A[row, :k], y[row])
        scores.append(macro(valid, model.predict(B[:, :k])))
    return scores


def select(X, y, cv):
    checkpoint = OUT / "reducer_cv.json"
    candidates = ({name: {int(k): row for k, row in values.items()}
                   for name, values in json.loads(checkpoint.read_text()).items()}
                  if checkpoint.exists() else {})
    for name in ("PCA", "LDA", "PCA+LDA"):
        if name in candidates:
            continue
        inputs = fold_inputs(X, y, cv[:5], projection(X, name))
        candidates[name] = {}
        settings = [(k, setting) for k in (3, 4, 5, 6, 8)
                    if k <= inputs[0][0].shape[1] for setting in SVM_GRID]
        with ThreadPoolExecutor(max_workers=4) as pool:
            all_scores = list(pool.map(lambda pair: svm_scores(inputs, *pair), settings))
        for k in dict.fromkeys(k for k, _ in settings):
            best = max(((scores, setting) for (count, setting), scores in zip(settings, all_scores)
                        if count == k), key=lambda item: np.mean(item[0]))
            candidates[name][k] = dict(mean=float(np.mean(best[0])),
                                       se=float(np.std(best[0], ddof=1) / np.sqrt(len(best[0]))),
                                       settings=best[1])
        temporary = checkpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps(candidates, indent=2))
        temporary.replace(checkpoint)
        print(f"Completed reducer comparison for {name}", flush=True)
    reducer = max(candidates, key=lambda name: candidates[name][6]["mean"])
    scores = candidates[reducer]
    best = max(scores.values(), key=lambda row: row["mean"])
    k = min(k for k, row in scores.items() if row["mean"] >= best["mean"] - best["se"])
    inputs = fold_inputs(X, y, cv[:5], projection(X, reducer))
    full = len(y)
    sizes = {n: float(np.mean(svm_scores(inputs, k, scores[k]["settings"], n)))
             for n in (300, 600, 1200, full)}
    n = min(n for n, score in sizes.items() if score >= .99 * sizes[full])
    fitted = projection(X, reducer).fit(X, y)
    if reducer == "PCA":
        detail = dict(explained_variance_ratio=fitted.steps[1][1].explained_variance_ratio_[:k].tolist())
    else:
        detail = dict(component_class_separation=class_separation(fitted.transform(X)[:, :k], y))
    return dict(reducer=reducer, projection="LDA+PCA" if reducer == "LDA" else reducer,
                k=k, n_q=n, k_min=max(3, k - 2), k_max=8,
                reducer_cv=candidates, subset_cv=sizes, **detail)


def class_separation(components, y):
    total = np.var(components, axis=0)
    means = [(components[y == label].mean(axis=0), int((y == label).sum()))
             for label in np.unique(y)]
    center = components.mean(axis=0)
    between = sum(count * (mean - center) ** 2 for mean, count in means) / len(y)
    return np.divide(between, total, out=np.zeros_like(total), where=total > 0).tolist()


def parameters(trial):
    p = {}
    p["n_estimators"] = trial.suggest_int("n_estimators", 100, 800, step=50)
    p["max_depth"] = (None if trial.suggest_categorical("unlimited_depth", [False, True])
                      else trial.suggest_int("max_depth", 3, 30))
    p["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 20)
    p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 10)
    kind = trial.suggest_categorical("features_kind", ["sqrt", "log2", "fraction"])
    p["max_features"] = trial.suggest_float("feature_fraction", .3, 1.) if kind == "fraction" else kind
    p["criterion"] = trial.suggest_categorical("criterion", ["gini", "entropy"])
    p["bootstrap"] = trial.suggest_categorical("bootstrap", [True, False])
    p["max_samples"] = trial.suggest_float("max_samples", .5, 1.) if p["bootstrap"] else None
    p["class_weight"] = trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"])
    return p


def forest_search(name, X, y, cv, reducer, k, trials, search_jobs, storage):
    transformer = projection(X, reducer) if k else preprocess(X)
    inputs = fold_inputs(X, y, cv, transformer)
    study = optuna.create_study(study_name=name, storage=storage,
                                load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=5),
                                pruner=optuna.pruners.MedianPruner(
                                    n_startup_trials=3 if trials < 100 else 5,
                                    n_warmup_steps=1 if trials < 100 else 2))

    def objective(trial):
        p = parameters(trial)
        scores = []
        for step, (A, a, B, b) in enumerate(inputs):
            model = RandomForestClassifier(**p, random_state=SEED, n_jobs=search_jobs)
            model.fit(A[:, :k], a)
            scores.append(macro(b, model.predict(B[:, :k])))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    counted = {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED}
    finished = sum(t.state in counted for t in study.trials)

    def progress(study, trial):
        completed = sum(t.state in counted for t in study.trials)
        if completed in {1, trials} or completed % 3 == 0:
            print(f"{name}: {completed}/{trials} trials finished", flush=True)

    study.optimize(objective, n_trials=max(0, trials - finished), callbacks=[progress])
    records = [t for t in study.trials if t.state in counted]
    search_time = sum(t.duration.total_seconds() for t in records if t.duration is not None)
    p = parameters(optuna.trial.FixedTrial(study.best_params))
    return p, study.best_value, len(records), search_time


def forest_fit(X, y, Xtest, ytest, cv, reducer, k, search_jobs, tuning):
    p, score, trial_count, search_time = tuning
    transformer = projection(X, reducer) if k else preprocess(X)
    importance = []
    for a, b in cv:
        prep = projection(X, reducer) if k else preprocess(X)
        A, B = prep.fit_transform(X.iloc[a], y[a]), prep.transform(X.iloc[b])
        model = RandomForestClassifier(**p, random_state=SEED, n_jobs=search_jobs).fit(A[:, :k], y[a])
        if k:
            value = permutation_importance(model, B[:, :k], y[b], scoring="f1_macro",
                                           n_repeats=3, random_state=SEED).importances_mean
        else:
            value = permutation_importance(make_pipeline(prep, model), X.iloc[b], y[b],
                                           scoring="f1_macro", n_repeats=3,
                                           random_state=SEED).importances_mean
        importance.append(value)
    predictions, fit_times, inference = [], [], []
    for seed in FINAL_SEEDS:
        start = perf_counter()
        A = transformer.fit_transform(X, y)
        model = RandomForestClassifier(**p, random_state=seed, n_jobs=1).fit(A[:, :k], y)
        fit_times.append(perf_counter() - start)
        proba, elapsed = timed(lambda: model.predict_proba(transformer.transform(Xtest)[:, :k]))
        inference.append(elapsed)
        predictions.append(proba)
    output = summarize(ytest, predictions, fit_times, inference, search_time)
    labels = [f"Component {i+1}" for i in range(k)] if k else list(X.columns)
    output.update(parameters=p, cv_macro_f1=score, trials=trial_count,
                  permutation_importance=dict(zip(labels, np.mean(importance, axis=0))))
    return output, np.array(predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--search-jobs", type=int, default=4)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y, names, train, test, cv, removed = load()
    Xtrain, ytrain = X.iloc[train], y[train]
    baseline, single = audit(Xtrain, ytrain, cv[:5])
    flagged = [name for name, score in single.items() if score >= .995]
    if flagged:
        X = X.drop(columns=flagged)
        Xtrain = X.iloc[train]
        baseline, _ = audit(Xtrain, ytrain, cv[:5])
    audit_result = dict(rows=len(y), removed_rows=removed, missing_cells=int(X.isna().sum().sum()),
                        class_counts=dict(zip(names, np.bincount(y).tolist())),
                        single_feature_balanced_accuracy=single, excluded_features=flagged,
                        untuned_rf_cv_macro_f1=baseline, near_ceiling=baseline >= .995)
    print(f"Audit RF CV macro F1: {baseline:.4f}; excluded features: {flagged}", flush=True)
    handoff_path = OUT / "handoff.json"
    if handoff_path.exists():
        handoff = json.loads(handoff_path.read_text())
    else:
        handoff = select(Xtrain, ytrain, cv)
        handoff.update(seed=SEED, final_seeds=FINAL_SEEDS, test_fraction=.2,
                       folds=5, repeats=2, angle_range=[0, np.pi],
                       classes=names.tolist(), excluded_features=flagged)
        handoff_path.write_text(json.dumps(handoff, indent=2))
    rows = subset(ytrain, handoff["n_q"])
    subset_cv = folds(ytrain[rows])
    np.savez_compressed(OUT / "quantum_rows.npz", rows=train[rows],
                        **{f"validation_{i}": b for i, (_, b) in enumerate(subset_cv)})
    print(f"Selected {handoff['reducer']}, k={handoff['k']}, n_q={len(rows)}", flush=True)
    variants = (
        ("RF-Full", np.arange(len(train)), cv, None),
        ("RF-Matched", rows, subset_cv, handoff["k"]),
    )
    reducer = handoff["reducer"]
    url = f"sqlite:///{(OUT / 'search.sqlite3').as_posix()}"
    storage = optuna.storages.RDBStorage(url.replace("{", "{{").replace("}", "}}"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        studies = {name: pool.submit(forest_search, name, Xtrain.iloc[row], ytrain[row],
                                    inner, reducer, k, args.trials, args.search_jobs, storage)
                   for name, row, inner, k in variants}
        tuning = {name: future.result() for name, future in studies.items()}
    results, predictions = {}, {}
    for name, row, inner, k in variants:
        results[name], predictions[name] = forest_fit(
            Xtrain.iloc[row], ytrain[row], X.iloc[test], y[test],
            inner, reducer, k, args.search_jobs, tuning[name])
        print(f"{name}: {results[name]['mean']['macro_f1']:.4f} test macro F1", flush=True)
    comparison = mcnemar(y[test], predictions["RF-Full"][0], predictions["RF-Matched"][0])
    (OUT / "results.json").write_text(json.dumps(
        dict(audit=audit_result, models=results, mcnemar=comparison), indent=2))
    np.savez_compressed(OUT / "predictions.npz", y=y[test], classes=names, **predictions)
    plots(results, names, OUT / "evaluation.png")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
