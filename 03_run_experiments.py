"""Stage 3: train LR and RF with spatial block CV and rank the factors.

Usage:
  python 03_run_experiments.py --data data/processed/dataset_main.csv --tag main
  python 03_run_experiments.py --data data/processed/dataset_alt.csv  --tag alt     # robustness
Options: --tune (nested spatial tuning), --vif 5, --n-blocks 20, --folds 5, --no-shap
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C

warnings.filterwarnings("ignore", category=UserWarning)
try:
    import shap
except Exception:
    shap = None

MODELS = ["LR", "RF"]


# ----------------------------------------------------------------- data + screening
def load_dataset(path):
    df = pd.read_csv(path)
    feats = [c for g in C.FEATURE_GROUPS.values() for c in g if c in df.columns]
    df = df.dropna(subset=feats + ["label"]).reset_index(drop=True)
    feats = [c for c in feats if df[c].std() > 0]  # drop constant columns
    return df, feats


def vif_table(X):
    rows = []
    for c in X.columns:
        others = X.drop(columns=c)
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        rows.append((c, np.inf if r2 > 0.999999 else 1.0 / (1.0 - r2)))
    return pd.DataFrame(rows, columns=["feature", "vif"])


def screen_vif(X, thresh):
    dropped = []
    first = vif_table(X)
    while X.shape[1] > 2:
        t = vif_table(X)
        worst = t.sort_values("vif", ascending=False).iloc[0]
        if worst["vif"] <= thresh:
            break
        dropped.append((worst["feature"], float(worst["vif"])))
        X = X.drop(columns=worst["feature"])

        feature = worst["feature"]
        vif_value = float(worst["vif"])

        print(f"Dropping feature: {feature} (VIF = {vif_value:.2f})")

    return list(X.columns), dropped, first


# ----------------------------------------------------------------- models
def build_model(name, seed):
    if name == "LR":
        est = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed))
        grid = {"logisticregression__C": [0.01, 0.1, 1, 10]}
    else:
        est = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                     n_jobs=-1, random_state=seed)
        grid = {"min_samples_leaf": [3, 10, 25], "max_depth": [None, 8, 16]}
    return est, grid


def fit_model(name, Xtr, ytr, gtr, seed, tune):
    est, grid = build_model(name, seed)
    if tune:
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=GroupKFold(n_splits=3))
        gs.fit(Xtr, ytr, groups=gtr)
        return gs.best_estimator_
    return est.fit(Xtr, ytr)


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return dict(auc=roc_auc_score(y, prob), accuracy=accuracy_score(y, pred),
                f1=f1_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), kappa=cohen_kappa_score(y, pred))


# ----------------------------------------------------------------- importance helpers
def perm_importance(model, Xte, yte, cols, groups_map, n_rep, seed):
    r = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=n_rep, random_state=seed)
    ind = dict(zip(cols, r.importances_mean))
    rng = np.random.default_rng(seed)
    base = roc_auc_score(yte, model.predict_proba(Xte)[:, 1])
    grp = {}
    for g, gc in groups_map.items():
        idx = [cols.index(c) for c in gc]
        drops = []
        for _ in range(n_rep):
            Xp = Xte.copy()
            Xp[:, idx] = Xte[rng.permutation(len(Xte))][:, idx]  # shuffle the group jointly
            drops.append(base - roc_auc_score(yte, model.predict_proba(Xp)[:, 1]))
        grp[g] = float(np.mean(drops))
    return ind, grp


def contributions(name, model, Xte, seed, use_shap):
    """Per-row signed contributions (n x p). LR: coef * standardized x (equals linear SHAP).
    RF: TreeSHAP if the shap package is installed, else None."""
    if name == "LR":
        sc, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
        return sc.transform(Xte) * lr.coef_[0]
    if shap is None or not use_shap:
        return None
    rng = np.random.default_rng(seed)
    sub = Xte[rng.choice(len(Xte), size=min(len(Xte), 500), replace=False)]
    sv = shap.TreeExplainer(model).shap_values(sub)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    return np.asarray(sv)


def univariate_auc(name, j, Xtr, ytr, Xte, yte, seed):
    if name == "LR":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    else:
        m = RandomForestClassifier(n_estimators=100, min_samples_leaf=10, n_jobs=-1, random_state=seed)
    m.fit(Xtr[:, [j]], ytr)
    return roc_auc_score(yte, m.predict_proba(Xte[:, [j]])[:, 1])


def cv_auc(name, X, y, splits, seed):
    """Untuned AUC per fold; used for the random-vs-spatial comparison."""
    aucs = []
    for tr, te in splits:
        if len(np.unique(y[te])) < 2:
            continue
        m = fit_model(name, X[tr], y[tr], None, seed, tune=False)
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return aucs


# ----------------------------------------------------------------- aggregation
def summarize_importance(long):
    long = long.copy()
    long["rank"] = long.groupby(["method", "level", "model", "fold"])["value"].rank(ascending=False)
    s = long.groupby(["method", "level", "model", "name"]).agg(
        mean_value=("value", "mean"), sd_value=("value", "std"),
        mean_rank=("rank", "mean"), sd_rank=("rank", "std")).reset_index()
    return long, s


def agreement(long, summ):
    rows = []
    for (method, level), sub in summ.groupby(["method", "level"]):
        w = sub.pivot(index="name", columns="model", values="mean_value")
        if not set(MODELS) <= set(w.columns) or len(w) < 3:
            continue
        rho, p = spearmanr(w["LR"], w["RF"])
        tau, _ = kendalltau(w["LR"], w["RF"])
        k = min(3, len(w))
        top = {m: set(w[m].nlargest(k).index) for m in MODELS}
        per_fold = []
        lf = long[(long.method == method) & (long.level == level)]
        for _, fsub in lf.groupby("fold"):
            fw = fsub.pivot(index="name", columns="model", values="value")
            if set(MODELS) <= set(fw.columns) and len(fw) >= 3:
                per_fold.append(spearmanr(fw["LR"], fw["RF"])[0])
        rows.append(dict(method=method, level=level, n_items=len(w), spearman_rho=rho, spearman_p=p,
                         kendall_tau=tau, top_k=k, top_k_overlap=len(top["LR"] & top["RF"]),
                         per_fold_rho_mean=np.nanmean(per_fold) if per_fold else np.nan,
                         per_fold_rho_sd=np.nanstd(per_fold) if per_fold else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- main
def main(a):
    out = C.RESULTS / a.tag
    out.mkdir(parents=True, exist_ok=True)
    df, feats = load_dataset(a.data)
    print(f"Loaded {len(df)} rows ({int(df.label.sum())} landslide / {int((1 - df.label).sum())} non-landslide), "
          f"{len(feats)} candidate features")

    # 1. collinearity screening
    kept, dropped, vif0 = screen_vif(df[feats], a.vif)
    vif0.to_csv(out / "vif_initial.csv", index=False)
    if dropped:
        print("Dropped for VIF >", a.vif, ":", [(f, round(v, 1)) for f, v in dropped])
    feats = kept
    X, y = df[feats].values.astype(float), df["label"].values
    groups_map = {g: [c for c in cols if c in feats] for g, cols in C.FEATURE_GROUPS.items()}
    groups_map = {g: v for g, v in groups_map.items() if v}

    # 2. spatial blocks
    xy = df[["x", "y"]].values
    blocks = KMeans(n_clusters=a.n_blocks, n_init=10, random_state=a.seed).fit_predict(xy)
    gkf = GroupKFold(n_splits=a.folds)
    spatial_splits = list(gkf.split(X, y, blocks))

    # 3. random vs spatial CV (untuned, same models) -> optimism gap
    rand_splits = list(StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(X, y))
    gap_rows = []
    for m in MODELS:
        ra, sa = cv_auc(m, X, y, rand_splits, a.seed), cv_auc(m, X, y, spatial_splits, a.seed)
        gap_rows.append(dict(model=m, auc_random=np.mean(ra), auc_spatial=np.mean(sa),
                             gap=np.mean(ra) - np.mean(sa), auc_spatial_sd=np.std(sa)))
    gap = pd.DataFrame(gap_rows)
    gap.to_csv(out / "random_vs_spatial_cv.csv", index=False)
    print("\nRandom vs spatial CV (untuned):\n", gap.round(3).to_string(index=False))

    # 4. main spatial-CV loop
    perf, imp, oof = [], [], []
    for fold, (tr, te) in enumerate(spatial_splits):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            print(f"fold {fold}: single-class split, skipped")
            continue
        for m in MODELS:
            model = fit_model(m, X[tr], y[tr], blocks[tr], a.seed, a.tune)
            prob = model.predict_proba(X[te])[:, 1]
            perf.append(dict(model=m, fold=fold, n_test=len(te), **metrics(y[te], prob)))
            oof.append(pd.DataFrame(dict(model=m, fold=fold, idx=te, y=y[te], prob=prob,
                                         x=xy[te, 0], y_coord=xy[te, 1])))

            ind, grp = perm_importance(model, X[te], y[te], feats, groups_map, a.perm_repeats, a.seed)
            imp += [dict(method="perm", level="feature", model=m, fold=fold, name=k, value=v) for k, v in ind.items()]
            imp += [dict(method="perm", level="group", model=m, fold=fold, name=k, value=v) for k, v in grp.items()]

            S = contributions(m, model, X[te], a.seed, not a.no_shap)
            if S is not None:
                for j, c in enumerate(feats):
                    imp.append(dict(method="shap", level="feature", model=m, fold=fold, name=c,
                                    value=float(np.abs(S[:, j]).mean())))
                for g, gc in groups_map.items():
                    idx = [feats.index(c) for c in gc]
                    imp.append(dict(method="shap", level="group", model=m, fold=fold, name=g,
                                    value=float(np.abs(S[:, idx].sum(axis=1)).mean())))

            for j, c in enumerate(feats):
                imp.append(dict(method="univariate_auc", level="feature", model=m, fold=fold, name=c,
                                value=univariate_auc(m, j, X[tr], y[tr], X[te], y[te], a.seed)))
        print(f"fold {fold} done")

    perf = pd.DataFrame(perf)
    perf.to_csv(out / "performance_by_fold.csv", index=False)
    summary = perf.groupby("model")[["auc", "accuracy", "f1", "precision", "recall", "kappa"]].agg(["mean", "std"])
    summary.to_csv(out / "performance_summary.csv")
    print("\nSpatial-CV performance (mean over folds):\n",
          perf.groupby("model")[["auc", "accuracy", "f1", "precision", "recall", "kappa"]].mean().round(3).to_string())
    pd.concat(oof).to_csv(out / "oof_predictions.csv", index=False)

    long, summ = summarize_importance(pd.DataFrame(imp))
    long.to_csv(out / "importance_long.csv", index=False)
    summ.to_csv(out / "importance_summary.csv", index=False)

    # 5. model-free mutual information + LR coefficients
    mi = pd.Series(mutual_info_classif(X, y, random_state=a.seed), index=feats, name="mutual_info")
    mi.sort_values(ascending=False).to_csv(out / "mutual_info.csv")
    lr_full = fit_model("LR", X, y, blocks, a.seed, False)
    coef = pd.Series(lr_full.named_steps["logisticregression"].coef_[0], index=feats, name="std_coef")
    coef.sort_values(key=np.abs, ascending=False).to_csv(out / "lr_std_coefficients.csv")

    # 6. LR vs RF agreement
    agr = agreement(long, summ)
    agr.to_csv(out / "agreement_LR_vs_RF.csv", index=False)
    print("\nLR vs RF ranking agreement:\n", agr.round(3).to_string(index=False))

    for method in ["perm", "shap"]:
        for level in ["group", "feature"]:
            s = summ[(summ.method == method) & (summ.level == level)]
            if s.empty:
                continue
            w = s.pivot(index="name", columns="model", values="mean_rank")
            if "RF" not in w.columns:  # e.g. shap package not installed -> no RF SHAP values
                continue
            w = w.sort_values("RF")
            print(f"\nMean rank across folds [{method}, {level}] (1 = most important):\n", w.round(2).to_string())

    meta = dict(data=str(a.data), features=feats, groups=groups_map, dropped_vif=dropped,
                n_blocks=a.n_blocks, folds=a.folds, tuned=a.tune, seed=a.seed,
                shap_available=shap is not None and not a.no_shap)
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    print(f"\nSaved everything to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=C.PROC / "dataset_main.csv")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-blocks", type=int, default=20)
    ap.add_argument("--vif", type=float, default=5.0)
    ap.add_argument("--perm-repeats", type=int, default=10)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    main(ap.parse_args())
