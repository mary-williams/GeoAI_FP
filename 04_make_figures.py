"""Stage 4: figures + robustness comparison.

Usage:
  python 04_make_figures.py --tag main
  python 04_make_figures.py --tag main --compare alt        # does the ranking hold under a different negative sampling?
"""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.inspection import partial_dependence
from sklearn.metrics import roc_curve, roc_auc_score
from importlib import import_module

import config as C

COL = {"LR": "#4C72B0", "RF": "#DD8452"}


def bar_compare(summ, method, level, title, fname, xlabel, out):
    s = summ[(summ.method == method) & (summ.level == level)]
    if s.empty or "RF" not in set(s.model):
        return
    order = s[s.model == "RF"].sort_values("mean_value")["name"].tolist()
    fig, ax = plt.subplots(figsize=(7, max(3, 0.38 * len(order) + 1.5)))
    h = 0.38
    for k, m in enumerate(["LR", "RF"]):
        sm = s[s.model == m].set_index("name").reindex(order)
        ax.barh(np.arange(len(order)) + (k - 0.5) * h, sm["mean_value"], h, xerr=sm["sd_value"],
                color=COL[m], label=m, capsize=2)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / fname, dpi=200)
    plt.close(fig)


def main(a):
    out = C.RESULTS / a.tag
    summ = pd.read_csv(out / "importance_summary.csv")
    meta = json.load(open(out / "meta.json"))
    perf = pd.read_csv(out / "performance_by_fold.csv")
    gap = pd.read_csv(out / "random_vs_spatial_cv.csv")

    # 1. performance + optimism gap
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(gap))
    ax[0].bar(x - 0.2, gap.auc_random, 0.4, label="random CV", color="#bbbbbb")
    ax[0].bar(x + 0.2, gap.auc_spatial, 0.4, yerr=gap.auc_spatial_sd, label="spatial block CV", color="#55A868")
    ax[0].set_xticks(x);
    ax[0].set_xticklabels(gap.model);
    ax[0].set_ylim(0.5, 1);
    ax[0].set_ylabel("AUC")
    ax[0].set_title("Random vs spatial evaluation");
    ax[0].legend()
    pm = perf.groupby("model")[["auc", "f1", "kappa"]].mean()
    pm.plot.bar(ax=ax[1], rot=0, color=["#4C72B0", "#DD8452", "#8172B2"])
    ax[1].set_title("Spatial-CV metrics (mean over folds)");
    ax[1].set_ylim(0, 1)
    fig.tight_layout();
    fig.savefig(out / "fig1_performance.png", dpi=200);
    plt.close(fig)

    # 2-4. importance
    bar_compare(summ, "perm", "feature", "Permutation importance (held-out spatial folds)",
                "fig2_perm_feature.png", "AUC drop when feature is shuffled", out)
    bar_compare(summ, "perm", "group", "Factor-group importance (grouped permutation)",
                "fig3_perm_group.png", "AUC drop when group is shuffled", out)
    bar_compare(summ, "shap", "feature", "Mean |SHAP| per feature", "fig4_shap_feature.png",
                "mean |contribution| (log-odds for LR, SHAP for RF)", out)

    # 5. rank scatter LR vs RF
    s = summ[(summ.method == "perm") & (summ.level == "feature")]
    w = s.pivot(index="name", columns="model", values="mean_rank")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(w["LR"], w["RF"], color="#444")
    for n, r in w.iterrows():
        ax.annotate(n, (r["LR"], r["RF"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    lim = [0.5, len(w) + 0.5]
    ax.plot(lim, lim, "--", color="grey");
    ax.set_xlim(lim);
    ax.set_ylim(lim)
    ax.invert_xaxis();
    ax.invert_yaxis()
    ax.set_xlabel("LR mean rank (1 = most important)");
    ax.set_ylabel("RF mean rank")
    ax.set_title("Points off the diagonal = models disagree")
    fig.tight_layout();
    fig.savefig(out / "fig5_rank_comparison.png", dpi=200);
    plt.close(fig)

    # disagreement table (feature moved most between models)
    w["rank_shift_(LR-RF)"] = w["LR"] - w["RF"]
    w.sort_values("rank_shift_(LR-RF)", ascending=False).to_csv(out / "rank_disagreement.csv")

    # 6. pooled out-of-fold ROC
    oof = pd.read_csv(out / "oof_predictions.csv")
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    for m in ["LR", "RF"]:
        d = oof[oof.model == m]
        fpr, tpr, _ = roc_curve(d.y, d.prob)
        ax.plot(fpr, tpr, color=COL[m], label=f"{m} (AUC {roc_auc_score(d.y, d.prob):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey");
    ax.set_xlabel("False positive rate");
    ax.set_ylabel("True positive rate")
    ax.set_title("Spatially held-out ROC");
    ax.legend()
    fig.tight_layout();
    fig.savefig(out / "fig6_roc.png", dpi=200);
    plt.close(fig)

    # 7. partial dependence, LR vs RF: the evidence for "nonlinear" explanations
    sc = import_module("03_run_experiments")
    df, _ = sc.load_dataset(meta["data"])
    feats = meta["features"]
    Xdf, y = df[feats].astype(float), df["label"].values
    top = (s[s.model == "RF"].sort_values("mean_value", ascending=False)["name"].head(6).tolist())
    models = {m: sc.fit_model(m, Xdf.values, y, None, meta["seed"], False) for m in ["LR", "RF"]}
    for m in models:  # refit on DataFrame so feature names resolve
        models[m].fit(Xdf, y)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, f in zip(axes.ravel(), top):
        for m, mdl in models.items():
            pdp = partial_dependence(mdl, Xdf, [f], kind="average", grid_resolution=30)
            gv = pdp.get("grid_values", pdp.get("values"))[0]
            ax.plot(gv, pdp["average"][0], color=COL[m], label=m)
        ax.set_xlabel(f);
        ax.set_ylabel("P(landslide)")
    axes.ravel()[0].legend()
    fig.suptitle("Partial dependence: curved/threshold RF line vs straight LR line = nonlinear effect")
    fig.tight_layout();
    fig.savefig(out / "fig7_partial_dependence.png", dpi=200);
    plt.close(fig)

    # 8. robustness: same ranking under alternate negative sampling?
    for other in a.compare:
        o = pd.read_csv(C.RESULTS / other / "importance_summary.csv")
        rows = []
        for level in ["feature", "group"]:
            for m in ["LR", "RF"]:
                p = summ[(summ.method == "perm") & (summ.level == level) & (summ.model == m)].set_index("name")[
                    "mean_value"]
                q = o[(o.method == "perm") & (o.level == level) & (o.model == m)].set_index("name")["mean_value"]
                common = p.index.intersection(q.index)
                if len(common) >= 3:
                    rows.append(dict(compare=f"{a.tag} vs {other}", level=level, model=m,
                                     spearman_rho=spearmanr(p[common], q[common])[0], n=len(common)))
        r = pd.DataFrame(rows)
        r.to_csv(out / f"robustness_vs_{other}.csv", index=False)
        print(f"\nRobustness {a.tag} vs {other}:\n", r.round(3).to_string(index=False))
    print(f"Figures written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--compare", nargs="*", default=[])
    main(ap.parse_args())
