import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_figures import INK, INK2, MUTED, SURFACE, name   

PRED_DIR = os.path.join("project_outputs", "predictions")
OUT_DIR = os.path.join("project_outputs", "subgroups")
REGIONS = ["hand", "leg", "hip", "shoulder"]
VIEWS = ["frontal", "lateral", "oblique"]
MODEL_ORDER = ["resnet18_pretrained", "vgg16_pretrained", "mobilenetv2_pretrained",
               "resnet18_scratch", "nin_scratch"]
AUG_LABEL = {"none": "no aug", "flip_rotate": "flip+rotate"}


def parse_name(fname):
    """resnet18_pretrained_flip_rotate_weighted_seed2.csv -> (model, aug, weighted, seed)."""
    stem = os.path.basename(fname)[:-4]
    rest, seed = stem.rsplit("_seed", 1)
    rest, tag = rest.rsplit("_", 1)
    aug = "flip_rotate" if rest.endswith("_flip_rotate") else "none"
    model = rest[: -len("_" + aug)]
    return model, aug, tag == "weighted", int(seed)


def add_subgroups(d):
    """One label per image for each subgroup family."""
    d = d.copy()
    single = d[REGIONS].idxmax(axis=1)
    d["region"] = np.where((d["mixed"] == 1) | (d[REGIONS].sum(axis=1) != 1), "mixed", single)
    d["hardware_g"] = np.where(d["hardware"] == 1, "hardware", "no hardware")
    d["fractures"] = np.select([d["label"] == 0, d["fracture_count"] > 1],
                               ["(none)", "multiple"], "single")
    d["view"] = d[VIEWS].idxmax(axis=1).where(d[VIEWS].sum(axis=1) == 1, "other")
    return d


def matched_threshold(d, spec):
    """Lowest cutoff with test specificity >= spec (same rule as runner_project.spec_threshold)."""
    neg = np.sort(d.loc[d.label == 0, "prob_fractured"].to_numpy())
    k = int(np.ceil(spec * len(neg))) - 1
    return float(np.nextafter(neg[k], np.inf))


def rates(g):
    """Error counts and rates for one subgroup of one run."""
    pos, neg = g[g.label == 1], g[g.label == 0]
    tp, fn = int((pos.pred == 1).sum()), int((pos.pred == 0).sum())
    tn, fp = int((neg.pred == 0).sum()), int((neg.pred == 1).sum())
    return pd.Series({"n": len(g), "n_fractured": len(pos), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                      "recall": tp / len(pos) if len(pos) else np.nan,
                      "miss_rate": fn / len(pos) if len(pos) else np.nan,
                      "specificity": tn / len(neg) if len(neg) else np.nan,
                      "false_pos_rate": fp / len(neg) if len(neg) else np.nan})


def load_runs(matched_spec):
    rows, skipped = [], []
    for f in sorted(glob.glob(os.path.join(PRED_DIR, "*.csv"))):
        d = pd.read_csv(f)
        if d.image_id.duplicated().any():          # two runs merged into one file: unusable
            skipped.append(os.path.basename(f))
            continue
        model, aug, weighted, seed = parse_name(f)
        if matched_spec is not None:
            d["pred"] = (d.prob_fractured >= matched_threshold(d, matched_spec)).astype(int)
        d = add_subgroups(d)
        for family in ["overall", "region", "hardware_g", "fractures", "view"]:
            groups = [("all", d)] if family == "overall" else d.groupby(family)
            for level, g in groups:
                if level in ("(none)", "other"):
                    continue
                rows.append({"model": model, "aug": aug, "weighted": weighted, "seed": seed,
                             "family": family.replace("_g", ""), "subgroup": level, **rates(g)})
    if skipped:
        print(f"Skipped {len(skipped)} file(s) with duplicate image_ids (two runs merged into one "
              f"file, likely in a merge conflict); rerun these to include them:\n  "
              + "\n  ".join(skipped))
    return pd.DataFrame(rows)


def summarize(by_seed):
    keys = ["model", "aug", "weighted", "family", "subgroup"]
    rate_cols = ["recall", "miss_rate", "specificity", "false_pos_rate"]
    agg = by_seed.groupby(keys)[rate_cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    counts = by_seed.groupby(keys)[["n", "n_fractured", "fn", "fp"]].agg(
        n=("n", "first"), n_fractured=("n_fractured", "first"),
        missed_total=("fn", "sum"), false_pos_total=("fp", "sum"))
    counts["seeds"] = by_seed.groupby(keys).seed.nunique()
    return counts.join(agg).reset_index()


def config_label(r):
    w = ", weighted" if r.weighted else ""
    return f"{name(r.model)} ({AUG_LABEL[r.aug]}{w})"


def heatmap(summ, metric, families, title, out, note):
    s = summ[summ.family.isin(families)].copy()
    s = s[s[f"{metric}_mean"].notna()]
    cols = [(f, g) for f in families for g in
            s[s.family == f].sort_values("n", ascending=False).subgroup.unique()]
    s["order"] = s.model.map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    configs = (s[["model", "aug", "weighted", "order"]].drop_duplicates()
               .sort_values(["order", "weighted", "aug"], ascending=[True, True, False]))
    labels = [config_label(r) for r in configs.itertuples()]
    grid = np.full((len(configs), len(cols)), np.nan)
    for i, r in enumerate(configs.itertuples()):
        for j, (f, g) in enumerate(cols):
            v = s[(s.model == r.model) & (s.aug == r.aug) & (s.weighted == r.weighted)
                  & (s.family == f) & (s.subgroup == g)][f"{metric}_mean"]
            if len(v):
                grid[i, j] = v.iloc[0]
    ncol = s.drop_duplicates(["family", "subgroup"]).set_index(["family", "subgroup"])
    count = "n_fractured" if metric == "recall" else "n"
    xlab = [f"{g}\n(n={int(ncol.loc[(f, g), count] - (ncol.loc[(f, g), 'n_fractured'] if count == 'n' else 0))})"
            for f, g in cols]

    fig, ax = plt.subplots(figsize=(1.05 * len(cols) + 4.2, 0.42 * len(configs) + 1.9))
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if grid[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(cols)), xlab, fontsize=8.5)
    ax.set_yticks(range(len(configs)), labels, fontsize=9)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    edges = np.cumsum([sum(1 for f, _ in cols if f == fam) for fam in families])[:-1]
    for e in edges:
        ax.axvline(e - 0.5, color=SURFACE, lw=4)
    ax.set_title(title, pad=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched-spec", type=float, default=None,
                    help="re-threshold every run at this TEST specificity, e.g. 0.95")
    args = ap.parse_args()
    out_dir = OUT_DIR if args.matched_spec is None else f"{OUT_DIR}_spec{int(args.matched_spec * 100)}"
    os.makedirs(out_dir, exist_ok=True)

    by_seed = load_runs(args.matched_spec)
    summ = summarize(by_seed)
    by_seed.to_csv(os.path.join(out_dir, "subgroup_by_seed.csv"), index=False)
    summ.to_csv(os.path.join(out_dir, "subgroup_summary.csv"), index=False)
    print("wrote", os.path.join(out_dir, "subgroup_summary.csv"))

    rule = ("threshold re-set per run to %.0f%% test specificity" % (100 * args.matched_spec)
            if args.matched_spec else "threshold chosen on validation by each runner (rules differ across runners)")
    note = f"Test set, mean over seeds 1-3; {rule}. n = fractured test images in the group."
    heatmap(summ, "recall", ["overall", "region", "fractures", "hardware", "view"],
            "Recall by subgroup: share of fractures each model catches",
            os.path.join(out_dir, "subgroup_recall.png"), note)
    heatmap(summ, "specificity", ["overall", "region", "view"],
            "Specificity by subgroup: share of healthy images correctly cleared",
            os.path.join(out_dir, "subgroup_specificity.png"),
            note.replace("fractured test images", "non-fractured test images"))

    best = summ[(summ.model == "resnet18_pretrained") & (summ.family != "overall")]
    show = ["aug", "weighted", "family", "subgroup", "n_fractured", "recall_mean", "recall_std", "missed_total"]
    print("\nPretrained ResNet18, recall by subgroup (mean/SD over seeds):")
    print(best[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
