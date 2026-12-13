import argparse
import os
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import runner_project as rp
from make_figures import INK, INK2, MUTED, SURFACE   # same look as the other figures (sets rcParams)

OUT_DIR = os.path.join("project_outputs", "gradcam")
CKPT_DIR = "checkpoints"
VOC_DIR = os.path.join(rp.DATA_ROOT, "Annotations", "PASCAL VOC")
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ------------------------------------------------------------ training
def train(model_name, aug, seed, ctx):
    """Same stages as runner_project.run_one, but keeps the model and the per-epoch history."""
    device, base_ds, split, pos = ctx
    rp.set_seeds_to(seed)
    train_loader, val_loader, test_loader = rp.make_loaders(base_ds, split, seed, aug)
    model = rp.build_model(model_name)
    stages = ([(rp.E1, rp.LR_HEAD, True), (rp.E2, rp.LR_FULL, False)] if model_name in rp.PRETRAINED
              else [(rp.E_SCRATCH, rp.LR_SCRATCH, False)])
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epochs, lr, frozen in stages:
        print(f"-- stage: {'head only' if frozen else 'full network'}, {epochs} epochs, lr {lr}")
        if not frozen:
            for p in model.parameters():
                p.requires_grad = True
        h = rp.train_model(device, model, train_loader, val_loader, epochs, lr, frozen,
                           rp.STEP_SIZE, rp.GAMMA)
        for k in history:
            history[k] += h[k]
    hist = pd.DataFrame(history)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    hist["stage"] = (["head_only"] * rp.E1 + ["full"] * rp.E2 if model_name in rp.PRETRAINED
                     else ["scratch"] * rp.E_SCRATCH)
    return model, hist


def plot_learning_curves(hist, title, unfreeze_at, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, label in [(axes[0], "loss", "Cross-entropy loss"), (axes[1], "acc", "Accuracy (%)")]:
        ax.plot(hist.epoch, hist[f"train_{metric}"], color="#2a78d6", lw=2, label="Train")
        ax.plot(hist.epoch, hist[f"val_{metric}"], color="#eb6834", lw=2, label="Validation")
        if unfreeze_at:
            ax.axvline(unfreeze_at + 0.5, color=MUTED, ls="--", lw=1)
            ax.text(unfreeze_at + 0.6, ax.get_ylim()[1], " backbone unfrozen", color=MUTED,
                    fontsize=8, va="top")
        ax.set_xlabel("Epoch")
        ax.set_title(label)
        ax.set_xticks(hist.epoch)
    axes[0].legend()
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------ Grad-CAM
class GradCAM:
    """Hooks a conv layer; cam(x) returns a [0, 1] heatmap at input resolution for class `cls`."""
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, out):
        # a tensor hook (not a module backward hook): ResNet blocks end in an in-place ReLU
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, cls):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[:, cls].sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)              # one weight per feature map
        cam = F.relu((w * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        return cam.detach().cpu().numpy(), F.softmax(logits, 1).detach().cpu().numpy()


def target_layer(model, model_name):
    if model_name.startswith("resnet18"):
        return model.layer4[-1]
    if model_name.startswith("vgg16"):
        return model.features[-1] if hasattr(model, "features") else list(model.modules())[-3]
    if model_name.startswith("mobilenetv2"):
        return model.features[-1]
    raise ValueError(f"no Grad-CAM layer set for {model_name}")


def boxes_for(image_id, size):
    """Fracture boxes from the VOC xml, scaled to the size x size model input."""
    path = os.path.join(VOC_DIR, image_id.rsplit(".", 1)[0] + ".xml")
    if not os.path.exists(path):
        return []
    root = ET.parse(path).getroot()
    w, h = float(root.find("size/width").text), float(root.find("size/height").text)
    out = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        x0, y0, x1, y1 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append((x0 * size / w, y0 * size / h, x1 * size / w, y1 * size / h))
    return out


def box_mask(boxes, size):
    m = np.zeros((size, size), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        m[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = True
    return m


def explain_test_fractures(model, model_name, ctx, pred_df):
    """Grad-CAM for every fractured test image: heatmaps + in-box share."""
    device, base_ds, split, pos = ctx
    _, val_tf = rp.make_transforms(rp.IMAGE_SIZE, "none")
    cam_fn = GradCAM(model, target_layer(model, model_name))
    model.eval()
    path_of = {base_ds.meta.image_id.iloc[i]: base_ds.samples[i][0] for i in split[2]}
    cams, rows = {}, []
    for r in pred_df[pred_df.label == 1].itertuples():
        x = val_tf(base_ds.loader(path_of[r.image_id])).unsqueeze(0).to(device)
        cam, _ = cam_fn(x, pos)
        cam = cam[0]
        boxes = boxes_for(r.image_id, rp.IMAGE_SIZE)
        mask = box_mask(boxes, rp.IMAGE_SIZE)
        cams[r.image_id] = (x[0].cpu().numpy(), cam, boxes)
        rows.append({"image_id": r.image_id,
                     "cam_in_box": float(cam[mask].sum() / max(cam.sum(), 1e-8)) if mask.any() else np.nan,
                     "box_area_share": float(mask.mean()) if mask.any() else np.nan,
                     "peak_in_box": bool(mask.flat[cam.argmax()]) if mask.any() else np.nan})
    return cams, pd.DataFrame(rows)


def to_image(x):
    return np.clip(x.transpose(1, 2, 0) * STD + MEAN, 0, 1)


def plot_gallery(cases, cams, title, note, out):
    """One row per group (missed, detected); each case = X-ray | Grad-CAM, both with the box."""
    groups = [("Missed fractures (false negatives)", cases[cases.pred == 0]),
              ("Detected fractures (true positives)", cases[cases.pred == 1])]
    n = max(len(g) for _, g in groups)
    fig = plt.figure(figsize=(4.1 * n, 7.4))
    outer = fig.add_gridspec(2, n, left=0.01, right=0.99, top=0.83, bottom=0.08,
                             hspace=0.38, wspace=0.08)
    for gi, (gname, g) in enumerate(groups):
        for j in range(n):
            inner = outer[gi, j].subgridspec(1, 2, wspace=0.03)
            a_img, a_cam = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
            for a in (a_img, a_cam):
                a.axis("off")
            if j == 0:
                a_img.text(0, 1.30, gname, transform=a_img.transAxes, fontsize=12,
                           fontweight="bold", color=INK, ha="left")
            if j >= len(g):
                continue
            r = g.iloc[j]
            x, cam, boxes = cams[r.image_id]
            img = to_image(x)[..., 0]
            a_img.imshow(img, cmap="gray")
            a_cam.imshow(img, cmap="gray")
            a_cam.imshow(cam, cmap="jet", alpha=0.45)
            for a in (a_img, a_cam):
                for x0, y0, x1, y1 in boxes:
                    a.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                                  ec="#39ff14", lw=1.5))
            a_img.text(1.015, 1.04, f"{r.region} · p(fractured) = {r.prob_fractured:.2f}\n"
                       f"in-box heat {r.cam_in_box:.1%} (box covers {r.box_area_share:.1%})",
                       transform=a_img.transAxes, ha="center", fontsize=8.5, color=INK2)
    fig.text(0.01, 0.975, title, fontsize=13.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.01, 0.01, note, fontsize=8.5, color=MUTED, ha="left", va="bottom", wrap=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out)


def region_of(row):
    regs = ["hand", "leg", "hip", "shoulder"]
    on = [r for r in regs if row[r] == 1]
    return "mixed" if row["mixed"] == 1 or len(on) != 1 else on[0]


def choose_cases(df, n, seed):
    """n missed + n detected fractured images with a box, spread over regions (largest first)."""
    df = df[df.cam_in_box.notna()]
    picks = []
    for pred in (0, 1):
        g = df[df.pred == pred].sample(frac=1, random_state=seed)
        order = g.groupby("region", sort=False).cumcount()        
        picks.append(g.assign(_o=order).sort_values(["_o"], kind="stable").head(n).drop(columns="_o"))
    return pd.concat(picks)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18_pretrained")
    ap.add_argument("--aug", default="none", choices=rp.AUG_SETTINGS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-per-group", type=int, default=3, help="missed and detected images to show")
    ap.add_argument("--skip-train", action="store_true", help="load checkpoints/<run>.pt")
    args = ap.parse_args()

    run = f"{args.model}_{args.aug}_unweighted_seed{args.seed}"
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    _, base_ds, split, pos = rp.set_up(rp.SPLIT_SEED, rp.DATA_ROOT)
    device = pick_device()
    print("Using", device)
    ctx = (device, base_ds, split, pos)
    ckpt = os.path.join(CKPT_DIR, f"{run}.pt")

    if args.skip_train:
        model = rp.build_model(args.model, freeze=False)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model = model.to(device)
        hist = pd.read_csv(os.path.join(OUT_DIR, f"history_{run}.csv"))
    else:
        model, hist = train(args.model, args.aug, args.seed, ctx)
        torch.save(model.state_dict(), ckpt)
        hist.to_csv(os.path.join(OUT_DIR, f"history_{run}.csv"), index=False)
        print("saved", ckpt)
    for p in model.parameters():
        p.requires_grad = True                       # Grad-CAM needs gradients through the backbone

    plot_learning_curves(hist, f"Learning curves: {run.replace('_', ' ')}",
                         rp.E1 if args.model in rp.PRETRAINED else None,
                         os.path.join(OUT_DIR, f"learning_curves_{run}.png"))

    # Predictions + validation threshold, exactly as runner_project.run_one does
    _, val_loader, test_loader = rp.make_loaders(base_ds, split, args.seed, args.aug)
    pv, yv = rp.predict_probs(model, val_loader, device, pos)
    thr = (rp.best_f1_threshold(yv, pv, pos) if rp.TARGET_SPECIFICITY is None
           else rp.spec_threshold(yv, pv, pos, rp.TARGET_SPECIFICITY))
    pt, yt = rp.predict_probs(model, test_loader, device, pos)
    m = rp.fracture_metrics(yt, pt, thr, pos)
    print(f"test: recall {m['recall']:.3f} specificity {m['specificity']:.3f} "
          f"AUROC {m['auroc']:.3f} PR-AUC {m['pr_auc']:.3f} (threshold {thr:.3f})")
    meta = base_ds.meta.iloc[split[2]].reset_index(drop=True)
    pred_df = pd.concat([meta[["image_id"]],
                         pd.DataFrame({"label": (yt == pos).astype(int), "prob_fractured": pt,
                                       "pred": (pt >= thr).astype(int)}),
                         meta.drop(columns=["image_id", "fractured"])], axis=1)
    pred_df["region"] = pred_df.apply(region_of, axis=1)

    cams, cam_df = explain_test_fractures(model, args.model, ctx, pred_df)
    pred_df = pred_df.merge(cam_df, on="image_id", how="left")
    pred_df.to_csv(os.path.join(OUT_DIR, f"predictions_{run}.csv"), index=False)

    frac = pred_df[(pred_df.label == 1) & pred_df.cam_in_box.notna()].copy()
    frac["outcome"] = np.where(frac.pred == 1, "detected", "missed")
    frac["enrichment"] = frac.cam_in_box / frac.box_area_share     # 1 = no better than uniform heat
    summ = frac.groupby("outcome").agg(n=("image_id", "size"),
                                       cam_in_box_mean=("cam_in_box", "mean"),
                                       cam_in_box_median=("cam_in_box", "median"),
                                       chance_level_mean=("box_area_share", "mean"),
                                       enrichment_median=("enrichment", "median"),
                                       peak_in_box_rate=("peak_in_box", "mean"),
                                       prob_mean=("prob_fractured", "mean"))
    summ.to_csv(os.path.join(OUT_DIR, f"cam_in_box_{run}.csv"))
    print("\nDoes the model look at the fracture? (fractured test images with a box)")
    print(summ.round(3).to_string())

    cases = choose_cases(pred_df[pred_df.label == 1].copy(), args.n_per_group, args.seed)
    plot_gallery(cases, cams,
                 f"Where does the model look? Grad-CAM on fractured test images ({run.replace('_', ' ')})",
                 f"Green box = annotated fracture. Heat = Grad-CAM for the 'fractured' score (last conv block). "
                 f"In-box heat = share of the heat inside the box; uniform heat would equal the box's share of "
                 f"the image.\nThreshold {thr:.2f} set on validation at {rp.TARGET_SPECIFICITY:.0%} specificity. "
                 f"Images drawn at random (seed {args.seed}), spread over regions.",
                 os.path.join(OUT_DIR, f"gradcam_{run}.png"))


if __name__ == "__main__":
    main()
