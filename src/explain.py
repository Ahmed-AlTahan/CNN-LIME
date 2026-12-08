"""LIME explanations of the trained models (Ribeiro et al., 2016), implemented here.
The superpixels come from SLIC (Achanta et al., 2012) in scikit-image.

One explanation of one image and one class:
  1. Split the 512x512 image (exactly what the model sees) into superpixels with SLIC.
  2. Make n_samples copies. In each copy a random subset of the superpixels is hidden by filling it
     with the mean colour of the whole image. Not black (it would look like black plastic) and not
     each superpixel's own mean colour (the lime default, which would keep the workpiece's colour).
     The first copy is the original image.
  3. The model gives the probability of the explained class for every copy.
  4. Every copy is weighted by its similarity to the original: cosine distance between its on/off
     vector and the all-on vector, exponential kernel (as in the lime package).
  5. A weighted Ridge regression from "which superpixels are visible" to "probability" is fitted.
     Its coefficient for a superpixel is that superpixel's importance:
     > 0 supports the class, < 0 speaks against it.
  The R^2 of this regression ("fidelity") says how well the linear model imitates the network
  around this image.

Step 1: explanations of a few chosen test images, as figures and a table (notebook 06).
  Outputs: outputs/lime/<model>/ -> results/lime/<model>/ (GitHub) and Google Drive.
Step 2: every test image (notebook 07). Resumable, with backups to Google Drive while it runs.
  Outputs: outputs/lime_test/<model>/ -> Google Drive (everything) and results/lime_test/<model>/ (GitHub:
  the tables and summary figures; the per-image figures and data are too large for git)."""

import csv
import json
import os
import random
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.segmentation import mark_boundaries, slic
from sklearn.linear_model import Ridge

import config
import data
import engine
import env
from engine import device, out_path, rel


def output_dir(model_name):
    """outputs/lime/<model>/, emptied first: a new run replaces all LIME results of this model."""
    path = os.path.join(config.OUTPUT_DIR, "lime", model_name)
    for sub in ("figures", "results"):
        shutil.rmtree(os.path.join(path, sub), ignore_errors=True)
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------- model and examples

def _model_results(model_name, name):
    return os.path.join(config.RESULTS_DIR, model_name, "results", f"{model_name}_{name}")


def load_trained(model_name):
    """The run that is analysed everywhere else: the seed with the best validation accuracy,
    read from results/<model>/results/<model>_summary.json."""
    with open(_model_results(model_name, "summary.json")) as f:
        summary = json.load(f)
    seed = summary["analysed_seed"]
    run = next(r for r in summary["runs"] if r["seed"] == seed)
    path = env.find_weights(model_name, seed)
    model = engine.load_model(model_name, path)
    print(f"{model_name}, seed {seed}: validation {run['best_val_acc']:.2f}%, test {run['test_acc']:.2f}% "
          f"| weights: {rel(path)}")
    return model, seed


def choose_examples(model_name, n_wrong=4):
    """Pairs of test images: a wrongly classified one and a correctly classified one of the same material
    from another scene, so right and wrong can be compared directly. Read from the test predictions
    of the analysed run (results/<model>/results/<model>_predictions_test.csv).

    Wrong images, at most one per scene and one per (true, predicted) pair, in this order:
      1. metal confused with metal (aluminium, brass, steel)
      2. black plastic involved (true or predicted)
      3. all other mistakes"""
    with open(_model_results(model_name, "predictions_test.csv")) as f:
        rows = [dict(img_path=os.path.join(config.ROOT, r["img_path"]), scene=int(r["scene"]),
                     true=int(r["true"]), pred=int(r["pred"])) for r in csv.DictReader(f)]
    metals = {config.CLASS_NAMES.index(c) for c in ("aluminium", "brass", "steel")}
    black = config.CLASS_NAMES.index("black plastic")

    def priority(r):
        if r["true"] in metals and r["pred"] in metals:
            return 0
        return 1 if black in (r["true"], r["pred"]) else 2

    wrong, scenes, pairs = [], set(), set()
    for r in sorted((r for r in rows if r["true"] != r["pred"]), key=lambda r: (priority(r), r["scene"])):
        if len(wrong) < n_wrong and r["scene"] not in scenes and (r["true"], r["pred"]) not in pairs:
            wrong.append(r); scenes.add(r["scene"]); pairs.add((r["true"], r["pred"]))

    rng, examples = random.Random(0), []
    for w in wrong:
        candidates = [r for r in rows if r["true"] == r["pred"] == w["true"] and r["scene"] not in scenes]
        right = rng.choice(candidates)
        scenes.add(right["scene"])
        examples += [dict(right, kind="correct"), dict(w, kind="wrong")]

    print(f"{'#':>2} | {'kind':7} | scene | {'true':14} | {'predicted':14} | image")
    for i, e in enumerate(examples, 1):
        print(f"{i:2d} | {e['kind']:7} | {e['scene']:5d} | {config.CLASS_NAMES[e['true']]:14} | "
              f"{config.CLASS_NAMES[e['pred']]:14} | {os.path.basename(e['img_path'])}")
    return examples


# ---------------------------------------------------------------- LIME

def superpixels(image_hwc, s):
    """SLIC superpixels of an H x W x 3 uint8 image: H x W array of ids 0..n-1."""
    return slic(image_hwc, n_segments=s.n_segments, compactness=s.compactness, start_label=0)


@torch.no_grad()
def predict_proba(model, images_uint8):
    """Class probabilities for a B x 3 x H x W uint8 batch on the model's device."""
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        out = model(data.normalize(images_uint8))
    return out.float().softmax(1)


def random_masks(n_superpixels, s):
    """Step 2: which superpixels are visible (1) or hidden (0) in each of the s.n_samples copies.
    Copy 0 is the original image (all visible)."""
    rng = np.random.default_rng(s.seed)
    masks = rng.integers(0, 2, size=(s.n_samples, n_superpixels)).astype(np.float32)
    masks[0] = 1
    return masks


def make_copies(image, segments, masks):
    """Step 2: the copies of an image (3 x H x W uint8 tensor) for the given on/off masks, on the GPU.
    A hidden superpixel is filled with the mean colour of the whole image."""
    img = image.to(device)
    fill = img.float().mean(dim=(1, 2), keepdim=True).round().to(torch.uint8)
    seg = torch.from_numpy(segments).long().to(device)
    visible = torch.from_numpy(np.asarray(masks)).to(device).bool()[:, seg]          # B x H x W
    return torch.where(visible.unsqueeze(1), img.unsqueeze(0), fill.unsqueeze(0))


@torch.no_grad()
def lime_explain(model, image, target, s, segments=None):
    """LIME for one image (3 x H x W uint8 tensor) and one class (steps 1-5 in the module docstring).
    Returns dict(target, prob, weights (one per superpixel), intercept, fidelity, segments)."""
    if segments is None:
        segments = superpixels(image.permute(1, 2, 0).numpy(), s)
    n = int(segments.max()) + 1
    masks = random_masks(n, s)

    probs = []
    for i in range(0, s.n_samples, s.batch_size):
        copies = make_copies(image, segments, masks[i:i + s.batch_size])
        probs.append(predict_proba(model, copies)[:, target].cpu())
    probs = torch.cat(probs).numpy()

    on = masks.sum(1)
    distance = 1 - on / (np.sqrt(on) * np.sqrt(n) + 1e-12)          # cosine distance to the all-on vector
    kernel = np.sqrt(np.exp(-distance ** 2 / s.kernel_width ** 2))
    # exact solution; "svd" also avoids a bug of old scikit-learn versions with new scipy versions
    linear = Ridge(alpha=s.ridge_alpha, solver="svd").fit(masks, probs, sample_weight=kernel)
    return dict(target=int(target), prob=float(probs[0]), weights=linear.coef_,
                intercept=float(linear.intercept_), fidelity=float(linear.score(masks, probs, sample_weight=kernel)),
                segments=segments)


# ---------------------------------------------------------------- step by step on one image (for presenting)

def show_superpixels(image, s, out_dir):
    """Step 1 on one image: the image, its SLIC superpixels, and every superpixel in its mean colour
    (one superpixel = one feature for LIME). Returns the superpixels."""
    hwc = image.permute(1, 2, 0).numpy()
    segments = superpixels(hwc, s)
    n = int(segments.max()) + 1
    mean_colours = np.stack([hwc[segments == k].mean(0) for k in range(n)]).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.8))
    axes[0].imshow(hwc)
    axes[0].set_title("the test image (512x512, as the model sees it)")
    axes[1].imshow(mark_boundaries(hwc, segments, color=(1, 1, 0)))
    axes[1].set_title(f"split into {n} superpixels by SLIC")
    axes[2].imshow(mean_colours[segments])
    axes[2].set_title(f"the {n} features LIME works with\n(each superpixel shown in its mean colour)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("LIME step 1: superpixels", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out_path(out_dir, "figures", "lime_step1_superpixels.png")
    fig.savefig(path, dpi=100)
    plt.show()
    plt.close(fig)
    print(f"{n} superpixels (requested about {s.n_segments}) | saved {rel(path)}")
    return segments


@torch.no_grad()
def show_variations(model, image, segments, target, s, out_dir, n_show=4):
    """Steps 2 and 3 on one image: the first n_show random copies that LIME really uses for this image
    (hidden superpixels = mean colour of the image) and the model's probability of the class for each."""
    n = int(segments.max()) + 1
    masks = random_masks(n, s)[:n_show + 1]                 # copy 0 = the original, then copies 1..n_show
    copies = make_copies(image, segments, masks)
    probs = predict_proba(model, copies)[:, target].cpu().numpy()
    name = config.CLASS_NAMES[target]

    fig, axes = plt.subplots(1, n_show + 1, figsize=(4.6 * (n_show + 1), 5.6))
    for k, ax in enumerate(axes):
        copy = copies[k].permute(1, 2, 0).cpu().numpy()
        ax.imshow(mark_boundaries(copy, segments, color=(1, 1, 0)))
        head = "original: all superpixels visible" if k == 0 else \
            f"copy {k}: {int(masks[k].sum())} of {n} visible"
        ax.set_title(f"{head}\np({name}) = {probs[k]:.2f}", fontsize=12)
        ax.axis("off")
    fig.suptitle(f"LIME steps 2 and 3: random copies of the image and the model's answer for each "
                 f"(the first {n_show} of the {s.n_samples} copies LIME uses)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out_path(out_dir, "figures", "lime_step2_variations.png")
    fig.savefig(path, dpi=100)
    plt.show()
    plt.close(fig)
    print("visible superpixels:", [int(m.sum()) for m in masks], f"| p({name}):", [round(float(p), 3) for p in probs])
    print(f"Saved {rel(path)}")
    return probs


# ---------------------------------------------------------------- figures and table

def _heatmap(exp):
    return exp["weights"][exp["segments"]]                    # importance of every pixel's superpixel


def _top_superpixels(exp, k):
    order = np.argsort(exp["weights"])[::-1][:k]
    return [int(i) for i in order if exp["weights"][i] > 0]


def plot_explanation(image_hwc, exps, title, s, path, show=True):
    """One row per explained class: image | superpixels | top-k superpixels | importance heatmap.
    show=False only saves the figure (for many images, so the notebook does not grow huge)."""
    fig, axes = plt.subplots(len(exps), 4, figsize=(20, 5.3 * len(exps)), squeeze=False)
    for row, exp in zip(axes, exps):
        name = config.CLASS_NAMES[exp["target"]]
        top = _top_superpixels(exp, s.top_k)
        keep = np.isin(exp["segments"], top)
        dimmed = np.where(keep[..., None], image_hwc, (0.25 * image_hwc + 0.75 * 255).astype(np.uint8))
        heat = _heatmap(exp)
        vmax = np.abs(exp["weights"]).max() or 1.0

        row[0].imshow(image_hwc)
        row[0].set_title("input (512x512, as the model sees it)")
        row[1].imshow(mark_boundaries(image_hwc, exp["segments"], color=(1, 1, 0)))
        row[1].set_title(f"{exp['segments'].max() + 1} superpixels (SLIC)")
        row[2].imshow(mark_boundaries(dimmed, keep.astype(int), color=(1, 0, 0)))
        row[2].set_title(f"top {len(top)} superpixels for '{name}'")
        row[3].imshow(image_hwc.mean(2), cmap="gray")
        im = row[3].imshow(heat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.6)
        row[3].set_title(f"importance for '{name}' (p = {exp['prob']:.2f}, fidelity R2 = {exp['fidelity']:.2f})")
        fig.colorbar(im, ax=row[3], fraction=0.046, pad=0.02, label="red = supports, blue = against")
        for ax in row:
            ax.axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    if path.endswith(".jpg"):
        fig.savefig(path, dpi=100, pil_kwargs={"quality": 85})
    else:
        fig.savefig(path, dpi=100)
    if show:
        plt.show()
    plt.close(fig)


def explain_examples(model, examples, s, out_dir, model_name):
    """Explains every example: the predicted class, and for a wrong prediction also the true class.
    Saves one figure per example, an overview figure, lime_examples.csv and lime_summary.json."""
    rows, overview = [], []
    for i, e in enumerate(examples, 1):
        t0 = time.time()
        image = data.load_image(e["img_path"])
        pred = int(predict_proba(model, image.unsqueeze(0).to(device)).argmax(1))
        if pred != e["pred"]:
            print(f"  note: example {i} is now predicted as {config.CLASS_NAMES[pred]} "
                  f"(test run: {config.CLASS_NAMES[e['pred']]}); explaining the current prediction.")
        targets = [pred] + ([e["true"]] if e["true"] != pred else [])
        exps, segments = [], None
        for t in targets:
            exps.append(lime_explain(model, image, t, s, segments))
            segments = exps[-1]["segments"]                     # same superpixels for both classes
        seconds = time.time() - t0

        hwc = image.permute(1, 2, 0).numpy()
        true, name = config.CLASS_NAMES[e["true"]], config.CLASS_NAMES[pred]
        tag = f"{i:02d}_{e['kind']}_{true.replace(' ', '-')}_scene{e['scene']}"
        title = (f"Example {i} ({e['kind']}) - scene {e['scene']} - true: {true} | predicted: {name}"
                 f"  [{os.path.basename(e['img_path'])}]")
        plot_explanation(hwc, exps, title, s, out_path(out_dir, "figures", f"lime_{tag}.png"))
        overview.append((hwc, exps[0], f"{i}. {e['kind']} | true: {true}\npred: {name} (p={exps[0]['prob']:.2f})",
                         pred == e["true"]))
        for exp in exps:
            top = _top_superpixels(exp, s.top_k)
            rows.append([i, e["kind"], os.path.relpath(e["img_path"], config.ROOT), e["scene"], true, name,
                         config.CLASS_NAMES[exp["target"]], round(exp["prob"], 4), round(exp["fidelity"], 4),
                         int(segments.max()) + 1, " ".join(map(str, top)),
                         " ".join(f"{exp['weights'][j]:.4f}" for j in top), round(seconds, 1)])
        print(f"example {i}/{len(examples)} done in {seconds:.0f}s")

    _plot_overview(overview, model_name, out_dir)
    with open(out_path(out_dir, "results", "lime_examples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["example", "kind", "img_path", "scene", "true", "pred", "explained_class", "prob",
                    "fidelity_r2", "n_superpixels", "top_superpixels", "top_weights", "seconds"])
        w.writerows(rows)
    with open(out_path(out_dir, "results", "lime_summary.json"), "w") as f:
        json.dump({"model": model_name, "examples": len(examples), "settings": vars(s),
                   "mean_fidelity_r2": round(float(np.mean([r[8] for r in rows])), 4),
                   "environment": env.info()}, f, indent=2)
    print(f"Saved figures and tables to {rel(out_dir)}")
    return rows


def _plot_overview(items, model_name, out_dir, name="lime_overview.png",
                   title="LIME explanations - {model} (green = correct, red = wrong)"):
    """All examples at a glance: image and importance heatmap for the predicted class."""
    cols = 4
    rows = int(np.ceil(len(items) / 2))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.8 * rows), squeeze=False)
    for ax in axes.flatten():
        ax.axis("off")
    for k, (hwc, exp, label, correct) in enumerate(items):
        a, b = axes[k // 2, 2 * (k % 2)], axes[k // 2, 2 * (k % 2) + 1]
        vmax = np.abs(exp["weights"]).max() or 1.0
        a.imshow(hwc)
        a.set_title(label, fontsize=10, color="green" if correct else "red")
        b.imshow(hwc.mean(2), cmap="gray")
        b.imshow(_heatmap(exp), cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.6)
        b.set_title("LIME: red = supports the prediction", fontsize=10)
    fig.suptitle(title.format(model=model_name), fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))                    # leave room for the title
    path = out_path(out_dir, "figures", name)
    fig.savefig(path, dpi=100)
    plt.show()
    plt.close(fig)
    print(f"Saved {rel(path)}")


# ---------------------------------------------------------------- step 2: the whole test set

TEST_COLUMNS = ["image", "img_path", "scene", "true", "pred", "correct", "explained", "explained_class", "prob",
                "fidelity_r2", "intercept", "n_superpixels", "top_superpixels", "top_weights",
                "sum_positive", "sum_negative", "seconds", "figure", "data"]


def test_set_dir(model_name, fresh=False):
    """outputs/lime_test/<model>/. Kept between runs, so an interrupted run continues where it stopped.
    fresh=True deletes earlier results on this computer first (Google Drive is replaced at the final save)."""
    path = os.path.join(config.OUTPUT_DIR, "lime_test", model_name)
    if fresh:
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)
    return path


def test_images(model_name):
    """All test images with the analysed run's prediction, from results/<model>/results/<model>_predictions_test.csv."""
    with open(_model_results(model_name, "predictions_test.csv")) as f:
        rows = [dict(img_path=os.path.join(config.ROOT, r["img_path"]), scene=int(r["scene"]),
                     true=int(r["true"]), pred=int(r["pred"])) for r in csv.DictReader(f)]
    wrong = sum(r["true"] != r["pred"] for r in rows)
    print(f"{len(rows)} test images: {len(rows) - wrong} correct, {wrong} wrong "
          f"-> {len(rows) + wrong} explanations (a wrong image is explained for the predicted and the true class)")
    return rows


def _dash(name):
    return name.replace(" ", "-")


def explain_test_set(model, images, s, out_dir, model_name, checkpoint_every=25):
    """LIME for every image in `images`: the predicted class, and for a wrong prediction also the true class.
    Per image (saved at once, so nothing is lost if the run stops):
      figures/explanations/<true class>/<model>_lime_scene<NNN>_<true>_<correct | wrong-as-<pred>>.jpg
      results/explanations/<model>_lime_scene<NNN>_<true>.npz   superpixels, all weights, probabilities
      one row per explained class in results/<model>_lime_test_explanations.csv
    Images already in the table are skipped (resume). Every `checkpoint_every` images the outputs are
    copied to Google Drive."""
    table = out_path(out_dir, "results", "lime_test_explanations.csv")
    done = set()
    if os.path.isfile(table):
        with open(table, newline="") as f:
            done = {r["img_path"] for r in csv.DictReader(f)}
    else:
        with open(table, "w", newline="") as f:
            csv.writer(f).writerow(TEST_COLUMNS)
    todo = [(k, e) for k, e in enumerate(images, 1) if os.path.relpath(e["img_path"], config.ROOT).replace(os.sep, "/") not in done]
    print(f"{len(images) - len(todo)} of {len(images)} images already explained, {len(todo)} to go.")
    if device.type != "cuda" and todo:
        print("WARNING: no GPU - this takes about 10 minutes per image. Run it on Colab or the university computer.")

    t_start, changed = time.time(), 0
    for n, (k, e) in enumerate(todo, 1):
        t0 = time.time()
        image = data.load_image(e["img_path"])
        probs_all = predict_proba(model, image.unsqueeze(0).to(device))[0].cpu().numpy()
        pred = int(probs_all.argmax())
        changed += pred != e["pred"]
        targets = [pred] + ([e["true"]] if e["true"] != pred else [])
        exps, segments = [], None
        for t in targets:
            exps.append(lime_explain(model, image, t, s, segments))
            segments = exps[-1]["segments"]                     # same superpixels for all explained classes
        seconds = time.time() - t0

        true, name = config.CLASS_NAMES[e["true"]], config.CLASS_NAMES[pred]
        correct = pred == e["true"]
        tag = f"scene{e['scene']:03d}_{_dash(true)}"
        verdict = "correct" if correct else f"wrong-as-{_dash(name)}"
        fig_path = out_path(out_dir, "figures", f"explanations/{_dash(true)}/lime_{tag}_{verdict}.jpg")
        title = (f"Test image {k} ({'correct' if correct else 'WRONG'}) - scene {e['scene']} - true: {true} | "
                 f"predicted: {name}  [{os.path.basename(e['img_path'])}]")
        plot_explanation(image.permute(1, 2, 0).numpy(), exps, title, s, fig_path, show=False)
        npz_path = out_path(out_dir, "results", f"explanations/lime_{tag}.npz")
        np.savez_compressed(npz_path, segments=segments.astype(np.int16), probs_all=probs_all.astype(np.float32),
                            classes=np.array(targets), weights=np.stack([x["weights"] for x in exps]).astype(np.float32),
                            intercepts=np.array([x["intercept"] for x in exps]), probs=np.array([x["prob"] for x in exps]),
                            fidelity=np.array([x["fidelity"] for x in exps]), true=e["true"], pred=pred, scene=e["scene"])

        rows = []
        for exp, what in zip(exps, ["predicted", "true"]):
            w, top = exp["weights"], _top_superpixels(exp, s.top_k)
            rows.append([k, os.path.relpath(e["img_path"], config.ROOT).replace(os.sep, "/"), e["scene"], true, name,
                         int(correct), what, config.CLASS_NAMES[exp["target"]], round(exp["prob"], 4),
                         round(exp["fidelity"], 4), round(exp["intercept"], 4), len(w), " ".join(map(str, top)),
                         " ".join(f"{w[j]:.4f}" for j in top), round(float(w[w > 0].sum()), 4),
                         round(float(w[w < 0].sum()), 4), round(seconds, 1), rel(fig_path), rel(npz_path)])
        with open(table, "a", newline="") as f:              # the table row last: the image counts as done
            csv.writer(f).writerows(rows)

        left = (time.time() - t_start) / n * (len(todo) - n) / 60
        print(f"{n:3d}/{len(todo)} | image {k:3d} | scene {e['scene']:3d} | {true:14} -> {name:14} "
              f"{'ok   ' if correct else 'WRONG'} | p = {exps[0]['prob']:.2f} | fidelity {exps[0]['fidelity']:.2f} "
              f"| {seconds:4.1f}s | about {left:.0f} min left")
        if n % checkpoint_every == 0 and env.checkpoint_to_drive(out_dir):
            print(f"      backup on Google Drive: thesis_results/{env._name(out_dir)}/")

    if changed:
        print(f"note: {changed} images are now predicted differently than in the training notebook's test run; "
              "the current prediction was explained.")
    if todo:
        env.checkpoint_to_drive(out_dir)
    print(f"Done: all {len(images)} test images explained ({(time.time() - t_start) / 60:.0f} min in this run).")


def _read_test_table(out_dir):
    with open(out_path(out_dir, "results", "lime_test_explanations.csv"), newline="") as f:
        return list(csv.DictReader(f))


def summarize_test_set(out_dir, model_name, s):
    """First overview of all explanations: <model>_lime_test_summary.json, a fidelity figure and an
    overview of every wrong prediction. Only reads the saved files, so it can be re-run at any time."""
    rows = _read_test_table(out_dir)
    main = [r for r in rows if r["explained"] == "predicted"]           # one per image: the predicted class
    fid = np.array([float(r["fidelity_r2"]) for r in main])
    ok = np.array([r["correct"] == "1" for r in main])

    def stats(x):
        return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4),
                "min": round(float(x.min()), 4)} if len(x) else {"n": 0}

    per_class = {c: stats(np.array([float(r["fidelity_r2"]) for r in main if r["true"] == c]))
                 for c in config.CLASS_NAMES}
    summary = {"model": model_name, "images": len(main), "correct": int(ok.sum()), "wrong": int((~ok).sum()),
               "fidelity_r2_predicted_class": {"all": stats(fid), "correct": stats(fid[ok]), "wrong": stats(fid[~ok])},
               "fidelity_r2_true_class_of_wrong": stats(np.array([float(r["fidelity_r2"]) for r in rows
                                                                  if r["explained"] == "true"])),
               "fidelity_r2_per_true_class": per_class,
               "seconds_per_image_median": round(float(np.median([float(r["seconds"]) for r in main])), 1),
               "settings": vars(s), "environment": env.info()}
    with open(out_path(out_dir, "results", "lime_test_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"{len(main)} images ({int(ok.sum())} correct, {int((~ok).sum())} wrong)")
    print(f"fidelity R2 of the predicted class: all {fid.mean():.3f} | correct {fid[ok].mean():.3f} | "
          f"wrong {fid[~ok].mean() if (~ok).any() else float('nan'):.3f}  (mean)")
    print(f"{'true class':14} | images | mean fidelity")
    for c, st in per_class.items():
        if st["n"]:
            print(f"{c:14} | {st['n']:6d} | {st['mean']:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
    bins = np.linspace(min(0.0, fid.min()), 1, 26)
    axes[0].hist([fid[ok], fid[~ok]], bins=bins, stacked=True, color=["#4C72B0", "#DD8452"],
                 label=[f"correct ({ok.sum()})", f"wrong ({(~ok).sum()})"])
    axes[0].set(xlabel="fidelity R2 (predicted class)", ylabel="images", title="How well LIME imitates the model")
    axes[0].legend()
    names = [c for c in config.CLASS_NAMES if per_class[c]["n"]]
    axes[1].barh(names[::-1], [per_class[c]["mean"] for c in names][::-1], color="#4C72B0")
    axes[1].set(xlim=(0, 1), xlabel="mean fidelity R2 (predicted class)", title="Per true class")
    fig.suptitle(f"LIME on all test images - {model_name}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = out_path(out_dir, "figures", "lime_test_fidelity.png")
    fig.savefig(path, dpi=100)
    plt.show()
    plt.close(fig)
    print(f"Saved {rel(path)}")

    wrong = [r for r in main if r["correct"] == "0"]
    if wrong:
        items = []
        for r in wrong:
            d = np.load(os.path.join(config.ROOT, r["data"]))
            hwc = data.load_image(os.path.join(config.ROOT, r["img_path"])).permute(1, 2, 0).numpy()
            exp = dict(weights=d["weights"][0], segments=d["segments"].astype(np.int64))
            items.append((hwc, exp, f"scene {r['scene']} | true: {r['true']}\npred: {r['pred']} "
                                    f"(p={float(r['prob']):.2f}, R2={float(r['fidelity_r2']):.2f})", False))
        _plot_overview(items, model_name, out_dir, name="lime_test_wrong_overview.png",
                       title="LIME - every wrong test prediction - {model} (red = supports the prediction)")
    return summary


def show_saved(out_dir, wrong_only=True, true_class=None, scene=None, n=4):
    """Shows saved explanation figures in the notebook, e.g. show_saved(out_dir, true_class="steel")
    or show_saved(out_dir, scene=119). Nothing is recomputed."""
    rows = [r for r in _read_test_table(out_dir) if r["explained"] == "predicted"
            and (not wrong_only or r["correct"] == "0") and (true_class is None or r["true"] == true_class)
            and (scene is None or int(r["scene"]) == scene)]
    print(f"{len(rows)} matching images, showing {min(n, len(rows))}")
    for r in rows[:n]:
        img = plt.imread(os.path.join(config.ROOT, r["figure"]))
        fig = plt.figure(figsize=(20, 20 * img.shape[0] / img.shape[1]))
        plt.imshow(img)
        plt.axis("off")
        plt.show()
        plt.close(fig)
