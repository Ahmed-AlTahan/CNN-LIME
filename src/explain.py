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
  the tables and summary figures; the per-image figures and data are too large for git).
Step 3: how many copies are enough (notebook 08): a few random test images explained with 1 ... 5000 copies.
  Outputs: outputs/lime_stability/<model>/ -> results/lime_stability/<model>/ (GitHub) and Google Drive.
Step 4: one superpixel mask per scene (notebook 09): every image of a few scenes explained with its own
  superpixels and with the superpixels of the scene's image whose workpiece is cut into the fewest pieces.
  Outputs: outputs/lime_shared_mask/<model>/ -> results/lime_shared_mask/<model>/ (GitHub) and Google Drive.
  The workpiece box of the label files is used here only to choose that mask and to evaluate the
  explanations; the model never sees it."""

import csv
import json
import os
import random
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.segmentation import find_boundaries, mark_boundaries, slic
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
    masks = random_masks(int(segments.max()) + 1, s)
    probs = copies_probs(model, image, segments, masks, target, s)
    return dict(fit_linear(masks, probs, s), target=int(target), prob=float(probs[0]), segments=segments)


@torch.no_grad()
def copies_probs(model, image, segments, masks, target, s):
    """LIME step 3: the model's probability of class `target` for every copy (one per row of masks)."""
    probs = []
    for i in range(0, len(masks), s.batch_size):
        copies = make_copies(image, segments, masks[i:i + s.batch_size])
        probs.append(predict_proba(model, copies)[:, target].cpu())
    return torch.cat(probs).numpy()


def fit_linear(masks, probs, s):
    """Steps 4-5: kernel weights of the copies and the weighted Ridge regression.
    Returns dict(weights (one per superpixel), intercept, fidelity)."""
    on = masks.sum(1)
    distance = 1 - on / (np.sqrt(on) * np.sqrt(masks.shape[1]) + 1e-12)   # cosine distance to the all-on vector
    kernel = np.sqrt(np.exp(-distance ** 2 / s.kernel_width ** 2))
    # exact solution; "svd" also avoids a bug of old scikit-learn versions with new scipy versions
    linear = Ridge(alpha=s.ridge_alpha, solver="svd").fit(masks, probs, sample_weight=kernel)
    return dict(weights=linear.coef_, intercept=float(linear.intercept_),
                fidelity=float(linear.score(masks, probs, sample_weight=kernel)))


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


# ---------------------------------------------------------------- step 3: how many copies are enough?

STABILITY_COLUMNS = ["image", "img_path", "scene", "true", "pred", "correct", "explained_class", "prob",
                     "n_superpixels", "n_copies", "top1", "top5", "top1_same", "top5_overlap", "spearman",
                     "fidelity_r2", "top1_weight", "top2_weight", "top1_gap", "top1_ties"]
# top1_gap = top-1 weight / top-2 weight: how clearly the top-1 superpixel wins (1 = a tie with the second one)
# top1_ties = how many superpixels share the highest weight (1 = a clear top-1). With very few copies many
# superpixels are hidden in exactly the same copies, get exactly the same weight, and the top-1 is undecided;
# with 1 copy (the original image only) every weight is 0. A tied top-1 never counts as "the same".


def stability_dir(model_name):
    """outputs/lime_stability/<model>/, emptied first: a new run replaces the earlier results."""
    path = os.path.join(config.OUTPUT_DIR, "lime_stability", model_name)
    for sub in ("figures", "results"):
        shutil.rmtree(os.path.join(path, sub), ignore_errors=True)
    os.makedirs(path, exist_ok=True)
    return path


def random_test_images(model_name, n=10, seed=0):
    """n test images drawn at random (random.Random(seed), so the same images every time)."""
    with open(_model_results(model_name, "predictions_test.csv")) as f:
        rows = [dict(img_path=os.path.join(config.ROOT, r["img_path"]), scene=int(r["scene"]),
                     true=int(r["true"]), pred=int(r["pred"])) for r in csv.DictReader(f)]
    picked = sorted(random.Random(seed).sample(range(len(rows)), n))
    images = [dict(rows[k], image=k + 1) for k in picked]
    print(f"{n} random test images (of {len(rows)}, seed {seed}):")
    print(f"{'image':>5} | scene | {'true':14} | {'predicted':14} | file")
    for e in images:
        print(f"{e['image']:5d} | {e['scene']:5d} | {config.CLASS_NAMES[e['true']]:14} | "
              f"{config.CLASS_NAMES[e['pred']]:14} | {os.path.basename(e['img_path'])}")
    return images


def _gap(w1, w2):
    """top-1 weight / top-2 weight (how clearly the top-1 wins); 1 if nothing has a positive weight (no winner),
    a large number if only the top-1 has a positive weight."""
    if w1 <= 1e-9:
        return 1.0
    return float(w1 / w2) if w2 > 1e-9 else 1e6


def _ties(w):
    """How many superpixels share the highest weight (1 = a clear top-1)."""
    top = w.max()
    return int((np.abs(w - top) <= 1e-9 + 1e-6 * abs(top)).sum())


def _spearman(a, b):
    """Rank correlation of two weight vectors (1 = the same order of all superpixels; 0 if one of them is flat)."""
    if np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return 0.0
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def copies_stability(model, images, s, sizes, out_dir, model_name):
    """For every image: LIME for the predicted class with each number of copies in `sizes`.
    The random masks keep the seed s.seed, so the copies are nested: the first 100 copies of the 5000-copy run
    are exactly the 100-copy run. The model is therefore run once on max(sizes) copies, and the linear model is
    fitted on the first n copies for every n. Each explanation is compared with the one from the most copies
    (the reference): same top-1 superpixel?, overlap of the top-5, rank correlation of all weights.
    Saves results/<model>_lime_stability.csv, one .npz per image (probabilities of all copies, superpixels,
    weights for every n) and one figure per image."""
    sizes = sorted(sizes)
    big = config.replace(s, n_samples=sizes[-1])
    if device.type != "cuda":
        print(f"WARNING: no GPU - {sizes[-1]} copies take a long time per image. Run it on Colab or the university computer.")
    rows, t_start = [], time.time()
    for i, e in enumerate(images, 1):
        t0 = time.time()
        image = data.load_image(e["img_path"])
        probs_all = predict_proba(model, image.unsqueeze(0).to(device))[0].cpu().numpy()
        pred = int(probs_all.argmax())
        segments = superpixels(image.permute(1, 2, 0).numpy(), s)
        n_sp = int(segments.max()) + 1
        masks = random_masks(n_sp, big)
        probs = copies_probs(model, image, segments, masks, pred, s)
        fits = [fit_linear(masks[:n], probs[:n], s) for n in sizes]
        ref = fits[-1]["weights"]
        ref_top5 = set(np.argsort(ref)[::-1][:s.top_k].tolist())

        true, name = config.CLASS_NAMES[e["true"]], config.CLASS_NAMES[pred]
        for n, fit in zip(sizes, fits):
            w = fit["weights"]
            order = np.argsort(w)[::-1]
            ties = _ties(w)
            rows.append([e["image"], os.path.relpath(e["img_path"], config.ROOT).replace(os.sep, "/"), e["scene"],
                         true, name, int(pred == e["true"]), name, round(float(probs[0]), 4), n_sp, n,
                         int(order[0]), " ".join(map(str, order[:s.top_k].tolist())),
                         int(ties == 1 and order[0] == np.argmax(ref)),
                         round(len(ref_top5 & set(order[:s.top_k].tolist())) / s.top_k, 2), round(_spearman(w, ref), 4),
                         round(fit["fidelity"], 4), round(float(w[order[0]]), 4), round(float(w[order[1]]), 4),
                         round(_gap(w[order[0]], w[order[1]]), 3), ties])
        tag = f"image{e['image']:03d}_scene{e['scene']:03d}_{_dash(true)}"
        np.savez_compressed(out_path(out_dir, "results", f"stability/lime_stability_{tag}.npz"),
                            segments=segments.astype(np.int16), probs=probs.astype(np.float32), sizes=np.array(sizes),
                            weights=np.stack([f["weights"] for f in fits]).astype(np.float32),
                            fidelity=np.array([f["fidelity"] for f in fits]), target=pred, true=e["true"],
                            scene=e["scene"], seed=s.seed)
        _plot_stability_image(image.permute(1, 2, 0).numpy(), segments, fits, sizes, s,
                              f"Test image {e['image']} - scene {e['scene']} - true: {true} | predicted: {name} "
                              f"(p = {probs[0]:.2f}) - LIME for '{name}' with more and more copies",
                              out_path(out_dir, "figures", f"stability/lime_stability_{tag}.png"))
        same = [r[12] for r in rows[-len(sizes):]]
        print(f"{i:2d}/{len(images)} | image {e['image']:3d} | scene {e['scene']:3d} | {true:14} -> {name:14} | "
              f"{n_sp} superpixels | top-1 same as with {sizes[-1]}: "
              + " ".join(f"{n}:{'yes' if x else 'no'}" for n, x in zip(sizes, same))
              + f" | {time.time() - t0:.0f}s")

    with open(out_path(out_dir, "results", "lime_stability.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(STABILITY_COLUMNS)
        w.writerows(rows)
    print(f"Done in {(time.time() - t_start) / 60:.1f} min. Saved {rel(out_path(out_dir, 'results', 'lime_stability.csv'))}")
    return rows


def _plot_stability_image(image_hwc, segments, fits, sizes, s, title, path):
    """One image: the input, then the importance heatmap for every number of copies (top-5 outlined)."""
    n_panels = len(sizes) + 1
    ncols = min(n_panels, 8)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 4.0 * nrows + 0.6), squeeze=False)
    axes = axes.ravel()
    axes[0].imshow(image_hwc)
    axes[0].set_title("input")
    grey = image_hwc.mean(2)
    for ax, n, fit in zip(axes[1:], sizes, fits):
        w = fit["weights"]
        vmax = np.abs(w).max() or 1.0
        top = np.argsort(w)[::-1][:s.top_k]
        ax.imshow(grey, cmap="gray")
        ax.imshow(w[segments], cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.6)
        ax.contour(np.isin(segments, top), levels=[0.5], colors="lime", linewidths=1)
        ax.contour(segments == top[0], levels=[0.5], colors="yellow", linewidths=1.5)
        ties = _ties(w)
        first = f"top-1 = #{top[0]}" if ties == 1 else f"top-1: tie of {ties}"
        ax.set_title(f"{n} copies\n{first}, R2 = {fit['fidelity']:.2f}", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title + "\n(red = supports, blue = against, yellow = top-1, green = top-5)", fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=1 - 1.1 / (4.0 * nrows + 0.6), wspace=0.06, hspace=0.3)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def summarize_stability(out_dir, model_name, s):
    """Per number of copies, over all images: how often the top-1 superpixel is the same as with the most copies,
    the top-5 overlap, the rank correlation of all weights and the fidelity. Saves
    <model>_lime_stability_summary.json and <model>_lime_stability.png. Only reads the saved table."""
    with open(out_path(out_dir, "results", "lime_stability.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    sizes = sorted({int(r["n_copies"]) for r in rows})
    images = sorted({int(r["image"]) for r in rows})

    has_gap = "top1_gap" in rows[0]     # tables saved before this column was added do not have it

    has_ties = "top1_ties" in rows[0]

    def col(name, n):
        return np.array([float(r[name]) for r in rows if int(r["n_copies"]) == n])

    def clean(fn, values, digits):
        """Mean or median without NaN (fidelity is undefined with 1 copy); None if nothing is left."""
        values = values[~np.isnan(values)]
        return round(float(fn(values)), digits) if len(values) else None

    per_size = {n: {"top1_same_pct": round(100 * col("top1_same", n).mean(), 1),
                    "top5_overlap_mean": round(col("top5_overlap", n).mean(), 3),
                    "spearman_mean": round(col("spearman", n).mean(), 4),
                    "fidelity_mean": clean(np.mean, col("fidelity_r2", n), 4),
                    "top1_gap_median": clean(np.median, col("top1_gap", n), 2) if has_gap else None,
                    "top1_ties_mean": round(col("top1_ties", n).mean(), 1) if has_ties else None}
                for n in sizes}
    # per image: from how many copies on the top-1 does not change any more
    stable_from = {}
    for k in images:
        same = [int(r["top1_same"]) for r in sorted((r for r in rows if int(r["image"]) == k),
                                                     key=lambda r: int(r["n_copies"]))]
        j = len(same)
        while j > 0 and same[j - 1]:
            j -= 1
        stable_from[k] = sizes[j] if j < len(sizes) else sizes[-1]

    summary = {"model": model_name, "images": images, "sizes": sizes, "reference": sizes[-1], "per_size": per_size,
               "top1_stable_from_copies": stable_from, "settings": vars(s), "environment": env.info()}
    with open(out_path(out_dir, "results", "lime_stability_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Compared with the explanation from {sizes[-1]} copies ({len(images)} images):")
    print(f"{'copies':>6} | top-1 same | top-1 ties (mean) | top-1 / top-2 weight (median) | top-5 overlap | "
          f"rank corr. | fidelity R2")
    for n in sizes:
        p = per_size[n]
        gap = f"{p['top1_gap_median']:27.1f}x" if has_gap else f"{'-':>28}"
        ties = f"{p['top1_ties_mean']:17.1f}" if has_ties else f"{'-':>17}"
        fid = "-" if p["fidelity_mean"] is None else f"{p['fidelity_mean']:.3f}"
        print(f"{n:6d} | {p['top1_same_pct']:9.0f}% | {ties} | {gap} | {p['top5_overlap_mean']:13.2f} | "
              f"{p['spearman_mean']:10.3f} | {fid}")
    print("top-1 superpixel does not change any more from ... copies on (per image): "
          + ", ".join(f"image {k}: {v}" for k, v in stable_from.items()))

    panels = [("top1_same", "top-1 same as reference (share)", np.nanmean)]
    if has_gap:
        panels.append(("top1_gap", "how clearly the top-1 wins:\ntop-1 weight / top-2 weight (median; 1 = tie)", np.nanmedian))
    panels += [("top5_overlap", "top-5 overlap with reference", np.nanmean),
               ("spearman", "rank correlation of all weights", np.nanmean),
               ("fidelity_r2", "fidelity R2", np.nanmean)]
    ticks = [n for n in sizes if n in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)] or sizes
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.8))
    for ax, (key, label, stat) in zip(axes, panels):
        for k in images:
            pts = sorted((int(r["n_copies"]), float(r[key])) for r in rows if int(r["image"]) == k)
            ax.plot(*zip(*pts), color="#9aa7b8", lw=0.8, alpha=0.8)
        ax.plot(sizes, [stat(col(key, n)) for n in sizes], "o-", color="#C44E52", lw=2.5,
                label=f"{'median' if stat is np.nanmedian else 'mean'} of the images")
        ax.set_xscale("log")
        if key == "top1_gap":
            ax.set_yscale("log")
            ax.axhline(1, color="black", lw=1, ls="--")
            top = max(float(r["top1_gap"]) for r in rows)
            yt = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if t <= max(top, 2)]
            ax.set_yticks(yt)
            ax.set_yticklabels(yt)
        ax.minorticks_off()
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticks, rotation=45)
        ax.set(xlabel="number of copies", title=label)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right")
    fig.suptitle(f"How many copies does LIME need? - {model_name} (reference = {sizes[-1]} copies; grey = single images)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = out_path(out_dir, "figures", "lime_stability.png")
    fig.savefig(path, dpi=100)
    plt.show()
    plt.close(fig)
    print(f"Saved {rel(path)}")
    return summary


def show_stability(out_dir, n=10):
    """Shows the saved per-image figures (heatmap for every number of copies). Nothing is recomputed."""
    folder = os.path.join(out_dir, "figures", "stability")
    files = sorted(os.listdir(folder))[:n]
    for name in files:
        img = plt.imread(os.path.join(folder, name))
        fig = plt.figure(figsize=(22, 22 * img.shape[0] / img.shape[1]))
        plt.imshow(img)
        plt.axis("off")
        plt.show()
        plt.close(fig)


# ---------------------------------------------------------------- step 4: one superpixel mask for the whole scene
# The 15 images of a scene show the same machine from the same camera position; only the workpiece material
# changes. SLIC still gives every image its own superpixels, and the workpiece is cut into 1 to 4 pieces
# depending on the material (shiny metals into more). This step gives all 15 images of a scene the superpixels
# of ONE image of that scene (the "reference mask"): the image whose workpiece is covered by the fewest
# superpixels. Then the same LIME (same copies, same seed) is run with the image's own superpixels and with the
# reference mask, and the two explanations are compared.
# The workpiece box of the label file is used to choose the reference mask and to evaluate the explanations.
# The model never sees it: it only gets the images and the copies, exactly as before.

SHARED_COLUMNS = ["image", "img_path", "scene", "true", "pred", "correct", "prob", "mask", "reference",
                  "n_superpixels", "n_cover", "wp_superpixel", "wp_cover", "wp_purity", "wp_rank", "wp_weight",
                  "top1", "top1_on_wp", "top1_touches_wp", "top1_weight", "top1_gap", "wp_mass", "fidelity_r2"]
# n_cover      superpixels that cover at least 10% of the workpiece box (how many pieces the workpiece is cut into)
# wp_superpixel the superpixel that covers most of the box; wp_cover = its share of the box,
#              wp_purity = its share that lies inside the box (low = it also contains a lot of background)
# wp_rank      rank of wp_superpixel among all weights (1 = top-1), wp_weight = its weight
# top1_on_wp   the top-1 superpixel covers at least half of the box; top1_touches_wp = it overlaps the box
# wp_mass      share of all positive weight that lies on the box (a superpixel's weight is spread evenly over
#              its pixels): how much of the evidence is on the workpiece


def shared_mask_dir(model_name):
    """outputs/lime_shared_mask/<model>/, emptied first: a new run replaces the earlier results."""
    path = os.path.join(config.OUTPUT_DIR, "lime_shared_mask", model_name)
    for sub in ("figures", "results"):
        shutil.rmtree(os.path.join(path, sub), ignore_errors=True)
    os.makedirs(path, exist_ok=True)
    return path


def workpiece_box(img_path):
    """(y0, y1, x0, x1) of the workpiece in the 512 x 512 image, from the YOLO label file. Evaluation only."""
    _, cx, cy, w, h = data.read_label(data._label_path(img_path))
    size = config.IMG_SIZE if hasattr(config, "IMG_SIZE") else 512
    cx, cy, w, h = cx * size, cy * size, w * size, h * size
    return int(cy - h / 2), int(np.ceil(cy + h / 2)), int(cx - w / 2), int(np.ceil(cx + w / 2))


def _cover(segments, box):
    """Share of the box covered by every superpixel, and the share of every superpixel inside the box."""
    y0, y1, x0, x1 = box
    n = int(segments.max()) + 1
    inside = np.bincount(segments[y0:y1, x0:x1].ravel(), minlength=n)
    area = np.bincount(segments.ravel(), minlength=n)
    return inside / inside.sum(), inside / np.maximum(area, 1)


def scene_images(model_name, scenes):
    """The 15 test images of each scene in `scenes`, with the analysed run's prediction."""
    with open(_model_results(model_name, "predictions_test.csv")) as f:
        rows = [dict(img_path=os.path.join(config.ROOT, r["img_path"]), scene=int(r["scene"]),
                     true=int(r["true"]), pred=int(r["pred"]), image=k)
                for k, r in enumerate(csv.DictReader(f), 1)]
    out = {sc: sorted((r for r in rows if r["scene"] == sc), key=lambda r: r["true"]) for sc in scenes}
    missing = [sc for sc, imgs in out.items() if not imgs]
    if missing:
        raise ValueError(f"scenes {missing} are not test scenes; test scenes: {sorted({r['scene'] for r in rows})}")
    return out


def choose_reference_masks(images_by_scene, s, reference="fewest"):
    """For every scene: the superpixels of every image, and the reference mask.
    reference = "fewest": the image whose workpiece is covered by the fewest superpixels (>= 10% of the box);
    ties go to the image whose largest workpiece superpixel covers most of the box.
    reference = a class name (e.g. "white plastic"): always that material's image."""
    masks = {}
    print(f"{'scene':>5} | superpixels covering the workpiece per material (reference in [ ])")
    for sc, imgs in images_by_scene.items():
        own, info = {}, []
        for e in imgs:
            seg = superpixels(data.load_image(e["img_path"]).permute(1, 2, 0).numpy(), s)
            share, _ = _cover(seg, workpiece_box(e["img_path"]))
            own[e["img_path"]] = seg
            info.append((int((share >= 0.10).sum()), -float(share.max()), e))
        if reference == "fewest":
            ref = min(info, key=lambda t: (t[0], t[1]))[2]
        else:
            ref = next(e for _, _, e in info if config.CLASS_NAMES[e["true"]] == reference)
        masks[sc] = dict(own=own, reference=ref, shared=own[ref["img_path"]], images=imgs)
        print(f"{sc:5d} | " + "  ".join(
            (f"[{config.CLASS_NAMES[e['true']]} {n}]" if e is ref else f"{config.CLASS_NAMES[e['true']]} {n}")
            for n, _, e in info))
    return masks


def _evaluate(exp, box, s):
    w, seg = exp["weights"], exp["segments"]
    share, purity = _cover(seg, box)
    order = np.argsort(w)[::-1]
    rank = np.empty(len(w), int)
    rank[order] = np.arange(1, len(w) + 1)
    wp = int(np.argmax(share))
    pos = np.clip(w, 0, None)
    return dict(n_superpixels=len(w), n_cover=int((share >= 0.10).sum()), wp_superpixel=wp,
                wp_cover=round(float(share[wp]), 3), wp_purity=round(float(purity[wp]), 3), wp_rank=int(rank[wp]),
                wp_weight=round(float(w[wp]), 4), top1=int(order[0]), top1_on_wp=int(share[order[0]] >= 0.5),
                top1_touches_wp=int(share[order[0]] > 0), top1_weight=round(float(w[order[0]]), 4),
                top1_gap=round(_gap(w[order[0]], w[order[1]]), 3),
                wp_mass=round(float((pos * purity).sum() / pos.sum()) if pos.sum() > 0 else 0.0, 4),
                fidelity_r2=round(exp["fidelity"], 4))


def shared_mask_experiment(model, masks, s, out_dir, model_name):
    """LIME for the predicted class of every image twice: with its own superpixels and with the scene's
    reference mask (same copies, same seed). Saves results/<model>_lime_shared_mask.csv (two rows per image),
    one .npz per image (both masks and both weight vectors) and one figure per scene."""
    if device.type != "cuda":
        print("WARNING: no GPU - this takes a few minutes per image. Run it on Colab or the university computer.")
    rows, t_start = [], time.time()
    n_total, n_done = sum(len(m["own"]) for m in masks.values()), 0
    for sc, m in masks.items():
        ref_name = config.CLASS_NAMES[m["reference"]["true"]]
        scene_items = []
        for e in sorted((e for e in _scene_rows(m)), key=lambda e: e["true"]):
            t0 = time.time()
            image = data.load_image(e["img_path"])
            pred = int(predict_proba(model, image.unsqueeze(0).to(device))[0].argmax())
            box = workpiece_box(e["img_path"])
            exps = {"own": lime_explain(model, image, pred, s, m["own"][e["img_path"]]),
                    "shared": lime_explain(model, image, pred, s, m["shared"])}
            true, name = config.CLASS_NAMES[e["true"]], config.CLASS_NAMES[pred]
            evals = {}
            for kind, exp in exps.items():
                ev = _evaluate(exp, box, s)
                evals[kind] = ev
                rows.append([e["image"], os.path.relpath(e["img_path"], config.ROOT).replace(os.sep, "/"), sc, true,
                             name, int(pred == e["true"]), round(exp["prob"], 4), kind, ref_name]
                            + [ev[c] for c in SHARED_COLUMNS[9:]])
            tag = f"scene{sc:03d}_{_dash(true)}"
            np.savez_compressed(out_path(out_dir, "results", f"shared_mask/lime_shared_{tag}.npz"),
                                own_segments=exps["own"]["segments"].astype(np.int16),
                                shared_segments=exps["shared"]["segments"].astype(np.int16),
                                own_weights=exps["own"]["weights"].astype(np.float32),
                                shared_weights=exps["shared"]["weights"].astype(np.float32),
                                box=np.array(box), target=pred, true=e["true"], scene=sc, reference=ref_name)
            scene_items.append((image.permute(1, 2, 0).numpy(), exps, evals, true, name, box))
            n_done += 1
            o, sh = evals["own"], evals["shared"]
            print(f"{n_done:3d}/{n_total} | scene {sc:3d} | {true:14} -> {name:14} | workpiece pieces "
                  f"{o['n_cover']} -> {sh['n_cover']} | workpiece rank {o['wp_rank']:3d} -> {sh['wp_rank']:3d} | "
                  f"top-1 on workpiece {'yes' if o['top1_on_wp'] else 'no '} -> {'yes' if sh['top1_on_wp'] else 'no '}"
                  f" | {time.time() - t0:.0f}s")
        _plot_shared_scene(scene_items, sc, ref_name, s,
                           out_path(out_dir, "figures", f"shared_mask/lime_shared_scene{sc:03d}.png"))
    with open(out_path(out_dir, "results", "lime_shared_mask.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SHARED_COLUMNS)
        w.writerows(rows)
    print(f"Done in {(time.time() - t_start) / 60:.1f} min. "
          f"Saved {rel(out_path(out_dir, 'results', 'lime_shared_mask.csv'))}")
    return rows


def _scene_rows(m):
    """The image rows of one scene, recovered from the masks dict (same order as scene_images)."""
    return m["images"]


def _zoom_panel(ax, image_hwc, exp, box, s, title):
    w, seg = exp["weights"], exp["segments"]
    vmax = np.abs(w).max() or 1.0
    top = np.argsort(w)[::-1][:s.top_k]
    ax.imshow(image_hwc.mean(2), cmap="gray")
    ax.imshow(w[seg], cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.6)
    ax.contour(find_boundaries(seg, mode="thin"), levels=[0.5], colors="white", linewidths=0.4, alpha=0.6)
    ax.contour(np.isin(seg, top), levels=[0.5], colors="lime", linewidths=1)
    ax.contour(seg == top[0], levels=[0.5], colors="yellow", linewidths=1.8)
    y0, y1, x0, x1 = box
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#00e000", lw=1.6, ls="--"))
    z = max(48, int(max(y1 - y0, x1 - x0) * 1.7))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    zx, zy = min(max(cx - z, 0), 512 - 2 * z), min(max(cy - z, 0), 512 - 2 * z)
    ax.set_xlim(zx, zx + 2 * z)
    ax.set_ylim(zy + 2 * z, zy)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _plot_shared_scene(items, sc, ref_name, s, path):
    """One scene: for every material its own superpixels (upper row) and the reference mask (lower row),
    zoomed on the workpiece. 5 materials per pair of rows."""
    ncols = 5
    groups = [items[i:i + ncols] for i in range(0, len(items), ncols)]
    fig, axes = plt.subplots(2 * len(groups), ncols, figsize=(3.4 * ncols, 3.7 * 2 * len(groups)), squeeze=False)
    for g, group in enumerate(groups):
        for j in range(ncols):
            for r, kind in enumerate(("own", "shared")):
                ax = axes[2 * g + r, j]
                if j >= len(group):
                    ax.axis("off")
                    continue
                image_hwc, exps, evals, true, name, box = group[j]
                ev = evals[kind]
                label = "own mask" if kind == "own" else f"mask of {ref_name}"
                wrong = "" if true == name else f" (pred. {name})"
                _zoom_panel(ax, image_hwc, exps[kind], box, s,
                            f"{true}{wrong}\n{label}: {ev['n_cover']} piece{'s' if ev['n_cover'] > 1 else ''}, "
                            f"workpiece rank {ev['wp_rank']}\nR2 = {ev['fidelity_r2']:.2f}, "
                            f"evidence on workpiece {100 * ev['wp_mass']:.0f}%")
    fig.suptitle(f"Scene {sc}: own superpixels (upper rows) vs. the superpixels of the {ref_name} image (lower rows)\n"
                 "red = supports the prediction, blue = against, yellow = top-1, green = top-5, "
                 "dashed green = workpiece box", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=1 - 1.0 / (3.7 * 2 * len(groups)),
                        wspace=0.06, hspace=0.42)
    fig.savefig(path, dpi=75)
    plt.close(fig)


def summarize_shared_mask(out_dir, model_name):
    """Own superpixels vs. the scene's reference mask, over all images and per scene: how many pieces the
    workpiece is cut into, how often the top-1 superpixel is on the workpiece, the workpiece's rank, the share
    of the evidence on the workpiece and the fidelity. Saves <model>_lime_shared_mask_summary.json and
    <model>_lime_shared_mask.png. Only reads the saved table."""
    with open(out_path(out_dir, "results", "lime_shared_mask.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    own = {r["img_path"]: r for r in rows if r["mask"] == "own"}
    shr = {r["img_path"]: r for r in rows if r["mask"] == "shared"}
    keys = sorted(own)
    scenes = sorted({int(r["scene"]) for r in rows})

    def v(table, col, ks=keys):
        return np.array([float(table[k][col]) for k in ks])

    def block(ks):
        o_rank, s_rank = v(own, "wp_rank", ks), v(shr, "wp_rank", ks)
        o_top, s_top = v(own, "top1_on_wp", ks), v(shr, "top1_on_wp", ks)
        return {"images": len(ks),
                "pieces_mean": [round(v(own, "n_cover", ks).mean(), 2), round(v(shr, "n_cover", ks).mean(), 2)],
                "top1_on_workpiece_pct": [round(100 * o_top.mean(), 1), round(100 * s_top.mean(), 1)],
                "workpiece_rank_median": [float(np.median(o_rank)), float(np.median(s_rank))],
                "evidence_on_workpiece_mean": [round(v(own, "wp_mass", ks).mean(), 3), round(v(shr, "wp_mass", ks).mean(), 3)],
                "fidelity_mean": [round(v(own, "fidelity_r2", ks).mean(), 3), round(v(shr, "fidelity_r2", ks).mean(), 3)],
                "rank_better_same_worse": [int((s_rank < o_rank).sum()), int((s_rank == o_rank).sum()),
                                           int((s_rank > o_rank).sum())],
                "top1_gained_lost": [int(((s_top == 1) & (o_top == 0)).sum()), int(((s_top == 0) & (o_top == 1)).sum())]}

    summary = {"model": model_name, "scenes": scenes, "all": block(keys),
               "per_scene": {sc: dict(block([k for k in keys if int(own[k]["scene"]) == sc]),
                                      reference=own[next(k for k in keys if int(own[k]["scene"]) == sc)]["reference"])
                             for sc in scenes},
               "environment": env.info()}
    with open(out_path(out_dir, "results", "lime_shared_mask_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    def show(name, b):
        print(f"{name}  ({b['images']} images)")
        print(f"  {'':34} {'own mask':>10} {'shared mask':>12}")
        for label, key, fmt in [("pieces covering the workpiece", "pieces_mean", "{:.2f}"),
                                ("top-1 on the workpiece", "top1_on_workpiece_pct", "{:.0f}%"),
                                ("workpiece rank (median)", "workpiece_rank_median", "{:.0f}"),
                                ("evidence on the workpiece", "evidence_on_workpiece_mean", "{:.2f}"),
                                ("fidelity R2", "fidelity_mean", "{:.2f}")]:
            a, c = b[key]
            print(f"  {label:34} {fmt.format(a):>10} {fmt.format(c):>12}")
        bt, sm, wr = b["rank_better_same_worse"]
        print(f"  workpiece rank with the shared mask: better in {bt}, same in {sm}, worse in {wr} images")
        g, l = b["top1_gained_lost"]
        print(f"  top-1 on the workpiece: gained in {g}, lost in {l} images")

    show("ALL SCENES", summary["all"])
    for sc in scenes:
        show(f"scene {sc} (reference mask: {summary['per_scene'][sc]['reference']})", summary["per_scene"][sc])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    o_rank, s_rank = v(own, "wp_rank"), v(shr, "wp_rank")
    ax = axes[0]
    ax.scatter(o_rank, s_rank, s=28, color="#2a78d6", alpha=0.75, edgecolors="white")
    lim = [0.8, max(o_rank.max(), s_rank.max()) * 1.3]
    ax.plot(lim, lim, color="black", lw=1, ls="--")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="workpiece rank with its own superpixels",
           ylabel="workpiece rank with the shared mask", title="workpiece rank (1 = top-1)\nbelow the line = better with the shared mask")
    o_mass, s_mass = v(own, "wp_mass"), v(shr, "wp_mass")
    ax = axes[1]
    ax.scatter(o_mass, s_mass, s=28, color="#eb6834", alpha=0.75, edgecolors="white")
    ax.plot([0, 1], [0, 1], color="black", lw=1, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="own superpixels", ylabel="shared mask",
           title="share of the evidence on the workpiece\nabove the line = better with the shared mask")
    ax = axes[2]
    x = np.arange(len(scenes) + 1)
    names = [f"scene {sc}" for sc in scenes] + ["all"]
    blocks = [summary["per_scene"][sc] for sc in scenes] + [summary["all"]]
    ax.bar(x - 0.2, [b["top1_on_workpiece_pct"][0] for b in blocks], 0.4, color="#9aa7b8", label="own superpixels")
    ax.bar(x + 0.2, [b["top1_on_workpiece_pct"][1] for b in blocks], 0.4, color="#2a78d6", label="shared mask")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30)
    ax.set(ylim=(0, 105), ylabel="% of images", title="top-1 superpixel on the workpiece")
    ax.legend(loc="lower right")
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle(f"One superpixel mask per scene vs. own superpixels - {model_name}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = out_path(out_dir, "figures", "lime_shared_mask.png")
    fig.savefig(path, dpi=100)
    plt.show()
    plt.close(fig)
    print(f"Saved {rel(path)}")
    return summary


def show_shared_mask(out_dir):
    """Shows the saved per-scene figures. Nothing is recomputed."""
    folder = os.path.join(out_dir, "figures", "shared_mask")
    for name in sorted(os.listdir(folder)):
        img = plt.imread(os.path.join(folder, name))
        fig = plt.figure(figsize=(18, 18 * img.shape[0] / img.shape[1]))
        plt.imshow(img)
        plt.axis("off")
        plt.show()
        plt.close(fig)
