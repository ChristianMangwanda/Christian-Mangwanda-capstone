"""Build resnet50/resnet50_story.ipynb (reads saved results only). Usage: python build_story_nb.py OUT.ipynb"""
import sys

import nbformat as nbf

out = sys.argv[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# From the CNN to ResNet50: everything so far

This notebook puts all the ResNet50 work in time order. Each step says what we tried, what happened, and what we
decided. It only reads saved results; nothing is trained here. The full details of each step are in its own
notebook, named at the start of each section.

## 0. How to read the scores

**AUC** is the one score we use: 0.5 means guessing, 1.0 means perfect. It is the average over the five labels
(DR, NORMAL, ODC, MH, DN).

Each fold splits the 1,489 images three ways:

| Group | Images | Role |
|---|---|---|
| Training | 1,044 | the model learns from these |
| Validation | 147 | the **practice exam**: used to make choices (which epoch to keep, which setting wins) |
| Test | 298 | the **final exam**: never seen until the end. **This is the score we report.** |

We choose with the practice exam, not the final exam. Choosing with the final exam would make it unfair, like
seeing the answer key before the exam. Every model uses the **same 5 folds and the same test images**, and every
score is the average over the 5 folds."""),
code("""from pathlib import Path
import json

import pandas as pd
from IPython.display import display

from resnet_plots import plot_progress, plot_scoreboard
from plots import REFERENCE, TEST_COLOR

HERE = Path.cwd()
CNN = HERE.parent / "baseline_cnn" / "outputs"
RES = HERE / "outputs"
FIGURES = HERE / "figures" / "story"
FOLDS = [1, 2, 3, 4, 5]

MODELS = {  # label: folder pattern of its 5 saved runs
    "Tuned CNN": CNN / "finetune/base/tuned_cnn",
    "Tuned CNN + DKA + mHC": CNN / "finetune/saved/ft_dka_mhc",
    "ResNet50 as it is": RES / "baseline/resnet50",
    "lower learning rate": RES / "round1/lr_3e-5",
    "stronger augmentation": RES / "round1/strong_aug",
    "more regularization": RES / "round1/regularized",
    "freeze first two stages": RES / "round1/freeze_2",
    "class weighting": RES / "round1/class_weighted",
    "frozen + stronger augmentation": RES / "round2/freeze_2_strong_aug",
    "frozen + 384 px images": RES / "round2/freeze_2_384",
    "+ extra training only (control)": RES / "addons/ft_control",
    "+ DKA": RES / "addons/ft_dka",
    "+ mHC": RES / "addons/ft_mhc",
    "+ DKA + mHC": RES / "addons/ft_dka_mhc",
    "+ DKA + mHC, narrower mHC": RES / "addon_round1/ft_dka_mhc_w64",
    "+ DKA + mHC, lower add-on learning rate": RES / "addon_round1/ft_dka_mhc_lr1e-4",
    "+ DKA + mHC, frozen ResNet": RES / "addon_round1/ft_dka_mhc_frozen",
    "+ DKA + mHC, from the ImageNet start": RES / "addon_round1/dka_mhc_imagenet",
    "+ DKA + mHC, frozen ResNet + narrower mHC": RES / "addon_round2/ft_dka_mhc_frozen_w64",
}
ALIASES = {"Tuned ResNet50": "frozen + stronger augmentation"}


def load(label, fold):
    m = json.loads((Path(f"{MODELS[label]}_fold{fold}_seed42") / "metrics.json").read_text())
    return {"config": label, "fold": fold, "test_auc": m["test_macro_auc"], "validation_auc": m["best_validation_macro_auc"],
            **m["test_auc_by_class"]}


runs = pd.DataFrame([load(label, f) for label in MODELS for f in FOLDS])
for alias, label in ALIASES.items():
    runs = pd.concat([runs, runs[runs["config"] == label].assign(config=alias)])


def step(labels, chosen=None):
    \"\"\"One table per step: the final exam (test AUC) first; the chosen version is marked.\"\"\"
    part = runs[runs["config"].isin(labels)]
    table = part.groupby("config").agg(test=("test_auc", "mean"), DN=("DN", "mean"),
                                       validation=("validation_auc", "mean")).loc[labels]
    table.insert(0, "decision", ["✓ chosen" if label == chosen else "" for label in labels])
    table = table.rename(columns={"test": "final exam: test AUC", "DN": "test AUC on DN (hardest label)",
                                  "validation": "practice exam: validation AUC"})
    display(table.style.format(precision=3, subset=list(table.columns[1:])))"""),

md("""## 1. Where we started: the CNN
*(details: `baseline_cnn/finetune_dka_mhc.ipynb`, `baseline_cnn/finetune_rerun_saved.ipynb`)*

Our own CNN, trained from scratch, reached **0.904** after tuning. The DKA and mHC papers add their parts to a model
that is **already trained** and then train a little more. We did the same: we inserted DKA + mHC into the trained
CNN and fine-tuned it. That raised the CNN to **0.910**, our best CNN. These two numbers are what the ResNet50 has to beat."""),
code("""step(["Tuned CNN", "Tuned CNN + DKA + mHC"], chosen="Tuned CNN + DKA + mHC")"""),

md("""## 2. ResNet50 as it is (Nov 19)
*(details: `resnet50_baseline.ipynb`)*

**Decision before starting.** None of the papers (DKA, mHC, MuReD) released a ResNet50 trained on this data. So we
started from the standard ResNet50 pretrained on ImageNet (millions of everyday photos). It stands on its own, with
its own standard recipe, not the CNN's settings: 224 × 224 images, flips, rotation and crop, a learning rate of
0.0001, up to 50 epochs. Only the data and the score are shared with the CNN.

**Result.** With no tuning at all, ResNet50 scored **0.919**, already above the best CNN (0.910). Its weakness:
it **memorizes**. It scores about 1.00 on its own training images within 10–15 epochs."""),
code("""step(["ResNet50 as it is", "Tuned CNN + DKA + mHC", "Tuned CNN"])"""),

md("""## 3. Tuning the ResNet, round 1 (Nov 20)
*(details: `resnet50_tuning_round1.ipynb`)*

Five single changes, each aimed at memorization: a lower learning rate, stronger augmentation, more regularization,
freezing the first two stages (the stem and layer1 keep their ImageNet weights), and class weighting.

**Decision: freeze the first two stages.** It scored best on the practice exam and beat the as-is model on all 5
folds there. On the final exam, no change moved the score much (0.907–0.922)."""),
code("""step(["ResNet50 as it is", "lower learning rate", "stronger augmentation", "more regularization",
      "freeze first two stages", "class weighting"], chosen="freeze first two stages")"""),

md("""## 4. Tuning the ResNet, round 2 (Nov 20)
*(details: `resnet50_tuning_round2.ipynb`)*

Two changes on top of the frozen model: stronger augmentation (round 1's runner-up), and larger 384 × 384 images
(the MuReD paper used 384).

**Decision: frozen + stronger augmentation. This is the tuned ResNet50, at 0.924.** It scored best on the practice
exam and lifted DN, the hardest label, to 0.889. The 384 px version did slightly better on the final exam, but
worse on the practice exam, so it was not chosen. The scores had stopped moving (everything sat between 0.916 and 0.926),
so we locked this model and moved on."""),
code("""step(["freeze first two stages", "frozen + stronger augmentation", "frozen + 384 px images"],
     chosen="frozen + stronger augmentation")"""),

md("""## 5. Adding DKA and mHC to the tuned ResNet50 (Nov 20)
*(details: `resnet50_dka_mhc.ipynb`)*

The same method that helped the CNN. We start from the trained tuned ResNet50 and insert DKA (between layer3 and
layer4), mHC (after pooling), or both. Each part starts as "no change", so the model first predicts exactly like the
tuned ResNet50. Then we train up to 40 more epochs: the new parts learn at 0.001, the ResNet 100× slower. A
**control** gets the same extra training with nothing added, so it shows what extra training alone does.

**Result: no gain.** DKA + mHC scored 0.919, below the tuned ResNet50 (0.924). mHC on its own was worse (0.911), and
DKA on its own made almost no difference. Extra training alone (the control) reached 0.929, but the practice exam
did not single it out, so that small gain is possible, not proven."""),
code("""step(["Tuned ResNet50", "+ extra training only (control)", "+ DKA", "+ mHC", "+ DKA + mHC"])"""),

md("""## 6. Tuning ResNet50 + DKA + mHC, two rounds (Nov 20)
*(details: `resnet50_dka_mhc_tuning_round1.ipynb`, `resnet50_dka_mhc_tuning_round2.ipynb`)*

We tried to make DKA + mHC work on the ResNet. Round 1 had four single changes: a narrower mHC (fewer new weights),
a lower learning rate for the add-ons, a frozen ResNet so only the add-ons learn, and training the add-ons from the
ImageNet start. Round 2 combined the two best on the practice exam: frozen ResNet + narrower mHC.

**Result: none beat the tuned ResNet50 (0.924).** The best only tied it. Almost every version scored higher than the
tuned ResNet50 on the practice exam, but not on the final exam. The add-ons were fitting the 147 practice images, not learning something new.

**Decision: stop.** DKA + mHC help the CNN but not the ResNet50. A likely reason: the CNN learned from our images
alone and had room to improve. The ResNet50 starts from millions of ImageNet photos, so the add-ons have little to
add and mostly memorize our small data set."""),
code("""step(["Tuned ResNet50", "+ DKA + mHC", "+ DKA + mHC, narrower mHC", "+ DKA + mHC, lower add-on learning rate",
      "+ DKA + mHC, frozen ResNet", "+ DKA + mHC, from the ImageNet start", "+ DKA + mHC, frozen ResNet + narrower mHC"])"""),

md("""## 7. Where we are now

**The story in one chart.** The final exam score at each milestone, in time order. Grey is the CNN; green is the
ResNet50. The dashed line is the best CNN."""),
code("""def avg(label, column="test_auc"):
    return runs.loc[runs["config"] == label, column].mean()

MILESTONES = [("Tuned CNN", "Tuned CNN", False), ("Tuned CNN\\n+ DKA + mHC", "Tuned CNN + DKA + mHC", False),
              ("ResNet50\\nas it is", "ResNet50 as it is", True), ("Tuned\\nResNet50", "Tuned ResNet50", True),
              ("Tuned ResNet50\\n+ DKA + mHC", "+ DKA + mHC", True)]
plot_progress([(name, avg(label), resnet) for name, label, resnet in MILESTONES],
              "Final exam: test AUC at each milestone", "Test AUC (average of 5 folds)",
              (avg("Tuned CNN + DKA + mHC"), "best CNN"), path=FIGURES / "7_progress_test.png");"""),
md("""**DN, the hardest label**, at the same milestones. The ResNet50 improved it the most."""),
code("""plot_progress([(name, avg(label, "DN"), resnet) for name, label, resnet in MILESTONES],
              "Final exam: DN test AUC at each milestone", "DN test AUC (average of 5 folds)",
              (avg("Tuned CNN + DKA + mHC", "DN"), "best CNN"), path=FIGURES / "7_progress_dn.png");"""),
md("""**Everything we tried, on one page.** Every version from every step, in time order, scored on the final exam.
Filled green is the version we chose at that step. Hollow grey is a version we did not choose. In steps 5 and 6
nothing was chosen, because no add-on beat the tuned ResNet50."""),
code("""SCOREBOARD = [
    ("1. The CNN", ["Tuned CNN", "Tuned CNN + DKA + mHC"], "Tuned CNN + DKA + mHC"),
    ("2. ResNet50 as it is", ["ResNet50 as it is"], "ResNet50 as it is"),
    ("3. Tuning round 1", ["lower learning rate", "stronger augmentation", "more regularization",
                           "freeze first two stages", "class weighting"], "freeze first two stages"),
    ("4. Tuning round 2", ["frozen + stronger augmentation", "frozen + 384 px images"], "frozen + stronger augmentation"),
    ("5. Add DKA / mHC", ["+ extra training only (control)", "+ DKA", "+ mHC", "+ DKA + mHC"], None),
    ("6. Tune DKA + mHC", ["+ DKA + mHC, narrower mHC", "+ DKA + mHC, lower add-on learning rate",
                           "+ DKA + mHC, frozen ResNet", "+ DKA + mHC, from the ImageNet start",
                           "+ DKA + mHC, frozen ResNet + narrower mHC"], None),
]
board = pd.DataFrame([{"step": title, "label": label.replace("+ DKA + mHC, ", "") if title.startswith("6") else label,
                       "value": avg(label), "chosen": label == chosen}
                      for title, labels, chosen in SCOREBOARD for label in labels])
plot_scoreboard(board, [(avg("Tuned CNN + DKA + mHC"), "best CNN", REFERENCE, ":"),
                        (avg("Tuned ResNet50"), "tuned ResNet50", TEST_COLOR, "--")],
                "Everything we tried, in time order", "Test AUC (average of 5 folds).  Filled = chosen at that step",
                path=FIGURES / "7_everything.png");"""),
md("""### Timeline of decisions

| Date | What we did | Final exam (test AUC) | Decision |
|---|---|---|---|
| Oct 22 – Nov 5 | Tuned the CNN, then fine-tuned DKA + mHC onto it | 0.904 → 0.910 | Best CNN: tuned CNN + DKA + mHC |
| Nov 19 | Checked the papers for a ResNet50 trained on this data | — | None exists; start from ImageNet, with its own recipe |
| Nov 19 | ResNet50 as it is | 0.919 | Already beats the best CNN; tune it |
| Nov 20 | Tuning round 1: five single changes | 0.907–0.922 | Freeze the first two stages |
| Nov 20 | Tuning round 2: stronger augmentation, 384 px images | 0.924 | **Tuned ResNet50** = frozen + stronger augmentation |
| Nov 20 | Fine-tuned DKA, mHC, and both onto the tuned ResNet50 | 0.911–0.926 (control 0.929) | No gain; try to tune DKA + mHC |
| Nov 20 | Tuned DKA + mHC: five more versions | 0.909–0.924 | Stop: DKA + mHC do not help the ResNet50 |

### Summary

- **Best model: the tuned ResNet50, at 0.924** on the final exam. The best CNN reached 0.910. On DN, the hardest
  label, it reaches 0.889, against 0.823 for the best CNN.
- **DKA + mHC helped the CNN (0.904 → 0.910) but not the ResNet50.** We tried eight versions on the ResNet, and none beat
  the plain tuned ResNet50.
- **A lesson from the add-on runs:** with only 147 practice images, a model can score well on the practice exam by
  luck. The final exam is what counts.
- **Caveat:** every result uses one random seed (42).

**Ready to say to the advisor:** *"I started a ResNet50 from ImageNet, since no paper released one trained on our
data. Untuned, it already beat our best CNN (0.919 vs. 0.910). Two tuning rounds, freezing the first two stages and
stronger augmentation, brought it to 0.924, and DN improved from 0.82 to 0.89. Then I added DKA and mHC the same way
that helped the CNN, and tuned them in five more versions. None beat the plain tuned ResNet50. They raised the
validation score but not the test score. So DKA and mHC help a CNN trained from scratch, but not a pretrained
ResNet50, which already has strong features. My best model is the tuned ResNet50 at 0.924."*"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, out)
print("wrote", out)
