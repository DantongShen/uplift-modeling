# Methodology and Experiment Design

Transferable lessons about measurement, experiment design, and data discipline from `07_privacy_constraints.ipynb`. These are not notebook-specific results; they generalize across uplift modeling and causal inference work.

---

## 1. Ablation: the ground-truth judge of feature value

**Ablation = remove a component, retrain, and measure how much overall performance drops. The drop is the component's true contribution.**

```
Want to know f8's contribution?
→ Train with f8, measure Qini
→ Train without f8, measure Qini
→ The difference is f8's real value
```

Why ablation is the arbiter: its score comes from **real labels** (Qini on the held-out test set), an external judge. Importance scores and score based group comparisons (such as the KS statistic between predicted deciles, since removed) come from the model's own behavior (the model grading itself).

Two flavors used in the notebook (light config: 150K training rows, 50 trees, where all 12 features give Qini 0.0564):
- **Solo test**: train on the feature(s) alone; measures standalone signal. f8+f2 alone: Qini 0.0364. f3 alone: 0.0696, about as high as all 12 features together (0.0565); the difference is within the single fit noise band (two fits must differ by about 0.0135 to count).
- **Removal test**: train on everything else; measures marginal contribution. Removing f8/f2 changes Qini from 0.0564 to 0.0502 under the light config (within noise) and from 0.0862 to 0.0868 at full scale with matched settings (+0.8%): no measurable cost.

---

## 2. Reliance ≠ Value (two rulers measuring the same task)

Two ways to ask "is feature X important for uplift ranking?":

```
Ruler 1: ask the model what it uses (split importance in the outcome model)
  f2 ranks 1st (343 splits), f8 4th (233), f3 6th (87)

Ruler 2: ablation with real labels
  f3 alone:      Qini 0.0696  (best single feature; all 12 at light config: 0.0565)
  f8 + f2 alone: Qini 0.0364
```

Same task, two rulers, different readings; one ruler is broken. Ruler 1 measures *reliance* (how much the model leans on a feature); only Ruler 2 measures *value* (what the feature actually contributes). A model can lean heavily on features that contribute much less than their reliance suggests.

Hiring analogy: "who gets called on most in meetings" (reliance) vs "does revenue drop when they take a month off" (value). The loudest presenter may contribute nothing to sales.

---

## 3. Response model ≠ uplift model (two different tasks)

This explains *why* the model relies most on features of limited uplift value. It is the mechanism behind Lesson 2's disconnect, but it is a separate lesson about **tasks**, not rulers:

```
Task A: who will visit?          f8/f2: ROC AUC = 0.940 (excellent)
Task B: whom does the ad change? f8/f2: Qini    = 0.0364 (weak)
```

Per feature (notebook 07, Experiment B, light config, single fits):

```
feature  visit rank  uplift rank
f8           1           5
f2           2           3
f0           4           2
f3           6           1
```

The same feature can ace one task and do only moderately on the other. The two tasks are not unrelated: across all 12 features the visit AUC and the uplift Qini are moderately correlated (Spearman 0.64), because features with no visit signal (f1, f4, f5, f7, f10, f11) also carry little uplift signal. The disconnect is at the top: the best visit predictors are not the best uplift features. Neighbouring single features differ by less than the noise band, so only the large gaps (f8 + f2 vs f3, 0.033) should be read. Outcome signal is not uplift signal: high-visit-probability users include Sure Things, whom the ad doesn't change.

**The causal chain connecting Lessons 2 and 3:**

```
f8/f2 carry strong OUTCOME signal (Task A strength)
→ X-Learner's first-stage μ models are outcome predictors,
  so they spend their splits on f8/f2 (reliance emerges)
→ but Task-A strength doesn't transfer to Task B (value is limited)
→ Ruler 1 reports the reliance as "importance" → misdiagnosis
→ only ablation (Ruler 2) catches it
```

This is the field's founding lesson (response models are not uplift models) replayed at the individual-feature level.

---

## 4. Circular measurement

Any analysis of the form **"cut groups by the model's own scores → analyze the inputs"** measures the model's behavior, not the world.

- Case: KS between top/bottom uplift deciles gave f8 a score of 0.999 because the deciles were cut on a score that f8 drives. The result is true by construction, not a discovery.
- Extra wrinkle found in the data: importance rank and KS rank disagreed (f0: importance #2, KS 0.82; f8: importance #3, KS 0.999), so KS didn't even measure reliance cleanly; it mixed reliance with distributional artifacts of the features.
- It was also unstable: the KS ranking changed when the outcome models were recalibrated, so it described the model, not the data.
- Outcome: KS was removed from notebooks 05 and 07 (2026-11-28). The ablation now removes features in random orders, and feature value is judged only by Qini on real labels. Old KS results are kept in `notebooks/legacy_unbalanced/` and `notebooks/pre_ks_removal/`.
- General rule: score-derived groups can describe *what the model does*; claims about *what is true* need an external judge (real labels).

---

## 5. Regime-dependent conclusions (a claim that did not survive)

**The earlier claim:** the same intervention reverses direction under different conditions. With the uncalibrated models (`is_unbalance=True`), removing f8/f2 seemed to help under the light config (peak about +10%, within the noise band) and to hurt at full scale (−2.2%). The story was that under constrained capacity, outcome dominant features crowd out uplift signal.

**After the calibration fix (note 11):**

```
Remove f8/f2 under light config (150K rows, 50 trees):     Qini 0.0564 → 0.0502  (within noise: threshold ≈ 0.0135)
Remove f8/f2 under full config (full data, 200 trees, same settings as baseline):  Qini 0.0862 → 0.0868  (+0.8%)
```

Removal makes no measurable difference in either regime. There is no reversal and no harm, so the outcome dominance hypothesis is not supported; f8 and f2 simply add little uplift signal beyond the other features. The old pattern came from distorted outcome models plus noise.

A second correction came from an outside review: an intermediate version reported a 3.0% full scale loss (0.0862 → 0.0836), but the 10 feature model had 100 trees against the baseline's 200. With matched settings the loss vanished. Lessons:

- A regime-dependent story built on single fits inside the noise band is a hypothesis, not a finding. Here it disappeared once a shared component was fixed.
- An "improvement" discovered on a subsample or light config must be revalidated at full scale before acting on it. This still holds.
- In a removal test, everything except the removed features must match the baseline (tree count, learning rate, seed). A capacity mismatch can masquerade as a feature effect.
- What does survive for privacy: losing the strongest *outcome* features costs nothing measurable. The larger risk is losing the few features that carry *uplift* signal (f3 alone reaches Qini 0.0696, while f11 alone gets 0.0035).

---

## 6. Noise vs Bias: two different diseases

When an estimate degrades, always ask: **wider or crooked?**

```
NOISE (variance): estimate fluctuates around the truth; CIs widen as
  samples shrink, but the expectation stays correct.
  → Random subsampling, lossless aggregation. Cure: more data.

BIAS: estimate is systematically wrong in one direction; repeating the
  measurement never fixes it.
  → Threshold censoring (MNAR): low-visit cohorts are dropped
    systematically; the control arm (lower base rate) loses more cohorts,
    inflating its estimated rate faster → ATE is pushed DOWN
    (k=50, t=5: ATE 0.0103 → 0.0026, a 75% downward bias with 91% data
    loss; at 10% scale the same setting reversed the sign).
  Cure: more data does NOT help; the missingness mechanism must be modeled.
```

The privacy-relevant punchline: aggregation adds noise; threshold censoring adds bias. They are different in kind, and the second is worse: it can make an effective ad campaign measure as harmful.

---

## 7. Controls: the universal adjudication tool

The question a control answers: **"is the pattern caused by my specific intervention, or would anything produce it?"**

- The KS-ordered ablation rose then collapsed; this was meaningless until random removal orders showed what "any ordering" produces. The random orders turned out to be the better design, and they are now the main ablation.
- Pair with a variance baseline (Experiment A: refit the same config with different seeds) to establish the error bar first; only differences exceeding it deserve interpretation.
- Some noise sources are hidden. The five 12-feature fits in the random-order ablation use identical features and still score 0.0550 to 0.0577, only because the columns are in a different order (LightGBM breaks split ties by column position). A no-op change gave a free estimate of the noise floor (about 0.003).
- Deep symmetry with the project itself: no control group → no incrementality; no control ordering → no evidence the KS ordering means anything. Same logic, different scale.

---

## 8. Cross-file data alignment: position is fragile, keys are identity

**The incident:** scores.parquet was saved from notebook 3's split with a reset RangeIndex. Notebook 7 re-split with different stratification and reset again. Same positions now pointed to different users. Applying masks across the two frames silently mixed unrelated people, and every feature KS collapsed to ≈ 0 (the exact signature of random grouping).

- pandas raises no error: when index label sets match, alignment "succeeds"; the row correspondence is just silently wrong.
- Rules:
  1. Pass row-level data across notebooks with an explicit stable key (row_id); join by key, never by position.
  2. Keep a permanent smoke alarm: e.g., KS of the uplift score itself between top/bottom groups must be ≈ 1.0 by construction. If it isn't, alignment is broken.
  3. Learn the noise signature: "everything ≈ 0 / pure noise" in a derived analysis often means broken alignment upstream, not a real null result.

---

## 9. Measurement honesty annotations (cheap to write, expensive to skip)

Every reported number should carry its trust boundary. Examples used:

- "Single random partition per (k, t); high-censoring estimates carry partition-to-partition variability."
- "Random subsampling ignores opt-in selection bias; results are a lower bound on measurement damage."
- "Large-sample p-values are uninformative; compare statistics directly."
- "Survivor-bias artifact; do not read as recovery" (k=100, t=10).
- "Single fit per configuration; read the 3% gap as directional."

These one-liners are what separate a research memo from a demo notebook.

---

## 10. Scale effects on model comparison: who benefits most from more data

> **Update after the calibration fix (see note 11).** All numbers in this section were produced with `is_unbalance=True`, which damaged the T-Learner far more than the X-Learner. After the fix, at 50% scale, the T-Learner reaches Qini AUC 0.0899 and the X-Learner 0.0862, a statistical tie. The 10% scale runs have not been redone, so the scaling comparison below is no longer like for like, and the explanation that the X-Learner "handles imbalance structurally" is unverified on this data. Most of the old gap was reweighting damage to the T-Learner. The section is kept as a record of the earlier reasoning.

When both models improve at larger scale, the asymmetry in improvement is the signal worth reading — not the improvement itself.

**Observation:** scaling from 10% to 50% of the Criteo dataset raised T-Learner Qini AUC by 53% (0.0380 → 0.0581) but X-Learner by only 12% (0.0760 → 0.0853). Both models improved; the relative advantage of X-Learner shrank from ~2x to 47%.

**Why T-Learner improved more:**

T-Learner trains two independent models: one on treated users (~85% of training data), one on control users (~15%). At 10% scale the control model trains on only ~168K rows; at 50% scale it gets ~838K — a 5x jump in the weakest component. The control model was the bottleneck, and more data relieved it directly.

X-Learner's pseudo-effect formulation buffers the small-control-group problem by borrowing information across groups in Stage 2. It was therefore less bottlenecked at 10% scale and improved less when the bottleneck eased.

**The general pattern:**

```
Under data constraints:
  X-Learner advantage is larger (it handles imbalance structurally)

As data grows:
  T-Learner catches up faster (its bottleneck — small control arm — is directly relieved)
  X-Learner improvement is more modest (it was already partially shielded)
```

**Why the metric also changes with test set size:**

More test users means a more precisely estimated Qini AUC. At 279K test users the curve estimate is noisier; at 1.4M it is tighter. Some fraction of the apparent improvement from 10% to 50% is reduced noise in the metric estimate, not purely better model quality. The two effects cannot be separated cleanly without fixing one while varying the other.

---

## 11. Class reweighting breaks estimators that subtract probabilities

**The incident:** every outcome model (both T-Learner arms and the X-Learner outcome models) was trained with LightGBM `is_unbalance=True`. That setting upweights positives by roughly the negative to positive ratio, which multiplies each model's predicted odds by that factor:

```
p' = w·p / (1 − p + w·p)
```

Two consequences for uplift:

1. The distortion is nonlinear in the baseline rate, so a difference of two distorted probabilities is not a monotone function of the true uplift. Ranking breaks, not just scale.
2. Each arm gets its own weight from its own class ratio (control visits less, so w ≈ 25 vs ≈ 20 for treatment). The subtraction is biased systematically.

**Before vs after (50% scale, same split, hyperparameters and bootstrap):**

```
                         is_unbalance=True     is_unbalance=False
T-Learner Qini AUC       0.0581                0.0899
X-Learner Qini AUC       0.0856                0.0862
X vs T gap               X ahead, CIs apart    tie, CIs overlap
Mean predicted uplift    T 0.0045, X 0.117     T 0.0073, X 0.0073
Decile calibration Σz²   T 3,860, X 90,043     T 21.5, X 19.5   (≈10 if calibrated; source: notebook 08)
```

The X-Learner's ranking largely survived (plausibly because the effect regressors smooth over the distortion; not verified), but its values were inflated roughly 10 to 100 times depending on the decile (Stage 2 pseudo-effects `µ_t(x) − Y_c` used an inflated `µ_t`, and that term gets about 85% of the final weight). The T-Learner subtracts the distorted probabilities directly, so its ranking was damaged. The reported 47% X-Learner advantage was mostly this artifact.

**Lessons:**

- Class weighting, `is_unbalance` and resampling tricks are for classification at a threshold. Whenever a model's output is used as a value (subtracted, summed, multiplied by a price), it must be a calibrated probability. Check a reliability curve before using it.
- With millions of rows, a 4.7% positive rate is not "imbalanced" in any sense that hurts a GBM trained on log loss.
- A model comparison is only as fair as the shared plumbing. A flaw in a common component can damage the competitors unequally and manufacture a winner.
- Rank based metrics (Qini, AUUC) can hide calibration failures. Always pair them with a value check: mean predicted uplift vs an ATE, and predicted vs observed uplift by decile.

---

## 12. Check the benchmark, not just the model (open item, unverified)

After the fix, both models average 0.0073 predicted uplift against a naive ATE of 0.0103. A quick propensity check suggested the naive ATE might be inflated (propensity AUC 0.509; inverse propensity weighted ATE 0.0076), but that result fails a basic sanity test: 0.0076 lies outside the naive 95% CI [0.0094, 0.0112], which a randomized experiment should not produce, and the propensity signal is far too weak to cause it. The Criteo paper's C2ST also found no feature and treatment dependence (p = 0.137). The claim has been removed from the notebooks.

Lesson: when an adjustment moves an RCT estimate outside its own confidence interval, suspect the adjustment before the experiment. Checks to run before reviving it: holdout AUC of the propensity model, out of sample propensities for the weights, weight distribution, and standardized mean differences per feature.
