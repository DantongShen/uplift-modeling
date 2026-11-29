# Incremental Ad Targeting with Causal Machine Learning

Estimating individual-level incremental treatment effects for ad targeting using causal ML meta-learners.

## Motivation

Standard ad targeting optimizes for predicted conversion probability. The problem: the highest-converting users are often **sure things** who would have bought regardless of seeing an ad. Targeting them wastes budget without generating incremental lift.

Uplift modeling reframes the question from "who will convert?" to "who will convert *because* of the ad?" Under Apple's ATT framework, user-level cross-app attribution is largely unavailable, making incrementality the primary signal across the iOS advertising ecosystem.

## Dataset

[Criteo Uplift Modeling Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/): ~14M rows, 12 anonymized features, binary treatment/visit/conversion labels.

- Target: `visit` (visit rate ~4.7%, more signal than conversion at 0.29%)
- Treatment ratio: 85% treated / 15% control
- This project uses a 50% stratified sample (~7M rows); 80/20 train/test split gives ~5.6M train, 1.4M test

The paper releases two datasets: **CRITEO-UPLIFTv2** (real RCT data, used here) and **CRITEO-ITE** (semi-synthetic with generated response surfaces, used for PEHE benchmarking). This project uses CRITEO-UPLIFTv2.

The pipeline was first prototyped on a 10% sample (~1.4M rows) to validate the full workflow end-to-end before committing to the longer training runs. All results reported here reflect the 50% run.

## Methods

| Method | Description |
|--------|-------------|
| T-Learner | Train separate models on treatment and control groups, subtract predicted probabilities |
| X-Learner | Extension of T-Learner designed for treatment/control imbalance: imputes pseudo-treatment effects across groups and models them directly |

Both learners use LightGBM with `is_unbalance=False`, so the outcome models return calibrated visit probabilities. An earlier version used `is_unbalance=True` (preserved at the git tag `pre-calibration-fix`); notebook 8 documents why that was wrong for uplift and what changed.

## Project Structure

```
uplift-modeling/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_tlearner.ipynb
│   ├── 03_xlearner.ipynb
│   ├── 04_evaluation.ipynb
│   ├── 05_robustness_insight.ipynb
│   ├── 06_business_impact.ipynb
│   ├── 07_privacy_constraints.ipynb
│   └── 08_calibration_comparison.ipynb
├── images/
├── models/
└── notes/
    ├── concepts.md
    └── methodology.md
```

Results from the earlier `is_unbalance=True` version are preserved at the git tag [`pre-calibration-fix`](https://github.com/DantongShen/uplift-modeling/tree/pre-calibration-fix).

## Results

**EDA (notebook 1)**
- Observed ATE by treatment assignment: 0.0103 (intention-to-treat)
- Observed difference by exposure (exposed vs control): 0.3763. This is NOT a causal estimate: exposure is non-random (winning the RTB auction correlates with user intent), so it is inflated by selection bias. The valid causal estimate is the ITT ATE (0.0103); the exposure figure illustrates why exposure cannot serve as the treatment variable.

**T-Learner (notebook 2)**
- Trained on ~5.6M rows (treatment: ~4.75M, control: ~839K); 80/20 train/test split
- Two separate LGBMClassifier models; uplift score = P(visit | T=1) − P(visit | T=0)
- Mean predicted uplift 0.0073 vs observed ATE 0.0103

**X-Learner (notebook 3)**
- Implemented via `causalml` `BaseXClassifier` with LGBMClassifier (outcome) and LGBMRegressor (effect)
- Propensity passed as constant ~0.85 (RCT assumption, T ⊥ X)
- Mean predicted uplift 0.0073, the same as the T-Learner; the two score distributions are similar in shape, but their user rankings differ (Spearman 0.61)

**Evaluation (notebook 4)**

| Metric | T-Learner | X-Learner |
|---|---|---|
| Qini AUC | 0.0896 | 0.0862 |
| AUUC | 0.0351 | 0.0338 |
| Incremental visits at top 20% | 9,732 | 9,532 |
| Decile 1 observed lift | 0.0603 | 0.0606 |

The two learners perform about the same. The T-Learner is about 4% ahead on Qini AUC and AUUC, the Qini curves nearly overlap, and both concentrate most of the uplift in the top 10 to 20% of ranked users (decile 1 lift is about 6x the ATE). Qini AUC and AUUC measure the same ranking on different scales, so compare each only across models, not with each other.

![Qini Curve](images/qini_curve.png)

![Uplift by Decile](images/uplift_by_decile.png)

**Robustness & Insight (notebook 5)**

| Metric | Model | Mean | 95% CI |
|---|---|---|---|
| Qini AUC | T-Learner | 0.0899 | [0.0812, 0.0996] |
| Qini AUC | X-Learner | 0.0862 | [0.0779, 0.0949] |
| AUUC | T-Learner | 0.0352 | [0.0318, 0.0390] |
| AUUC | X-Learner | 0.0338 | [0.0307, 0.0371] |

Stratified bootstrap (500 resamples, treatment/control resampled separately to preserve the 85/15 split). Because both models are scored on the same resamples, the proper test is the paired difference: T minus X is +0.0037 Qini AUC (95% CI [−0.0037, +0.0108]) and +0.0014 AUUC (CI [−0.0015, +0.0042]). Both intervals include zero, so the learners are statistically tied; the X-Learner is kept as the primary model for the downstream analyses. Each learner is fit once, so these intervals reflect test set variation only, not retraining variation.

Persuadables profiling (top 10% vs bottom 10% by X-Learner uplift, 139,796 users each): on four features (f2, f3, f8, f9), low uplift users almost always sit at a single value shared by a large share of all users (89% to 99% of them, vs 1% to 23% of persuadables). Users at that common value on all four features (45% of the test set) show almost no uplift (0.0003), while users at none of them (7%) show 0.085, about 8x the average.

![Bootstrap CI](images/qini_bootstrap_ci.png)

![Persuadables Profile](images/persuadables_profile.png)

**Business Impact (notebook 6)**

Budget efficiency at small targeting fractions (Qini scale, X-Learner vs random):

| Budget | Uplift targeting | Random | Ratio |
|---|---|---|---|
| 1% of users | 1,893 incr. visits | 123 | 15x |
| 10% of users | 7,326 incr. visits | 1,229 | 6x |

Budget savings to reach the same incremental visit threshold (Qini scale):

| Threshold | Uplift budget | Random budget | Saving |
|---|---|---|---|
| 50% of ceiling | 7% | 50% | 43pp |
| 80% of ceiling | 22% | 80% | 58pp |
| 95% of ceiling | 56% | 95% | 39pp |

Profit-aware targeting at c/v = 0.05 (AUUC scale, normalized units with v = 1):

| Policy | Users targeted | Profit |
|---|---|---|
| Random (10%) | 10% | −5,544 |
| Top-10% | 10% | +1,480 |
| Best top-k cutoff (chosen on test set) | 4% | +2,458 in sample, ≈ 2,060 held out |
| Rule: predicted uplift > c/v | 4.2% | +2,528 |

The best cutoff is chosen on the test set, so its in-sample profit is optimistic: choosing it on one random half and scoring on the other (20 splits) gives about 2,060, and the chosen cutoff varies from 3% to 8%. The direct rule "target if predicted uplift > c/v" needs no tuning, matches the best possible cutoff on held-out halves, and earns 2,528 on the full test set (e.g. v = $50 → ~$126,000). That rule is only usable because the scores are close to calibrated. The optimal fraction expands to 25% at c/v = 0.01, shrinks to the top 1% at c/v = 0.10, and no fraction is profitable at c/v ≥ 0.15. With T-Learner scores the decision is essentially the same.

![Budget Simulation](images/budget_simulation.png)

![Profit Curve](images/profit_curve.png)

![Sensitivity Analysis](images/sensitivity_analysis.png)

**Privacy Constraints (notebook 7)**

Three mechanisms degrade incrementality measurement differently:

| Mechanism | Effect on measurement | Verdict |
|---|---|---|
| Feature loss | Ranking holds until few features remain; then it depends on which features survive | ranking degrades when key features are lost |
| Threshold censoring | MNAR: low-conversion cohorts dropped, biasing ATE downward | aggregate estimate biased |
| Sample shrinkage | CI widens as opt-in falls; unbiased above a sample-size floor | survives above N_min |

*Feature loss.* Features are removed in five random orders (under ATT, which signals disappear is not the modeler's choice). Qini AUC stays on a plateau (0.054 to 0.060, light config) from 12 down to 4 features; below that it depends on which features survive, ranging from 0.0035 to 0.0696 with one feature left. The best visit predictors are not the best uplift features: f8 and f2 together predict visits almost as well as all 12 features (ROC AUC 0.940 vs 0.945) but reach uplift Qini of only 0.036, while f3, 6th of 12 for visit prediction, is the best single uplift feature (0.070). Across all features the two are only moderately linked (Spearman 0.64). Removing f8 and f2 has no measurable cost at full scale (Qini +0.8% with matched model settings), and f3 and f0 are within noise of each other as the strongest single features. The outcome model's split importance follows visit accuracy, so it is a poor guide to uplift value.

*Threshold censoring.* Dropping low-conversion cohorts is Missing Not At Random: the control arm (lower base rate) loses more cohorts, compressing the ATE downward. At k=50/t=5 the true 0.0103 effect measures as 0.0026 (75% bias, 91% data loss); larger cohorts (k=500) stay robust. Aggregation adds noise; censoring adds bias.

*Statistical power.* Detecting the 0.0103 effect needs N_min ≈ 26,000 users, roughly 2x a balanced experiment, since the 85/15 allocation imposes a 1.4x MDE penalty that squares into sample size. A bootstrap sweep and the analytic N_min independently bracket the same detection boundary (~1.9% opt-in); the aggregate ATE stays unbiased but becomes undetectable below it.

While these experiments simulate Apple's ATT/SKAN specifically, the degradation patterns are properties of the aggregation-plus-threshold design itself: Google's Privacy Sandbox and GDPR-driven consent regimes follow the same paradigm.

![Feature Degradation](images/feature_degradation.png)

![Threshold Censoring Bias](images/threshold_censoring_bias.png)

**Calibration Comparison (notebook 8)**

An earlier version trained the outcome models with LightGBM `is_unbalance=True`. That setting inflated predicted visit probabilities 4 to 5 times, by a different factor in each arm (4.2x treated, 5.1x control), while leaving each model's ROC AUC unchanged, so no classification metric caught it. Because uplift estimators subtract or combine these probabilities, the distortion did not cancel:

| | Old T | Old X | New T | New X |
|---|---|---|---|---|
| Mean predicted uplift (ATE 0.0103) | 0.0045 | 0.117 | 0.0073 | 0.0073 |
| Decile calibration Σz² (≈10 if calibrated) | 3,860 | 90,043 | 21.5 | 19.5 |
| Qini AUC | 0.0581 | 0.0853 | 0.0896 | 0.0862 |
| Top 1% vs random (Qini scale) | 4.8x | 12.0x | 15.8x | 15.4x |
| Peak profit at c/v = 0.05 (best top-k, in sample) | −24 | 2,151 | 2,421 | 2,458 |

The fix lifted the T-Learner's Qini AUC by 54% and left the X-Learner unchanged, so the earlier "X-Learner wins by 47%" (significant under the old setting, paired CI [−0.0399, −0.0159] for T minus X) became a statistical tie. The old X-Learner result pointed in the right direction for the business case but understated it. Lesson: rank based metrics can hide a calibration failure, so any estimator that subtracts probabilities needs a value check (mean uplift vs ATE, predicted vs observed uplift by decile).

![Outcome Model Reliability](images/calibration_reliability.png)

![Uplift Calibration by Decile](images/calibration_uplift_deciles.png)

## Tech Stack

Python · LightGBM · scikit-uplift · causalml

## Project Phases

- [x] Phase 1: EDA (`01_eda.ipynb`)
- [x] Phase 2: T-Learner (`02_tlearner.ipynb`)
- [x] Phase 3: X-Learner (`03_xlearner.ipynb`)
- [x] Phase 4: Evaluation (`04_evaluation.ipynb`)
- [x] Phase 5: Robustness & Insight (`05_robustness_insight.ipynb`)
- [x] Phase 6: Business Impact (`06_business_impact.ipynb`)
- [x] Phase 7: Privacy Constraints (`07_privacy_constraints.ipynb`)
- [x] Phase 8: Calibration Comparison (`08_calibration_comparison.ipynb`)
- [x] README & Documentation

## References

- Diemert et al. (2018). [A Large Scale Benchmark for Uplift Modeling](https://arxiv.org/pdf/2111.10106)
- [scikit-uplift docs](https://www.uplift-modeling.com/en/latest/)
- [Uber CausalML](https://github.com/uber/causalml)
- [Criteo Uplift Dataset on Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift)

## Citation

```bibtex
@inproceedings{Diemert2018,
  author = {{Diemert Eustache, Betlei Artem} and Renaudin, Christophe and Massih-Reza, Amini},
  title={A Large Scale Benchmark for Uplift Modeling},
  publisher = {ACM},
  booktitle = {Proceedings of the AdKDD and TargetAd Workshop, KDD, London, United Kingdom, August, 20, 2018},
  year = {2018}
}
```
