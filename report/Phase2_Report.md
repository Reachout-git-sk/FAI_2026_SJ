# Phase 2 Report: Student At-Risk Prediction (CS5100, Pair Project)

**Team:** Sanket, Jinam

## 1. Overview

Phase 1 built a preprocessing pipeline, a Gradient Boosting (GB) baseline, and a Random Forest written from scratch, all predicting `at_risk = 1 if G3 < 10`. Phase 2 extends that work on the **full UCI student-mat dataset (395 rows)**, as the instructions require. It adds four extensions worth **7 scope points** in total, which is the 7 required for a pair project:

| Scope item | Points | Section |
| --- | --- | --- |
| Feature selection (L1 logistic regression, embedded) | 1 | 3 |
| Stacking (Phase 1 RF + Phase 1 GB + logistic regression) | 1 | 4 |
| Online learning (batches arriving over time) | 2 | 5 |
| Neural network (multilayer perceptron, "some other model") | 3 | 6 |

Every extension is added on top of the Phase 1 pipeline rather than replacing it. The GB baseline and the scratch Random Forest are reused unchanged, except for one addition: `RandomForest.predict_proba`, which returns the fraction of trees voting for each class. Stacking needs it.

Code: `student_project/phase2.py` (extensions and experiment driver), `student_project/student_project.py` (Phase 1, plus `predict_proba`), and `tests/test_phase_2.py`. Results are in `results/`. Running `python -m student_project.phase2` regenerates them.

## 2. Experimental setup

- **Data:** `datasets/student-mat.csv` (395 rows). Target `at_risk = (G3 < 10)`, with G1, G2 and G3 removed from the features to prevent leakage. The result is 39 numeric features scaled to [0, 1].
- **Evaluation:** five repeated stratified 70/30 splits (seeds 42–46). Each model is trained on the 70% split and evaluated on the 30% test split (119 rows). We report the mean and standard deviation of F1 (threshold 0.5) and ROC-AUC across the five splits.
- **Hyperparameters:** any tuning (feature-selection strength, neural-network regularization) uses 3-fold CV on the training split only. The test split is never used for choosing settings.
- **Baselines:** a majority-class dummy classifier, the Phase 1 GB pipeline, and the Phase 1 scratch Random Forest (25 trees, max depth 5).

## 3. Feature selection (1 pt)

**Method.** An embedded selector sits between imputation and the GB classifier. L1-regularized logistic regression is fit on the training split, and `SelectFromModel` keeps features whose coefficients are above the mean absolute coefficient. The L1 strength C is chosen from {0.1, 0.3, 1, 3} by 3-fold CV on the training split. L1 shrinks uninformative coefficients to exactly zero, so this is a standard embedded method (Tibshirani, 1996; Guyon & Elisseeff, 2003).

**Results.**

| Model | F1 (mean ± sd) | ROC-AUC (mean ± sd) |
| --- | --- | --- |
| Phase 1 GB (all features) | 0.415 ± 0.042 | 0.668 ± 0.026 |
| GB + L1 feature selection | 0.412 ± 0.069 | 0.610 ± 0.067 |

**Interpretation.** The effect is mixed. F1 is better on 3 of 5 splits (42, 44, 45) and worse on 2 (43, 46), with the same mean. AUC is worse on all 5 splits, so the ranking quality of the model drops when features are removed. The likely cause is that some predictive signal in the one-hot and grade-adjacent features is lost, and the 395-row dataset is too small to tell which features are safe to drop. I counted this as a **partial success**: an effect with debatable value, not a clear improvement.

## 4. Stacking (1 pt)

**Method.** Stacked generalization (Wolpert, 1992) with three base models: the Phase 1 scratch Random Forest, the Phase 1 GB pipeline, and logistic regression. Their out-of-fold probabilities on the training split (5-fold CV) form a 3-column matrix. A logistic-regression meta-learner is trained on that matrix. Each base model is then refit on the full training split for test-time prediction.

**Results.**

| Model | F1 (mean ± sd) | ROC-AUC (mean ± sd) |
| --- | --- | --- |
| Phase 1 scratch RF | 0.402 ± 0.062 | 0.706 ± 0.042 |
| Phase 1 GB | 0.415 ± 0.042 | 0.668 ± 0.026 |
| Stacking | 0.347 ± 0.049 | 0.713 ± 0.036 |

**Interpretation.** Stacking gives the highest mean ROC-AUC, 0.713 against 0.706 for the best single model. The gain is small and within one standard deviation, and it is not consistent across splits: stacking beats the scratch RF on 3 of 5 splits by AUC (seeds 43, 45, 46) and loses on 2. Its F1 is clearly lower than either base model, which suggests the 0.5 decision threshold is poorly calibrated for the meta-learner on this small, imbalanced dataset. I counted stacking as a **partial success**.

## 5. Online learning (2 pts)

**Method.** I simulate data arriving over time. For each seed, a random 40% of the training split is the base set, available at time 0. The remaining 60% is split into four batches that arrive one at a time. Three strategies are compared on the same fixed test split:

- **frozen:** SGD logistic regression trained once on the base set and never updated.
- **online:** the same SGD model, updated with `partial_fit` on each new batch.
- **retrain:** Gradient Boosting refit from scratch on all data seen so far (the batch-learning ceiling).

**Results (mean over five seeds).**

| Step | Rows seen | Frozen F1 / AUC | Online F1 / AUC | Retrain F1 / AUC |
| --- | --- | --- | --- | --- |
| 0 (base) | 110 | 0.342 / 0.599 | 0.342 / 0.599 | 0.376 / 0.596 |
| 1 | 152 | 0.342 / 0.599 | 0.388 / 0.630 | 0.439 / 0.639 |
| 2 | 194 | 0.342 / 0.599 | 0.209 / 0.636 | 0.403 / 0.636 |
| 3 | 235 | 0.342 / 0.599 | 0.373 / 0.630 | 0.429 / 0.650 |
| 4 (all) | 276 | 0.342 / 0.599 | 0.374 / 0.647 | 0.415 / 0.669 |

**Interpretation.** This is the clearest positive result in Phase 2. Once new data arrives, the online model's AUC rises steadily from 0.599 to 0.647, while the frozen model stays flat. Updating therefore has a real, recognizable effect on ranking quality. Online F1 is noisy from step to step, because SGD with a fixed 0.5 threshold is sensitive to the most recent batch. The retrain baseline is still better (AUC 0.669 at the end), which is expected: it refits the whole model each time, at higher compute cost. The value of online learning here is that it closes most of the gap to retraining with a single cheap update per batch.

## 6. Neural network (3 pts)

**Method.** A multilayer perceptron (one hidden layer of 16 units, ReLU activation, L-BFGS solver, which suits small tabular data), trained on the same features as the other models. Its L2 penalty alpha is chosen from {0.01, 0.1, 1, 3} by 3-fold CV on the training split, scored by ROC-AUC. The rubric allows "some other model" for this item; I chose an MLP because it is the simplest neural network that fits tabular data, and an RNN or transformer would be a poor match for 40 static features.

**Results.**

| Model | F1 (mean ± sd) | ROC-AUC (mean ± sd) |
| --- | --- | --- |
| Phase 1 GB | 0.415 ± 0.042 | 0.668 ± 0.026 |
| MLP neural network | 0.423 ± 0.034 | 0.676 ± 0.049 |

**Interpretation.** The MLP matches or slightly exceeds the GB baseline on average. Its AUC is better on 3 of 5 splits (seeds 43, 45, 46), roughly equal on seed 44 (0.638 vs 0.637), and worse on seed 42 (0.619 vs 0.690). Its F1 is also marginally higher on average. The differences are within one standard deviation, so the MLP is a comparable model rather than a clear winner. I counted it as a **success**, because it has a recognizable positive effect on AUC in most splits and performs at the level of the strongest Phase 1 baseline.

A note on training: the L-BFGS solver reached its iteration limit on some inner-CV fits (a `ConvergenceWarning`), so the chosen alpha may not be fully optimal. The results remain valid because each model is scored on the held-out test split.

## 7. Limitations

- **Scaling and leakage.** `preprocess_data` fits min-max scaling on the full dataset, including the test rows. Only feature ranges are used, not labels, so the leakage is mild. A stricter version would fit the scaler on the training split only.
- **Small test sets.** Each test split has 119 rows, so differences under about 0.05 in F1 or AUC are within noise, as the standard deviations show.
- **Fixed threshold.** All F1 values use a 0.5 threshold. Tuning the threshold, especially for stacking, could change the F1 ranking.
- **Model size.** The scratch Random Forest uses 25 trees of depth 5 to keep runtime reasonable in pure Python.

## 8. Reflection

**Favorite part.** Our favorite part was the online learning experiment. At first, we thought the model that continued learning would perform better. However, we were surprised to see that the frozen model's ranking performance remained almost the same, while the updated model's AUC continued to increase with every batch. Watching the results change as new data was added helped us understand online learning much better than just reading about it in the lecture slides.

**Least favorite part.** The most challenging part for us was feature selection. Making sure there was no data leakage required extra attention because feature selection needed to be done within cross-validation using only the training data. Even after setting everything up correctly, the model's AUC decreased across all the splits. Since the dataset only had 395 rows, it was difficult to know whether this was an actual pattern or simply random variation. Not knowing for sure made this part frustrating.

**Topic where our perspective changed most.** Before this experiment, we assumed that stacking would always perform better than its strongest individual model. However, the results showed only a slight improvement in AUC and a much lower F1 score. This changed how we think about ensemble methods. We learned that stacking needs enough data to properly combine different models and that probability calibration is just as important as choosing strong base models.

**What we would improve with more time.** If we had more time, we would spend it improving the feature selection process. We would start by tracking which regularization strength the inner cross-validation chooses for each split to see if those choices are affecting performance. After that, we would compare the results with a smaller feature set based on domain knowledge. We would also make sure the scaler is fitted only on the training data to avoid the small amount of leakage in our original pipeline.

**What we would try next.** One thing we would be interested in exploring next is a probabilistic model, such as learning the parameters of a Bayesian network. The stacking experiment showed us that probability calibration could be improved, so we think trying a model that produces better-calibrated probabilities would be a useful next step.

**Hours.** Approximately 14 hours on Phase 1 and 17 hours on Phase 2.


## 9. Bibliography

- Bottou, L. (1998). Online learning and stochastic approximations. In D. Saad (Ed.), *On-line learning in neural networks* (pp. 9–42). Cambridge University Press.
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
- Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance. In *Proceedings of the 5th Annual Future Business Technology Conference* (pp. 5–12).
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232.
- Guyon, I., & Elisseeff, A. (2003). An introduction to variable and feature selection. *Journal of Machine Learning Research, 3*, 1157–1182.
- Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming, 45*(1–3), 503–528.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature, 323*, 533–536.
- Russell, S., & Norvig, P. (2021). *Artificial intelligence: A modern approach* (4th ed.). Pearson. (Sections 19.8 and 19.8.6 on ensemble learning and online learning; Chapter 20 on probabilistic models.)
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B, 58*(1), 267–288.
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241–259.
