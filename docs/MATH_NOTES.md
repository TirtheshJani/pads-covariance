# Math notes

Reference for the mathematical methods implemented in `src/`. Section numbers are from Bishop, *Pattern Recognition
and Machine Learning* (2006). Lecture numbers refer to COMP 5011 course notes.

| Code | What it does | PRML section | Lecture |
|---|---|---|---|
| `models.py`, `DualPCA` | PCA through the n x n matrix when features outnumber people | 12.1.4; 12.1.1 | L11 (PCA); L12 (dual PCA) |
| `models.py`, class Gaussians (`RDA.fit`) | Mean and covariance by maximum likelihood | 2.3.4; 4.2.2 | L10 |
| `models.py`, LDA and QDA (`RDA` with lambda 1 and 0) | Shared covariance gives a linear boundary, separate ones a quadratic boundary | 4.2.1 | L10 |
| `models.py`, `RDA`, `_shrink` | Blend of the two covariances | Not in PRML; Friedman 1989 | |
| `models.py`, `PDOnlyGaussian` | Mahalanobis distance to one Gaussian | 2.3 | L10 (Mahalanobis) |
| `h1_spread.py`, `h1_core`, `decomposition` | Within-class and between-class scatter | 4.1.4; 4.1.6 | |
| `train.py`, `inner_search`, `fit_fold` | Model selection by cross-validation (nested loops) | 1.3 | L2 (k-fold, leakage) |
| `config.py`, `M_GRID` | Why 4,092 features and 312 people need reduction | 1.4 | L10 ("d >> n: PCA first") |
| `train.py`, logistic regression baselines | Discriminative linear model | 4.3.2 | L5; L6 (Newton) |
| `train.py`, SVM baselines | Maximum margin with slack | 7.1; 7.1.1 | L6 to L9 |
| `gpu_nets.py` `fit`, `finetune.py` `split_fit_val`, `fit_one` | Early stopping on a validation set | 5.5.2 | |
| `trust.py`, `coverage_table` | Answering only when sure | 1.5.3 | |
| `trust.py` `threshold`, `predict.py` `scores_and_preds` | Posterior first, decision second | 1.5.1; 1.5.4 | L5 (Bayes) |
| `extra_experiments.py`, `lc_job` | Why a simpler model can win with little data (learning curves) | 3.2 | |
| `analyze.py` `corrected_t`; Holm; bootstrap; label-noise bound | Comparing models over folds | Not in PRML; the report's own references | |

## Derivations

Notation: x is a person's feature vector (p = 4,092 features after standardising), n the number of training people
(312 in an outer fold), K = 2 classes (PD = 0, DD = 1), z = V_M^T (x - x_bar) the scores on the first M principal
directions, S_k the covariance of class k, n_k its number of people.

**Dual PCA (12.1.4; 12.1.1).** Let X be the centred n x p training matrix. Ordinary PCA takes eigenvectors of
X^T X / (n - 1), a p x p matrix. Take instead the n x n Gram matrix G = X X^T. If G u = lambda u, then
X^T X (X^T u) = X^T (G u) = lambda (X^T u), so X^T u is an eigenvector of X^T X with the same eigenvalue. Its squared
length is u^T X X^T u = lambda, so the unit direction is v = X^T u / sqrt(lambda), which gives
V_M = X^T U_M Lambda_M^(-1/2). The variance along v is lambda / (n - 1). G has at most n - 1 non-zero eigenvalues, so
at most 311 directions exist, and the eigenproblem is 312 x 312 instead of 4,092 x 4,092. Checked in
`tests/test_models.py`: the scores equal scikit-learn's PCA to 8.4e-13, up to the sign of each direction.

**Class Gaussians (2.3.4; 4.2.2).** For a Gaussian, setting the derivative of the log-likelihood to zero gives
mu_k = (1/n_k) sum z_i and Sigma_k = (1/n_k) sum (z_i - mu_k)(z_i - mu_k)^T. The code uses the unbiased version with
n_k - 1 (`np.cov`) and the pooled S_pooled = sum_k (n_k - 1) S_k / (n - K). scikit-learn 1.9 divides by n_k (and the
pooled scatter by n), so its LDA scores are n/(n - K) times the project's and its QDA scores differ slightly; the
classes agreed on all 200 test points of `tests/test_models.py`.

**LDA and QDA (4.2.1).** With equal priors, each class gets
g_k(z) = -1/2 ln|Sigma_k| - 1/2 (z - mu_k)^T Sigma_k^(-1) (z - mu_k), and the score is g_DD - g_PD (DD if positive).
With separate covariances the terms z^T Sigma_k^(-1) z do not cancel, so the boundary is quadratic (QDA). With one
shared Sigma they cancel, and so do the log-determinants:
g_DD - g_PD = (z - (mu_PD + mu_DD)/2)^T Sigma^(-1) (mu_DD - mu_PD), which is linear in z (LDA).

**RDA (Friedman 1989; not in PRML).** Sigma_k(lambda, gamma) = (1 - gamma) B_k + gamma s I with
B_k = (1 - lambda) S_k + lambda S_pooled and s = trace(B_k) / M, the average eigenvalue of B_k. lambda = 1 gives LDA,
lambda = 0 gives QDA. gamma moves every eigenvalue towards s and keeps the trace (`tests/test_models.py`), so large
eigenvalues shrink, small ones grow, and the inverse exists even when a class has few people for M directions.

**PD-only model (2.3).** One Gaussian is fitted to the PD training people (mean mu_PD, shrunk covariance Sigma_PD).
The score is the squared Mahalanobis distance d^2(z) = (z - mu_PD)^T Sigma_PD^(-1) (z - mu_PD). Since
-2 ln p(z | PD) = d^2(z) + ln|Sigma_PD| + M ln(2 pi), ranking by d^2 ranks people by how unlikely they are under the PD
Gaussian. A person with d^2 above the threshold chosen in the inner folds is called DD. For a PD person d^2 has mean
about M, which sets its scale.

**Spread and scatter (4.1.4; 4.1.6).** Within-class scatter S_W = sum_k sum_{i in k} (x_i - m_k)(x_i - m_k)^T and
between-class scatter S_B = sum_k n_k (m_k - m)(m_k - m)^T add up to the total scatter S_T = S_W + S_B. H1's ratio R is
trace(S_DD) / trace(S_PD), the average per-feature variance of DD over that of PD (unbiased, n_k - 1). `decomposition`
applies S_T = S_W + S_B inside DD, with the four DD conditions as the classes: DD's spread splits into a
within-condition part and a between-condition part (the law of total variance).

**Nested cross-validation (1.3).** Outer loop: 10 repeats of 5 folds. Inside each outer training set (312 people) an
inner 5-fold loop chooses M, gamma, lambda, the PD-only threshold and the baselines' settings. The model is refitted on
the 312 people with those settings and scores the 78 held-out people once. The scaler and PCA are fitted inside every
loop on training rows only, which is the leakage rule of L2 (`tests/test_leakage.py`).

**Why reduce (1.4).** A full covariance in p = 4,092 dimensions has p(p + 1)/2 = 8,374,278 free entries. A class with
at most about 221 training people gives S_k of rank at most n_k - 1, so S_k is singular and neither Sigma_k^(-1) nor
ln|Sigma_k| exists. With M <= 50 directions a covariance has at most 1,275 entries.

**Logistic regression (4.3.2).** p(DD | x) = sigma(w^T x + b) with sigma(a) = 1 / (1 + e^(-a)). The weights maximise
sum_i [y_i ln p_i + (1 - y_i) ln(1 - p_i)] - ||w||^2 / (2C); the problem is convex and is solved by a quasi-Newton
method. `class_weight="balanced"` weights each person by n / (2 n_k). The score w^T x + b is the log odds.

**SVM (7.1; 7.1.1).** With y in {-1, +1}: minimise 1/2 ||w||^2 + C sum_i xi_i subject to
y_i (w^T phi(x_i) + b) >= 1 - xi_i and xi_i >= 0. The dual maximises sum_i a_i - 1/2 sum_i sum_j a_i a_j y_i y_j k(x_i, x_j)
subject to 0 <= a_i <= C and sum_i a_i y_i = 0. The kernel is k(x, x') = exp(-g ||x - x'||^2) with g set by
scikit-learn's "scale" rule, 1 / (p Var(X)). The authors' sample weights scale C person by person so that each
class-by-sex cell has the same total weight.

**Early stopping (5.5.2).** A share of the training people of an outer fold is held back by person (20%, stratified,
in `finetune.py`; `val_frac`, 10% by default, in `gpu_nets.py`). The network learns from the rest and its loss on the
held-back people is checked after every epoch; the weights with the lowest validation loss
are kept, and training stops after `patience` epochs without improvement. This limits the effective complexity of the
network, much as weight decay does. Test people are never used.

**Reject option (1.5.3).** The model answers only for people whose score is far from the threshold. In each test fold
the ceil(coverage x n) people furthest from the threshold are kept and the error rate is reported among them.

**Posterior first, decision second (1.5.1; 1.5.4).** Each model gives a score (log odds, discriminant difference or
probability); the class is a separate decision. With equal priors and equal costs the rule is DD when the posterior
ratio exceeds 1, which is score > 0 for log odds and discriminant differences and probability > 0.5 for probabilities.
AUC judges the score and balanced accuracy the decision.

**Learning curves (3.2).** Expected squared loss = bias^2 + variance + noise. With few people, a model with fewer
parameters (LDA, one shared covariance) has lower variance and can beat a more flexible one even if its bias is larger.
Training on 25%, 50%, 75% and 100% of each training set shows how the scores change with n.

**Not in PRML.** Corrected resampled t (Nadeau and Bengio 2003): the k = 50 fold differences overlap, so the variance
of their mean is taken as (1/k + n_test/n_train) s^2 = (1/50 + 78/312) s^2, with k - 1 degrees of freedom. Holm (1979):
sort the p-values, compare the i-th smallest with alpha / (m - i + 1), stop at the first failure. Bootstrap: percentile
interval from resampled people. Bayesian correlated t-test (Corani and Benavoli 2015; Benavoli et al. 2017): the
posterior of the mean difference is a Student t with k - 1 degrees of freedom, centre the mean and squared scale
(1/k + rho/(1 - rho)) s^2 with rho = 78/390, which is the same scale as the corrected t. Label noise (Menon et al. 2015):
measured AUC = (1 - a - b) x true AUC + (a + b)/2, where a and b are the shares of each observed class that truly belong
to the other class.
