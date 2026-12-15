# tests/test_models.py
"""Verification of the project's own models against independent implementations."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.spatial.distance import mahalanobis
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from models import DualPCA, RDA, PDOnlyGaussian, _shrink


def test_dual_pca_matches_sklearn_pca():
    X = np.random.default_rng(0).normal(size=(40, 300))
    d = DualPCA(39).fit(X)
    s = PCA(39).fit(X)
    Zd, Zs = d.transform(X), s.transform(X)
    signs = np.sign((Zd * Zs).sum(0))
    diff = np.abs(Zd * signs - Zs).max()
    print(f"DualPCA vs sklearn PCA: max |score difference| = {diff:.2e}")
    assert diff < 1e-8
    np.testing.assert_allclose(d.explained_variance_, s.explained_variance_, rtol=1e-10, atol=1e-12)


def _two_classes(seed, n0=60, n1=30, p=6):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(p, p))
    Z = np.r_[rng.normal(size=(n0, p)) @ A, rng.normal(size=(n1, p)) @ (A + 0.5 * rng.normal(size=(p, p))) + 0.7]
    y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    return Z, y, rng.normal(size=(200, p)) @ A + 0.3


def test_rda_lambda_one_is_lda_with_equal_priors():
    """Same classes as scikit-learn's LDA. The scores differ only by the covariance denominator: the project divides the
    pooled scatter by n - K, scikit-learn 1.9 (SVD solver) by n, so its score is n / (n - K) times the project's."""
    Z, y, T = _two_classes(1)
    ours = RDA(lam=1.0, gamma=0.0).fit(Z, y)
    ref = LinearDiscriminantAnalysis(priors=[0.5, 0.5]).fit(Z, y)
    np.testing.assert_array_equal(ours.predict(T), ref.predict(T))
    n, K = len(y), 2
    rel = np.abs(ref.decision_function(T) * (n - K) / n - ours.decision_function(T)).max()
    print(f"RDA(1, 0) vs sklearn LDA: same classes on {len(T)} points; max |score difference after the n/(n-K) factor| = {rel:.2e}")
    assert rel < 1e-9


def test_rda_lambda_zero_is_qda_with_equal_priors():
    """Same classes as scikit-learn's QDA on the test points. scikit-learn 1.9 divides each class scatter by n_k, the
    project by n_k - 1, so the scores are checked against an independent Gaussian log-density with the n_k - 1 covariance."""
    from scipy.stats import multivariate_normal
    Z, y, T = _two_classes(2)
    ours = RDA(lam=0.0, gamma=0.0).fit(Z, y)
    ref = QuadraticDiscriminantAnalysis(priors=[0.5, 0.5]).fit(Z, y)
    np.testing.assert_array_equal(ours.predict(T), ref.predict(T))
    logpdf = [multivariate_normal(Z[y == k].mean(0), np.cov(Z[y == k].T)).logpdf(T) for k in (0, 1)]
    diff = np.abs(ours.decision_function(T) - (logpdf[1] - logpdf[0])).max()
    print(f"RDA(0, 0) vs sklearn QDA: same classes on {len(T)} points; vs SciPy log-density ratio max |difference| = {diff:.2e}")
    assert diff < 1e-9


def test_shrink_one_is_scaled_identity_with_same_trace():
    B = np.random.default_rng(3).normal(size=(7, 7))
    S = B @ B.T
    R = _shrink(S, 1.0)
    np.testing.assert_allclose(R, np.trace(S) / 7 * np.eye(7), rtol=1e-12)
    assert np.isclose(np.trace(R), np.trace(S))


def test_pd_only_score_is_squared_mahalanobis_distance():
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(50, 4)) @ rng.normal(size=(4, 4))
    y = np.r_[np.zeros(35, int), np.ones(15, int)]
    m = PDOnlyGaussian(gamma=0.0).fit(Z, y)
    VI = np.linalg.inv(np.cov(Z[y == 0].T))
    pts = rng.normal(size=(5, 4))
    ref = np.array([mahalanobis(u, Z[y == 0].mean(0), VI) ** 2 for u in pts])
    np.testing.assert_allclose(m.decision_function(pts), ref, rtol=1e-10)
