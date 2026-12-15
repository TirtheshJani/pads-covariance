"""Models written for this project: dual PCA, regularised discriminant analysis (RDA)
and a Gaussian model of PD alone (Mahalanobis distance). All follow the scikit-learn API."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin


class DualPCA(BaseEstimator, TransformerMixin):
    """PCA through the n x n Gram matrix (n people << p features).
    Fitted on standardised training data; keeps up to n_components directions.
    V_M = X^T U_M Lambda_M^(-1/2), scores z = V_M^T x.
    Math: PRML sections 12.1.4 and 12.1.1 (see docs/MATH_NOTES.md)"""

    def __init__(self, n_components=50):
        self.n_components = n_components

    def fit(self, X, y=None):
        self.mean_ = X.mean(0)
        Xc = X - self.mean_
        G = Xc @ Xc.T
        lam, U = np.linalg.eigh(G)
        order = np.argsort(lam)[::-1][: self.n_components]
        lam, U = lam[order], U[:, order]
        keep = lam > 1e-10 * lam[0]
        self.eigvals_ = lam[keep]
        self.components_ = (Xc.T @ U[:, keep]) / np.sqrt(self.eigvals_)   # p x M, orthonormal columns
        self.explained_variance_ = self.eigvals_ / (len(X) - 1)
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_


def _shrink(S, gamma):
    """Math: not in PRML; Friedman 1989 (see docs/MATH_NOTES.md)"""
    s = np.trace(S) / S.shape[0]
    return (1 - gamma) * S + gamma * s * np.eye(S.shape[0])


class RDA(BaseEstimator, ClassifierMixin):
    """Friedman-style regularised discriminant analysis with equal class priors.
    Sigma_k(lambda, gamma) = (1-gamma)[(1-lambda) S_k + lambda S_pooled] + gamma s I.
    lambda = 1 gives LDA, lambda = 0 gives QDA.
    Math: PRML sections 2.3.4, 4.2.2 and 4.2.1; the blend is not in PRML (Friedman 1989) (see docs/MATH_NOTES.md)"""

    def __init__(self, lam=1.0, gamma=0.1):
        self.lam = lam
        self.gamma = gamma

    def fit(self, Z, y):
        self.classes_ = np.unique(y)
        mus, covs, ns = [], [], []
        for c in self.classes_:
            Zc = Z[y == c]
            mus.append(Zc.mean(0)); covs.append(np.cov(Zc, rowvar=False, bias=False)); ns.append(len(Zc))
        pooled = sum((n - 1) * S for n, S in zip(ns, covs)) / (sum(ns) - len(ns))
        self.means_ = np.array(mus)
        self.precisions_, self.logdets_ = [], []
        for S in covs:
            Sk = _shrink((1 - self.lam) * S + self.lam * pooled, self.gamma)
            sign, logdet = np.linalg.slogdet(Sk)
            self.precisions_.append(np.linalg.inv(Sk)); self.logdets_.append(logdet)
        return self

    def decision_scores(self, Z):
        out = []
        for mu, P, ld in zip(self.means_, self.precisions_, self.logdets_):
            D = Z - mu
            out.append(-0.5 * ld - 0.5 * np.einsum("ij,jk,ik->i", D, P, D))
        return np.array(out).T                     # equal priors: no log-prior term

    def decision_function(self, Z):
        s = self.decision_scores(Z)
        return s[:, 1] - s[:, 0]

    def predict(self, Z):
        return self.classes_[np.argmax(self.decision_scores(Z), 1)]


class PDOnlyGaussian(BaseEstimator, ClassifierMixin):
    """One Gaussian fitted to PD training people only. The score is the squared
    Mahalanobis distance from PD; a person further than `threshold` is called DD (label 1).
    Math: PRML section 2.3 (see docs/MATH_NOTES.md)"""

    def __init__(self, gamma=0.1, threshold=None):
        self.gamma = gamma
        self.threshold = threshold

    def fit(self, Z, y):
        Zp = Z[y == 0]
        self.mean_ = Zp.mean(0)
        self.precision_ = np.linalg.inv(_shrink(np.cov(Zp, rowvar=False), self.gamma))
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, Z):
        D = Z - self.mean_
        return np.einsum("ij,jk,ik->i", D, self.precision_, D)

    def predict(self, Z):
        return (self.decision_function(Z) > self.threshold).astype(int)
