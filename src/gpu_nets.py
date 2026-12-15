"""Neural networks and the free RDA search, trained on the GPU with PyTorch (falls back to CPU if no GPU).

K independent networks with the same layer sizes are trained at once as one batched model: the weights have
shape (K, inputs, outputs) and every layer is one batched matrix product. The loss is the sum of the K losses,
so the networks do not interact; this is used to train the five inner cross-validation folds together.

Classifier ("clf"): the PADS authors' network, rebuilt from their code (project/ml/nn.py): LeakyReLU units,
their layer layout, AdamW (lr 0.001, weight decay 0.01), batches of 16, at most 100 epochs, early stopping
with patience 10 on a stratified 10% validation split, and cross-entropy applied to the softmax outputs
(as in their code) with class-by-sex sample weights. The weights with the best validation loss are kept.
Autoencoder ("ae"): identity outputs and squared error, target = input.
"""
import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def layer_sizes(d, hidden, d_out, layout):
    h = list(hidden)
    mid = [h[0]] + (h if len(h) > 1 else []) if layout == "authors" else h   # authors: d -> h0 [-> h0 -> h1 ...] -> out
    return [d] + mid + [d_out]


def forward(params, X, leak=0.01):
    h = X
    for l, (W, b) in enumerate(params):
        h = torch.baddbmm(b.unsqueeze(1), h, W)
        if l < len(params) - 1:
            h = torch.nn.functional.leaky_relu(h, leak)
    return h


def sample_losses(out, Y, kind):
    if kind == "clf":
        p = torch.softmax(out, -1)
        return -torch.log_softmax(p, -1).gather(-1, Y.unsqueeze(-1)).squeeze(-1)
    return ((out - Y) ** 2).mean(-1)


def fit(Xs, Ys=None, Ws=None, hidden=(50,), kind="clf", layout="authors", seed=42, lr=1e-3, weight_decay=1e-2,
        batch_size=16, max_epochs=100, patience=10, val_frac=0.1):
    """Train K networks, one per dataset in Xs. Returns (list of K parameter lists as numpy arrays, epochs run).
    Math: PRML section 5.5.2 (see docs/MATH_NOTES.md)"""
    seed = int(seed); rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed)
    K, d = len(Xs), Xs[0].shape[1]
    sizes = layer_sizes(d, hidden, 2 if kind == "clf" else d, layout)
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        lim = 1.0 / np.sqrt(a)                                        # PyTorch's default Linear initialisation
        params.append((((torch.rand(K, a, b, generator=g) * 2 - 1) * lim).to(DEV).requires_grad_(),
                       ((torch.rand(K, b, generator=g) * 2 - 1) * lim).to(DEV).requires_grad_()))
    opt = torch.optim.AdamW([t for p in params for t in p], lr=lr, weight_decay=weight_decay)
    nmax = max(len(x) for x in Xs)
    Xall = torch.zeros(K, nmax, d, device=DEV); Wall = torch.ones(K, nmax, device=DEV)
    Yall = torch.zeros(K, nmax, dtype=torch.long, device=DEV)
    tr_idx, va_idx = [], []
    for k in range(K):
        n = len(Xs[k]); perm = rng.permutation(n)
        Xall[k, :n] = torch.as_tensor(np.asarray(Xs[k]), dtype=torch.float32)
        if Ws is not None:
            Wall[k, :n] = torch.as_tensor(np.asarray(Ws[k]), dtype=torch.float32)
        if kind == "clf":
            y = np.asarray(Ys[k]); Yall[k, :n] = torch.as_tensor(y)
            va = np.concatenate([perm[y[perm] == c][: max(1, int(round(val_frac * (y == c).sum())))] for c in (0, 1)])
        else:
            va = perm[: max(1, int(round(val_frac * n)))]
        va_idx.append(va); tr_idx.append(np.setdiff1d(perm, va))
    ar = torch.arange(K, device=DEV)[:, None]
    vmax = max(len(v) for v in va_idx)
    Vidx = torch.zeros(K, vmax, dtype=torch.long, device=DEV); Vmask = torch.zeros(K, vmax, device=DEV)
    for k, v in enumerate(va_idx):
        Vidx[k, :len(v)] = torch.as_tensor(v); Vmask[k, :len(v)] = 1.0
    L = min(len(t) for t in tr_idx)
    best = torch.full((K,), float("inf"), device=DEV); wait = torch.zeros(K, device=DEV)
    active = torch.ones(K, dtype=torch.bool, device=DEV); epochs = torch.zeros(K, device=DEV)
    best_params = [(W.detach().clone(), b.detach().clone()) for W, b in params]
    for epoch in range(max_epochs):
        idx = torch.as_tensor(np.stack([rng.permutation(t)[:L] for t in tr_idx]), device=DEV)
        for s in range(0, L, batch_size):
            bi = idx[:, s:s + batch_size]
            xb = Xall[ar, bi]
            ls = sample_losses(forward(params, xb), Yall[ar, bi] if kind == "clf" else xb, kind)
            loss = ((Wall[ar, bi] * ls).mean(1) * active.float()).sum()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            xv = Xall[ar, Vidx]
            ls = sample_losses(forward(params, xv), Yall[ar, Vidx] if kind == "clf" else xv, kind)
            lv = (Wall[ar, Vidx] * ls * Vmask).sum(1) / Vmask.sum(1)
            improved = active & (torch.isinf(best) | (lv < best * (1 - 1e-4)))
            for (W, b), (BW, Bb) in zip(params, best_params):
                BW[improved] = W.detach()[improved]; Bb[improved] = b.detach()[improved]
            best = torch.where(improved, lv, best)
            wait = torch.where(improved, torch.zeros_like(wait), wait + 1)
            epochs = torch.where(active, torch.full_like(epochs, epoch + 1), epochs)
            active = active & (wait < patience)
        if not bool(active.any()):
            break
    out = [[(BW[k].cpu().numpy(), Bb[k].cpu().numpy()) for BW, Bb in best_params] for k in range(K)]
    return out, epochs.cpu().numpy().astype(int)


def predict(net, X, kind="clf"):
    """net: parameter list of one network. Returns (score, prediction) for a classifier, reconstruction error for an autoencoder."""
    with torch.no_grad():
        params = [(torch.as_tensor(W, device=DEV).unsqueeze(0), torch.as_tensor(b, device=DEV).unsqueeze(0)) for W, b in net]
        x = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=DEV).unsqueeze(0)
        out = forward(params, x)[0]
        if kind == "clf":
            p = torch.softmax(out, -1)[:, 1].cpu().numpy()
            return p, (p > 0.5).astype(int)
        return ((out - x[0]) ** 2).mean(-1).cpu().numpy()


# ---- regularised discriminant analysis with every setting free, searched on the GPU ----------------
def rda_discriminants(Ztr, ytr, Zte, Ms, gammas, lams):
    """Class discriminant differences (DD minus PD) on Zte for every (M, gamma, lambda). Returns tensor (len(Ms), G, L, n_te)."""
    Ztr = torch.as_tensor(Ztr, dtype=torch.float64, device=DEV); Zte = torch.as_tensor(Zte, dtype=torch.float64, device=DEV)
    y = torch.as_tensor(ytr, device=DEV)
    mus, covs, ns = [], [], []
    for c in (0, 1):
        Zc = Ztr[y == c]; mu = Zc.mean(0); D = Zc - mu
        mus.append(mu); covs.append(D.T @ D / (len(Zc) - 1)); ns.append(len(Zc))
    pooled = ((ns[0] - 1) * covs[0] + (ns[1] - 1) * covs[1]) / (ns[0] + ns[1] - 2)
    out = torch.zeros(len(Ms), len(gammas), len(lams), len(Zte), dtype=torch.float64, device=DEV)
    for i, M in enumerate(Ms):
        eye = torch.eye(M, dtype=torch.float64, device=DEV)
        for j, g in enumerate(gammas):
            for l, lam in enumerate(lams):
                sc = []
                for c in (0, 1):
                    S = (1 - lam) * covs[c][:M, :M] + lam * pooled[:M, :M]
                    S = (1 - g) * S + g * (torch.trace(S) / M) * eye
                    D = Zte[:, :M] - mus[c][:M]
                    sc.append(-0.5 * torch.linalg.slogdet(S)[1] - 0.5 * (D @ torch.linalg.inv(S) * D).sum(1))
                out[i, j, l] = sc[1] - sc[0]
    return out


def balanced_accuracy(score, y):
    y = torch.as_tensor(y, device=score.device); pred = score > 0
    return 0.5 * ((pred & (y == 1)).sum(-1) / (y == 1).sum() + (~pred & (y == 0)).sum(-1) / (y == 0).sum())
