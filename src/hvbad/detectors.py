"""Three anomaly detectors with one interface.

    det.fit(train)           train: list of per-session arrays (T, C, F), normal sessions only
    det.score(x, times)      -> (len(times), C) anomaly score, higher = more anomalous

All three are unsupervised: they learn what *normal* looks like and never
see a fault label. That matches reality, where real faults are rare and
every new one looks a little different.

1. RobustZ        robust z-score (median / MAD) of every feature, max over features
2. IsoForest      scikit-learn Isolation Forest on the same features
3. LSTMAutoencoder  PyTorch sequence autoencoder on 60 s windows of the
                    lightly processed signals; score = reconstruction error
"""

from __future__ import annotations

import numpy as np

MAD_TO_SIGMA = 1.4826


def _valid_rows(x2: np.ndarray) -> np.ndarray:
    return np.isfinite(x2).all(axis=1)


# ---------------------------------------------------------------- 1. robust statistics


class RobustZ:
    name = "Robust z-score (MAD)"
    key = "robust_z"

    def fit(self, train: list[np.ndarray], times: list[np.ndarray]) -> "RobustZ":
        rows = np.concatenate([x[t].reshape(-1, x.shape[2]) for x, t in zip(train, times)])
        rows = rows[_valid_rows(rows)]
        self.median_ = np.median(rows, axis=0)
        mad_sigma = MAD_TO_SIGMA * np.median(np.abs(rows - self.median_), axis=0)
        # Features that are 0 most of the time (e.g. "noise drop") have MAD = 0.
        # Fall back to the spread of the central 98 % (1st-99th percentile, as a sigma).
        q1, q99 = np.percentile(rows, [1, 99], axis=0)
        self.scale_ = np.maximum(mad_sigma, (q99 - q1) / (2 * 2.326)) + 1e-9
        return self

    def score(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        z = np.abs((x[times] - self.median_) / self.scale_)
        with np.errstate(all="ignore"):
            out = np.nanmax(z, axis=2)
        out[~np.isfinite(x[times]).all(axis=2)] = np.nan
        return out


# ---------------------------------------------------------------- 2. isolation forest


class IsoForest:
    name = "Isolation Forest"
    key = "isolation_forest"

    def __init__(self, n_estimators: int = 100, max_rows: int = 200_000, seed: int = 0):
        self.n_estimators, self.max_rows, self.seed = n_estimators, max_rows, seed

    def fit(self, train, times) -> "IsoForest":
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import RobustScaler

        rows = np.concatenate([x[t].reshape(-1, x.shape[2]) for x, t in zip(train, times)])
        rows = rows[_valid_rows(rows)]
        rng = np.random.default_rng(self.seed)
        if len(rows) > self.max_rows:
            rows = rows[rng.choice(len(rows), self.max_rows, replace=False)]
        self.scaler_ = RobustScaler().fit(rows)
        self.model_ = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed,
                                      n_jobs=-1).fit(self.scaler_.transform(rows))
        return self

    def score(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        xs = x[times]
        flat = xs.reshape(-1, xs.shape[2])
        ok = _valid_rows(flat)
        out = np.full(len(flat), np.nan)
        if ok.any():
            out[ok] = -self.model_.score_samples(self.scaler_.transform(flat[ok]))
        return out.reshape(xs.shape[:2])


# ---------------------------------------------------------------- 3. LSTM autoencoder


def windows(x: np.ndarray, ends: np.ndarray, length: int) -> np.ndarray:
    """(T, C, F) -> (len(ends) * C, length, F); window k covers (end-length, end]."""
    idx = ends[:, None] + np.arange(-length + 1, 1)[None, :]          # (E, L)
    w = x[idx]                                                          # (E, L, C, F)
    return w.transpose(0, 2, 1, 3).reshape(-1, length, x.shape[2])     # (E*C, L, F)


class LSTMAutoencoder:
    name = "LSTM autoencoder (PyTorch)"
    key = "lstm_autoencoder"

    def __init__(self, length: int = 60, hidden: int = 32, latent: int = 8, epochs: int = 6,
                 batch: int = 512, lr: float = 3e-3, max_windows: int = 120_000,
                 train_stride: int = 10, seed: int = 0):
        self.length, self.hidden, self.latent = length, hidden, latent
        self.epochs, self.batch, self.lr = epochs, batch, lr
        self.max_windows, self.train_stride, self.seed = max_windows, train_stride, seed
        self.history_: list[float] = []

    def _net(self, n_features: int):
        import torch
        from torch import nn

        L, H, Z = self.length, self.hidden, self.latent

        class AE(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.LSTM(n_features, H, batch_first=True)
                self.to_z = nn.Linear(H, Z)
                self.dec = nn.LSTM(Z, H, batch_first=True)
                self.out = nn.Linear(H, n_features)

            def forward(self, x):
                _, (h, _) = self.enc(x)
                z = self.to_z(h[-1])
                y, _ = self.dec(z.unsqueeze(1).repeat(1, L, 1))
                return self.out(y)

        torch.manual_seed(self.seed)
        return AE()

    def _prep(self, w: np.ndarray) -> np.ndarray:
        return np.clip((w - self.mean_) / self.std_, -20, 20).astype(np.float32)

    def fit(self, train: list[np.ndarray], times: list[np.ndarray]) -> "LSTMAutoencoder":
        import torch

        ws = []
        for x, t in zip(train, times):
            ends = t[t >= self.length - 1][:: self.train_stride]   # t is on the 1 s grid
            w = windows(x, ends, self.length)
            ws.append(w[np.isfinite(w).all(axis=(1, 2))])
        w = np.concatenate(ws)
        rng = np.random.default_rng(self.seed)
        if len(w) > self.max_windows:
            w = w[rng.choice(len(w), self.max_windows, replace=False)]
        flat = w.reshape(-1, w.shape[2])
        self.mean_, self.std_ = flat.mean(axis=0), flat.std(axis=0) + 1e-6
        data = torch.from_numpy(self._prep(w))

        self.net_ = self._net(w.shape[2])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(data))
            total = 0.0
            for k in range(0, len(data), self.batch):
                xb = data[perm[k:k + self.batch]]
                loss = torch.mean((self.net_(xb) - xb) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(xb)
            self.history_.append(total / len(data))
        self.net_.eval()
        return self

    def score(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        import torch

        n_c = x.shape[1]
        out = np.full((len(times), n_c), np.nan)
        ok_t = times >= self.length - 1
        if not ok_t.any():
            return out
        w = windows(x, times[ok_t], self.length)
        valid = np.isfinite(w).all(axis=(1, 2))
        err = np.full(len(w), np.nan)
        if valid.any():
            xb_all = torch.from_numpy(self._prep(w[valid]))
            res = []
            with torch.no_grad():
                for k in range(0, len(xb_all), 8192):
                    xb = xb_all[k:k + 8192]
                    res.append(torch.mean((self.net_(xb) - xb) ** 2, dim=(1, 2)).numpy())
            err[valid] = np.concatenate(res)
        out[ok_t] = err.reshape(-1, n_c)
        return out


DETECTORS = {RobustZ.key: RobustZ, IsoForest.key: IsoForest, LSTMAutoencoder.key: LSTMAutoencoder}
