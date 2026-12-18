"""Zero-shot anomaly detection with a time-series foundation model (Chronos).

Idea: a foundation model trained on a large amount of time series can
forecast a signal it has never seen. If the next seconds of a channel fall
far outside the forecast band, that channel is behaving unexpectedly.

    score = mean |actual - median forecast| / (q90 - q10)

for the last ``horizon`` seconds, given the ``context`` seconds before them.
No training on battery data at all ("zero-shot"); only the alarm threshold
is set on the validation sessions, like for the other detectors.

Runs on CPU with ``amazon/chronos-bolt-tiny`` (about 9 M parameters). It needs
``pip install chronos-forecasting`` and access to huggingface.co to download
the weights the first time:

    hvbad-run --with-chronos

The model is injected (``pipeline=``) so tests can use a fake forecaster.
"""

from __future__ import annotations

import numpy as np


class ChronosForecastDetector:
    name = "Chronos-Bolt (zero-shot foundation model)"
    key = "chronos"

    def __init__(self, model: str = "amazon/chronos-bolt-tiny", context: int = 120, horizon: int = 5,
                 feature: int = 0, batch: int = 1024, pipeline=None):
        self.model, self.context, self.horizon = model, context, horizon
        self.feature, self.batch = feature, batch
        self.pipeline = pipeline

    def fit(self, train=None, times=None) -> "ChronosForecastDetector":
        if self.pipeline is None:
            import torch
            from chronos import BaseChronosPipeline

            self.pipeline = BaseChronosPipeline.from_pretrained(self.model, device_map="cpu",
                                                                torch_dtype=torch.float32)
        return self

    def score(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        import torch

        h, ctx = self.horizon, self.context
        n_c = x.shape[1]
        out = np.full((len(times), n_c), np.nan)
        ok = times >= ctx + h - 1
        series = x[:, :, self.feature]
        jobs = []      # (row, channel, context, actual)
        for k in np.flatnonzero(ok):
            t = times[k]
            past = series[t - h - ctx + 1: t - h + 1]
            actual = series[t - h + 1: t + 1]
            good = np.isfinite(past).all(axis=0) & np.isfinite(actual).all(axis=0)
            for c in np.flatnonzero(good):
                jobs.append((k, c, past[:, c], actual[:, c]))
        for i in range(0, len(jobs), self.batch):
            part = jobs[i:i + self.batch]
            ctx_t = [torch.tensor(p[2], dtype=torch.float32) for p in part]
            q, _ = self.pipeline.predict_quantiles(ctx_t, prediction_length=h, quantile_levels=[0.1, 0.5, 0.9])
            q = q.numpy()                                   # (B, h, 3)
            actual = np.stack([p[3] for p in part])         # (B, h)
            width = np.maximum(q[:, :, 2] - q[:, :, 0], 1e-3)
            s = np.mean(np.abs(actual - q[:, :, 1]) / width, axis=1)
            for (k, c, _, _), v in zip(part, s):
                out[k, c] = v
        return out
