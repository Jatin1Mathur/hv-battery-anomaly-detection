"""End-to-end experiment: data -> pipeline -> features -> 3 detectors -> evaluation.

    hvbad-run                      # generate data if missing, train, evaluate, write reports/
    hvbad-run --sessions 24 --quick  # small smoke run (used in CI)

Split is by time: sessions are numbered in the order they were driven and
the pack ages from one to the next, so

    train = first sessions      (models see only the normal ones)
    val   = next sessions       (alarm thresholds)
    test  = last sessions       (reported once, never used for tuning)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import config as C
from . import evaluate as E
from . import features as F
from .detectors import IsoForest, LSTMAutoencoder, RobustZ
from .pipeline import list_sessions, load_session
from .simulate import generate_dataset


def build(raw_dir: Path) -> list[dict]:
    out = []
    for d in list_sessions(raw_dir):
        s = load_session(d)
        out.append({
            "session": s.session, "kind": s.kind, "fault": s.fault, "report": s.report,
            "features": {g: a.astype(np.float32) for g, a in F.session_features(s).items()},
            "seq": {g: a.astype(np.float32) for g, a in F.sequence_inputs(s).items()},
            "n": s.n,
        })
    return out


def score_times(n: int) -> np.ndarray:
    return np.arange(F.FIRST_SCORED_S, n, E.STRIDE_S)


def run(raw_dir: Path, out_dir: Path, cfg: C.DatasetConfig, quick: bool = False,
        with_chronos: bool = False) -> dict:
    t0 = time.time()
    if not list_sessions(raw_dir):
        generate_dataset(raw_dir, cfg, verbose=False)
    data = build(raw_dir)
    print(f"pipeline + features: {len(data)} sessions in {time.time() - t0:.0f} s")

    train = [d for d in data if d["session"] < cfg.n_train]
    val = [d for d in data if cfg.n_train <= d["session"] < cfg.n_train + cfg.n_val]
    test = [d for d in data if d["session"] >= cfg.n_train + cfg.n_val]
    train_normal = [d for d in train if not d["fault"]]

    ae_kwargs = dict(epochs=2, max_windows=20_000) if quick else {}
    detectors = {
        "robust_z": (RobustZ, "features", {}),
        "isolation_forest": (IsoForest, "features", {}),
        "lstm_autoencoder": (LSTMAutoencoder, "seq", ae_kwargs),
    }
    if with_chronos:   # needs chronos-forecasting and huggingface.co access
        from .chronos_detector import ChronosForecastDetector
        detectors["chronos"] = (ChronosForecastDetector, "seq", {})

    results: dict = {"config": {"sessions": len(data), "train": len(train), "train_normal": len(train_normal),
                                "val": len(val), "test": len(test), "stride_s": E.STRIDE_S,
                                "debounce": E.DEBOUNCE, "merge_s": E.MERGE_S},
                     "detectors": {}}
    store: dict = {}
    for key, (cls, src, kw) in detectors.items():
        t1 = time.time()
        models, thr, level = {}, {}, {}
        for g in C.GROUPS:
            fit_times = [np.arange(F.FIRST_SCORED_S, d["n"]) for d in train_normal]
            models[g] = cls(**kw).fit([d[src][g] for d in train_normal], fit_times)
            vs = [models[g].score(d[src][g], score_times(d["n"])) for d in val]
            vt, vf = [score_times(d["n"]) for d in val], [d["fault"] for d in val]
            thr[g] = E.choose_threshold(vs, vt, vf)
            level[g] = E.normal_level(vs, vt, vf)

        def evaluate(split, models=models, src=src, thr=thr):
            res, scores_all = [], []
            for d in split:
                t = score_times(d["n"])
                sc = {g: models[g].score(d[src][g], t) for g in C.GROUPS}
                scores_all.append(sc)
                res.append(E.evaluate_session(sc, t, thr, d["fault"], d["session"]))
            return res, scores_all

        val_res, _ = evaluate(val)
        test_res, test_scores = evaluate(test)

        # operating curve on test: move all thresholds towards / away from the normal level
        curve = []
        for f in np.r_[np.geomspace(0.1, 3.0, 30), 1.0]:
            th = {g: E.sweep(v, level[g], f) for g, v in thr.items()}
            rs = [E.evaluate_session(sc, score_times(d["n"]), th, d["fault"], d["session"])
                  for sc, d in zip(test_scores, test)]
            sm = E.summarise(rs)
            curve.append({"threshold_factor": float(f), "detection_rate": sm["detection_rate"],
                          "false_alarms_per_hour": sm["false_alarms_per_hour"]})
        curve.sort(key=lambda p: p["threshold_factor"])

        results["detectors"][key] = {
            "name": cls.name, "thresholds": thr, "normal_level": level,
            "validation": E.summarise(val_res), "test": E.summarise(test_res),
            "test_sessions": [r.__dict__ for r in test_res], "operating_curve": curve,
            "seconds": round(time.time() - t1, 1),
        }
        if key == "lstm_autoencoder":
            results["detectors"][key]["train_loss"] = {g: m.history_ for g, m in models.items()}
        store[key] = test_scores
        s = results["detectors"][key]["test"]
        print(f"{cls.name:28s} test: {s['detected']}/{s['fault_events']} detected, "
              f"{s['false_alarms']} false alarms in {s['normal_hours']} h, "
              f"median delay {s['median_delay_s']} s  ({time.time() - t1:.0f} s)")

    # data-quality summary from the pipeline
    dq = {}
    for stream in ("cell_voltage", "current", "temperature"):
        found = {k: sum(d["report"][stream].get(k, 0) for d in data)
                 for k in ("duplicate_rows", "invalid_codes", "out_of_range", "nan_values")}
        inj = {k: sum(d["report"]["injected"][stream].get(k, 0) for d in data)
               for k in ("duplicate_rows", "invalid_codes", "nan_values", "dropped_rows")}
        dq[stream] = {"found": found, "injected": inj}
    results["data_quality"] = dq

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float))
    np.savez_compressed(out_dir / "test_scores.npz", **{
        f"{k}__{d['session']}__{g}": sc[g]
        for k, scs in store.items() for sc, d in zip(scs, test) for g in C.GROUPS})
    print(f"total {time.time() - t0:.0f} s -> {out_dir}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--sessions", type=int, default=None, help="smaller dataset (smoke test)")
    ap.add_argument("--quick", action="store_true", help="short autoencoder training")
    ap.add_argument("--with-chronos", action="store_true", help="add the Chronos foundation-model detector")
    a = ap.parse_args()
    cfg = C.DatasetConfig()
    if a.sessions:
        n = a.sessions
        cfg = C.DatasetConfig(n_sessions=n, n_train=int(n * 0.4), n_val=int(n * 0.2))
    run(Path(a.raw), Path(a.out), cfg, quick=a.quick, with_chronos=a.with_chronos)
    from .plots import make_all
    make_all(Path(a.raw), Path(a.out))


if __name__ == "__main__":
    main()
