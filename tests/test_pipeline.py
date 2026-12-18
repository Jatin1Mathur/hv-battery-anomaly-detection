import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from hvbad import config as C
from hvbad import pipeline as P
from hvbad import simulate as S


@pytest.fixture(scope="module")
def session_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw") / "session_000"
    d.mkdir()
    streams, meta = S.make_session(0, S.Pack.make(7), "stuck_voltage_sensor", seed=7)
    for name, df in streams.items():
        df.to_parquet(d / f"{name}.parquet", index=False)
    (d / "meta.json").write_text(json.dumps(asdict(meta)))
    return d


def test_every_injected_error_is_found(session_dir):
    s = P.load_session(session_dir)
    inj = s.report["injected"]
    for stream in ("cell_voltage", "current", "temperature"):
        rep = s.report[stream]
        assert rep["duplicate_rows"] == inj[stream]["duplicate_rows"]
        assert rep["nan_values"] == inj[stream]["nan_values"]
    assert s.report["cell_voltage"]["invalid_codes"] == inj["cell_voltage"]["invalid_codes"]
    assert s.report["temperature"]["out_of_range"] == inj["temperature"]["invalid_codes"]


def test_sync_puts_everything_on_one_1hz_grid(session_dir):
    s = P.load_session(session_dir)
    assert s.n == C.SESSION_S
    assert s.v.shape == (s.n, C.N_CELLS)
    assert s.temp.shape == (s.n, C.N_TEMPS)
    assert s.current.shape == s.log_r_iso.shape == (s.n,)
    assert np.isnan(s.v).mean() < 0.01
    assert 3.0 < np.nanmedian(s.v) < 4.3


def test_no_value_code_never_reaches_the_grid(session_dir):
    s = P.load_session(session_dir)
    assert np.nanmax(s.v) < C.INVALID_VOLTAGE


def test_clean_stream_rules():
    df = pd.DataFrame({"t": [0.0, 0.1, 0.1, 0.2, 0.3, 0.3],
                       "v": [3.7, 3.7, 3.7, C.INVALID_VOLTAGE, 9.9, 3.8]})
    df.loc[5, "t"] = 0.3
    out, rep = P.clean_stream(df, C.VOLTAGE_RANGE, C.INVALID_VOLTAGE)
    assert rep["duplicate_rows"] == 1          # exact copy of row 1
    assert rep["invalid_codes"] == 1
    assert rep["out_of_range"] == 1
    assert rep["repeated_timestamps"] == 1     # 0.3 twice with different values: keep last
    assert out["v"].iloc[-1] == 3.8


def test_short_gaps_filled_long_gaps_kept():
    x = np.arange(20, dtype=float)
    x[3:5] = np.nan      # 2 s gap: filled
    x[10:16] = np.nan    # 6 s gap: stays missing
    y = P._fill_short_gaps(x[:, None])[:, 0]
    assert np.allclose(y[3:5], [3, 4])
    assert np.isnan(y[10:16]).all()


def test_bin_10hz_needs_enough_samples():
    t = np.r_[np.arange(0, 1, 0.1), [1.05, 1.5]]   # second 1 has only 2 samples
    df = pd.DataFrame({"t": t, "x": np.ones(len(t))})
    mean, std = P.bin_10hz(df, 2)
    assert mean[0, 0] == 1 and std[0, 0] == 0
    assert np.isnan(mean[1, 0])
