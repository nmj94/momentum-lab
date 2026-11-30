"""Tests for the 12 institutional-grade strategies in momentum_lab.extra_strategies."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from momentum_lab.extra_strategies import (
    ADXDMI,
    EXTRA_COMBO_STRATEGIES,
    EXTRA_STRATEGY_REGISTRY,
    HMA,
    KAMA,
    TSI,
    Chandelier,
    Ichimoku,
    KalmanTrend,
    Keltner,
    MLHistGBDT,
    ParabolicSAR,
    SharpeMomentum,
    TrendPullback,
)
from momentum_lab.robustness import perturb_params
from momentum_lab.strategies import STRATEGY_REGISTRY, BaseStrategy

ALL_EXTRA_NAMES = list(EXTRA_STRATEGY_REGISTRY.keys())
NON_ML_EXTRA_NAMES = [k for k in ALL_EXTRA_NAMES if not k.startswith("ml_")]


def _make_ohlcv(n: int = 260, seed: int = 42, drift: float = 0.001, vol: float = 0.015) -> dict:
    """Create deterministic synthetic OHLCV market data dict."""
    rng = np.random.RandomState(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    rets = drift + vol * rng.randn(n)
    rets[0] = 0.0
    close = pd.Series(100.0 * np.cumprod(1.0 + rets), index=idx, dtype=float)
    spread = close * (0.004 + 0.006 * rng.rand(n))
    high = close + spread * (0.3 + 0.7 * rng.rand(n))
    low = (close - spread * (0.3 + 0.7 * rng.rand(n))).clip(lower=1e-4)
    open_ = low + (high - low) * rng.rand(n)
    volume = pd.Series(1_000_000.0 * (0.5 + rng.rand(n)), index=idx, dtype=float)
    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "annualization": 252.0,
    }


def _slice_data(data: dict, end: int) -> dict:
    """Slice all Series/DataFrame entries in data dict up to ``end`` bars."""
    sliced = {}
    for k, v in data.items():
        if isinstance(v, (pd.Series, pd.DataFrame)):
            sliced[k] = v.iloc[:end].copy()
        else:
            sliced[k] = v
    return sliced


# =====================================================================
# 1. Registry, Inheritance & Grid Size Contracts
# =====================================================================


def test_registry_has_12_distinct_strategies_bringing_total_to_38():
    expected = {
        "kama",
        "keltner",
        "hma",
        "ichimoku",
        "parabolic_sar",
        "adx_dmi",
        "chandelier",
        "tsi",
        "sharpe_mom",
        "kalman_trend",
        "ml_hist_gbdt",
        "trend_pullback",
    }
    assert set(EXTRA_STRATEGY_REGISTRY.keys()) == expected
    assert len(EXTRA_STRATEGY_REGISTRY) == 12
    assert EXTRA_COMBO_STRATEGIES == ["trend_pullback"]

    for name, cls in EXTRA_STRATEGY_REGISTRY.items():
        assert issubclass(cls, BaseStrategy)
        assert cls.name == name

    merged = {**STRATEGY_REGISTRY, **EXTRA_STRATEGY_REGISTRY}
    assert len(merged) == 38


@pytest.mark.parametrize("sname", ALL_EXTRA_NAMES)
def test_param_combination_counts_and_coherence(sname):
    strat = EXTRA_STRATEGY_REGISTRY[sname]()
    count = strat.count_param_combinations()
    assert count > 0

    if sname == "ml_hist_gbdt":
        assert 50 <= count <= 300, f"{sname} grid size {count} outside [50, 300]"
    else:
        assert 250 <= count <= 15000, f"{sname} grid size {count} outside [250, 15000]"

    combos = strat.get_param_combinations()
    assert len(combos) == count
    for c in combos[:25]:
        assert strat.is_valid_params(c)


# =====================================================================
# 2. Alignment, Finiteness, Flat-Price, Close-Only & Long-Only Safety
# =====================================================================


@pytest.mark.parametrize("sname", ALL_EXTRA_NAMES)
def test_output_alignment_and_finiteness(sname):
    data = _make_ohlcv(n=240, seed=7)
    strat = EXTRA_STRATEGY_REGISTRY[sname]()

    pos_raw = strat.generate_positions(data)
    assert isinstance(pos_raw, pd.Series)
    assert pos_raw.index.equals(data["close"].index)
    assert np.issubdtype(pos_raw.dtype, np.floating)
    assert np.isfinite(pos_raw.to_numpy()).all()

    pos_run = strat.run(data, position_size=1.5, signal_smooth=3)
    assert isinstance(pos_run, pd.Series)
    assert pos_run.index.equals(data["close"].index)
    assert np.isfinite(pos_run.to_numpy()).all()


@pytest.mark.parametrize("sname", ALL_EXTRA_NAMES)
def test_empty_single_bar_short_and_leading_nan_inputs(sname):
    strat = EXTRA_STRATEGY_REGISTRY[sname]()

    # Empty series
    empty_idx = pd.DatetimeIndex([])
    empty_close = pd.Series([], index=empty_idx, dtype=float)
    out_empty = strat.run({"close": empty_close})
    assert len(out_empty) == 0
    assert out_empty.index.equals(empty_idx)

    # Single bar
    idx1 = pd.date_range("2022-01-03", periods=1, freq="B")
    c1 = pd.Series([100.0], index=idx1, dtype=float)
    out_1 = strat.run({"close": c1})
    assert len(out_1) == 1
    assert np.isfinite(out_1.to_numpy()).all()
    assert out_1.iloc[0] == 0.0

    # Short warm-up series (5 bars)
    idx5 = pd.date_range("2022-01-03", periods=5, freq="B")
    c5 = pd.Series([100.0, 101.0, 100.5, 102.0, 103.0], index=idx5, dtype=float)
    out_5 = strat.run({"close": c5})
    assert len(out_5) == 5
    assert np.isfinite(out_5.to_numpy()).all()

    # Leading NaNs
    data_nan = _make_ohlcv(n=180, seed=19)
    for col in ("open", "high", "low", "close"):
        data_nan[col].iloc[:6] = np.nan
    out_nan = strat.run(data_nan)
    assert out_nan.index.equals(data_nan["close"].index)
    assert np.isfinite(out_nan.to_numpy()).all()
    assert (out_nan.iloc[:6] == 0.0).all()


@pytest.mark.parametrize("sname", ALL_EXTRA_NAMES)
def test_flat_constant_prices_produce_zero_finite_positions(sname):
    idx = pd.date_range("2021-01-01", periods=180, freq="B")
    flat = pd.Series(100.0, index=idx, dtype=float)
    data = {"open": flat, "high": flat, "low": flat, "close": flat, "volume": flat}
    strat = EXTRA_STRATEGY_REGISTRY[sname]()

    pos = strat.run(data)
    assert pos.index.equals(idx)
    assert np.isfinite(pos.to_numpy()).all()
    assert (pos == 0.0).all(), f"{sname} emitted non-zero position on constant flat prices"


@pytest.mark.parametrize("sname", ALL_EXTRA_NAMES)
def test_close_only_fallback_works_cleanly(sname):
    full = _make_ohlcv(n=220, seed=123)
    close_only = {"close": full["close"]}
    strat = EXTRA_STRATEGY_REGISTRY[sname]()

    pos = strat.run(close_only)
    assert isinstance(pos, pd.Series)
    assert pos.index.equals(full["close"].index)
    assert np.isfinite(pos.to_numpy()).all()


@pytest.mark.parametrize("sname", ALL_EXTRA_NAMES)
def test_long_only_mode_is_strictly_non_negative(sname):
    data = _make_ohlcv(n=240, seed=99, drift=-0.002, vol=0.02)
    strat = EXTRA_STRATEGY_REGISTRY[sname]()

    pos = strat.run(data, long_short=False, position_size=1.25, signal_smooth=2)
    assert np.isfinite(pos.to_numpy()).all()
    assert (pos >= -1e-15).all(), f"{sname} produced negative positions with long_short=False"
    assert (pos >= 0.0).all()


# =====================================================================
# 3. Strict Causal Prefix Invariance (Zero Lookahead Bias)
# =====================================================================

CAUSAL_CONFIGS = [
    ("kama", {"er_period": 10, "fast_period": 2, "slow_period": 30, "long_short": True}),
    ("keltner", {"ema_period": 20, "atr_period": 14, "multiplier": 1.5, "squeeze_filter": False, "long_short": True}),
    ("keltner", {"ema_period": 20, "atr_period": 14, "multiplier": 2.0, "squeeze_filter": True, "long_short": True}),
    ("hma", {"period": 16, "mode": "price_cross", "long_short": True}),
    ("hma", {"period": 20, "mode": "slope", "long_short": True}),
    ("ichimoku", {"tenkan": 7, "kijun": 20, "senkou_b": 42, "use_cloud_lag": True, "long_short": True}),
    ("ichimoku", {"tenkan": 9, "kijun": 26, "senkou_b": 52, "use_cloud_lag": False, "long_short": True}),
    ("parabolic_sar", {"af_start": 0.02, "af_step": 0.02, "af_max": 0.20, "long_short": True}),
    ("adx_dmi", {"period": 14, "adx_threshold": 20, "long_short": True}),
    ("chandelier", {"period": 20, "atr_period": 14, "multiplier": 2.5, "long_short": True}),
    ("tsi", {"long_period": 20, "short_period": 7, "signal_period": 7, "mode": "zero", "long_short": True}),
    ("tsi", {"long_period": 25, "short_period": 13, "signal_period": 9, "mode": "signal", "long_short": True}),
    ("sharpe_mom", {"lookback": 21, "vol_lookback": 21, "entry_ir": 0.3, "vol_target": 0.0, "long_short": True}),
    ("sharpe_mom", {"lookback": 42, "vol_lookback": 21, "entry_ir": 0.3, "vol_target": 0.15, "long_short": True}),
    ("kalman_trend", {"process_noise": 1e-3, "obs_noise": 0.5, "entry_z": 0.5, "long_short": True}),
    (
        "trend_pullback",
        {
            "trend_period": 50,
            "rsi_period": 7,
            "dip_threshold": 35,
            "trim_threshold": 75,
            "dip_boost": 1.5,
            "long_short": True,
        },
    ),
]


@pytest.mark.parametrize(("sname", "params"), CAUSAL_CONFIGS)
def test_strict_causal_prefix_invariance(sname, params):
    """Truncating future bars must never alter positions on any earlier bar."""
    data = _make_ohlcv(n=220, seed=314, drift=0.0005, vol=0.018)
    strat = EXTRA_STRATEGY_REGISTRY[sname]()

    full_pos = strat.run(data, position_size=1.0, signal_smooth=3, **params)
    for k in (15, 45, 90, 140, 195):
        prefix_data = _slice_data(data, k)
        prefix_pos = strat.run(prefix_data, position_size=1.0, signal_smooth=3, **params)
        assert np.allclose(prefix_pos.to_numpy(), full_pos.iloc[:k].to_numpy(), atol=1e-12, rtol=0.0), (
            f"Lookahead detected in {sname} ({params}) at cutoff k={k}"
        )


@settings(max_examples=25, deadline=None)
@given(
    rets=st.lists(
        st.floats(min_value=-0.05, max_value=0.05, allow_nan=False, allow_infinity=False),
        min_size=90,
        max_size=150,
    ),
    sname=st.sampled_from(NON_ML_EXTRA_NAMES),
)
def test_hypothesis_causal_prefix_invariance_close_only(rets, sname):
    idx = pd.date_range("2021-01-01", periods=len(rets), freq="B")
    close = pd.Series(100.0 * np.cumprod(1.0 + np.asarray(rets, dtype=float)), index=idx)
    strat = EXTRA_STRATEGY_REGISTRY[sname]()
    cut = max(25, (2 * len(close)) // 3)

    full_pos = strat.generate_positions({"close": close})
    pref_pos = strat.generate_positions({"close": close.iloc[:cut]})
    assert np.isfinite(full_pos.to_numpy()).all()
    assert np.allclose(pref_pos.to_numpy(), full_pos.iloc[:cut].to_numpy(), atol=1e-12, rtol=0.0)


# =====================================================================
# 4. Parameter Validation & Robustness Perturbation Safety
# =====================================================================


@pytest.mark.parametrize(
    ("cls", "bad_params"),
    [
        (KAMA, {"er_period": 0, "fast_period": 2, "slow_period": 30}),
        (KAMA, {"er_period": 10, "fast_period": 30, "slow_period": 20}),
        (KAMA, {"er_period": 10, "fast_period": 20, "slow_period": 20}),
        (Keltner, {"ema_period": 1, "atr_period": 14, "multiplier": 2.0}),
        (Keltner, {"ema_period": 20, "atr_period": 1, "multiplier": 2.0}),
        (Keltner, {"ema_period": 20, "atr_period": 14, "multiplier": 0.0}),
        (HMA, {"period": 1, "mode": "price_cross"}),
        (HMA, {"period": 20, "mode": "invalid_mode"}),
        (Ichimoku, {"tenkan": 26, "kijun": 26, "senkou_b": 52}),
        (Ichimoku, {"tenkan": 9, "kijun": 52, "senkou_b": 52}),
        (Ichimoku, {"tenkan": 0, "kijun": 26, "senkou_b": 52}),
        (ParabolicSAR, {"af_start": 0.0, "af_step": 0.02, "af_max": 0.2}),
        (ParabolicSAR, {"af_start": 0.25, "af_step": 0.02, "af_max": 0.2}),
        (ParabolicSAR, {"af_start": 0.02, "af_step": -0.01, "af_max": 0.2}),
        (ADXDMI, {"period": 1, "adx_threshold": 20}),
        (ADXDMI, {"period": 14, "adx_threshold": -5}),
        (ADXDMI, {"period": 14, "adx_threshold": 100}),
        (Chandelier, {"period": 1, "atr_period": 14, "multiplier": 3.0}),
        (Chandelier, {"period": 20, "atr_period": 14, "multiplier": -1.0}),
        (TSI, {"long_period": 13, "short_period": 13, "signal_period": 7, "mode": "zero"}),
        (TSI, {"long_period": 10, "short_period": 15, "signal_period": 7, "mode": "zero"}),
        (TSI, {"long_period": 25, "short_period": 13, "signal_period": 0, "mode": "zero"}),
        (TSI, {"long_period": 25, "short_period": 13, "signal_period": 7, "mode": "bad"}),
        (SharpeMomentum, {"lookback": 0, "vol_lookback": 21, "entry_ir": 0.5, "vol_target": 0.0}),
        (SharpeMomentum, {"lookback": 21, "vol_lookback": 1, "entry_ir": 0.5, "vol_target": 0.0}),
        (SharpeMomentum, {"lookback": 21, "vol_lookback": 21, "entry_ir": -0.1, "vol_target": 0.0}),
        (SharpeMomentum, {"lookback": 21, "vol_lookback": 21, "entry_ir": 0.5, "vol_target": -0.1}),
        (KalmanTrend, {"process_noise": 0.0, "obs_noise": 1.0, "entry_z": 0.5}),
        (KalmanTrend, {"process_noise": 1e-3, "obs_noise": 0.0, "entry_z": 0.5}),
        (KalmanTrend, {"process_noise": 1e-3, "obs_noise": 1.0, "entry_z": -0.5}),
        (MLHistGBDT, {"lookback": 1, "forward": 5, "max_iter": 50, "max_depth": 3, "learning_rate": 0.05}),
        (MLHistGBDT, {"lookback": 42, "forward": 0, "max_iter": 50, "max_depth": 3, "learning_rate": 0.05}),
        (MLHistGBDT, {"lookback": 42, "forward": 5, "max_iter": 0, "max_depth": 3, "learning_rate": 0.05}),
        (MLHistGBDT, {"lookback": 42, "forward": 5, "max_iter": 50, "max_depth": 0, "learning_rate": 0.05}),
        (MLHistGBDT, {"lookback": 42, "forward": 5, "max_iter": 50, "max_depth": 3, "learning_rate": 0.0}),
        (MLHistGBDT, {"lookback": 42, "forward": 5, "max_iter": 50, "max_depth": 3, "learning_rate": 1.5}),
        (
            TrendPullback,
            {"trend_period": 20, "rsi_period": 20, "dip_threshold": 30, "trim_threshold": 75, "dip_boost": 1.5},
        ),
        (
            TrendPullback,
            {"trend_period": 100, "rsi_period": 7, "dip_threshold": 80, "trim_threshold": 75, "dip_boost": 1.5},
        ),
        (
            TrendPullback,
            {"trend_period": 100, "rsi_period": 7, "dip_threshold": 30, "trim_threshold": 75, "dip_boost": 0.8},
        ),
        (KAMA, {"er_period": 10, "fast_period": 2, "slow_period": 30, "position_size": 0.0}),
        (KAMA, {"er_period": 10, "fast_period": 2, "slow_period": 30, "position_size": -1.0}),
        (KAMA, {"er_period": 10, "fast_period": 2, "slow_period": 30, "signal_smooth": -1}),
    ],
)
def test_is_valid_params_rejects_invalid_combinations(cls, bad_params):
    assert not cls().is_valid_params(bad_params)


@pytest.mark.parametrize("sname", ALL_EXTRA_NAMES)
def test_perturb_params_neighbors_never_crash_when_valid(sname):
    data = _make_ohlcv(n=180, seed=55)
    strat = EXTRA_STRATEGY_REGISTRY[sname]()
    all_combos = strat.get_param_combinations()
    # Sample boundary and interior grid points
    indices = sorted({0, len(all_combos) // 2, len(all_combos) - 1})

    for idx in indices:
        base = all_combos[idx]
        neighbors = perturb_params(base, frac=0.2)
        valid_neighbors = [nb for nb in neighbors if strat.is_valid_params(nb)]
        min_expected = 3 if sname == "hma" and base.get("signal_smooth", 0) == 0 else 4
        assert len(valid_neighbors) >= min_expected, f"{sname} had fewer than {min_expected} valid neighbors for {base}"
        for nb in valid_neighbors:
            pos = strat.run(data, **nb)
            assert len(pos) == len(data["close"])
            assert np.isfinite(pos.to_numpy()).all()


# =====================================================================
# 5. Strategy-Specific Quantitative & ML Behavior Tests
# =====================================================================


@pytest.mark.parametrize("sname", NON_ML_EXTRA_NAMES)
def test_non_ml_strategies_respond_to_clean_uptrend_and_downtrend(sname):
    up = _make_ohlcv(n=260, seed=11, drift=0.008, vol=0.006)
    dn = _make_ohlcv(n=260, seed=11, drift=-0.008, vol=0.006)
    strat = EXTRA_STRATEGY_REGISTRY[sname]()

    pos_up = strat.generate_positions(up, long_short=True)
    pos_dn = strat.generate_positions(dn, long_short=True)

    # Tail window after warm-up should reflect positive exposure in uptrend and negative in downtrend
    assert pos_up.iloc[-60:].mean() > 0.25, f"{sname} failed to capture clean uptrend"
    assert pos_dn.iloc[-60:].mean() < -0.25, f"{sname} failed to capture clean downtrend"


def test_ml_hist_gbdt_determinism_and_model_factory():
    data = _make_ohlcv(n=340, seed=2026)
    strat = MLHistGBDT()
    model = strat._make_model(max_iter=40, max_depth=3, learning_rate=0.05)
    assert model.random_state == 42

    p1 = strat.run(data, lookback=42, forward=5, max_iter=40, max_depth=3, learning_rate=0.05, position_size=1.0)
    p2 = strat.run(data, lookback=42, forward=5, max_iter=40, max_depth=3, learning_rate=0.05, position_size=1.0)
    assert np.array_equal(p1.to_numpy(), p2.to_numpy())
    assert set(np.unique(p1.to_numpy())).issubset({-1.0, 0.0, 1.0})
    assert (p1.abs() > 0).any()


def test_kalman_trend_is_price_scale_invariant():
    data = _make_ohlcv(n=200, seed=77)
    scaled_data = dict(data)
    for col in ("open", "high", "low", "close"):
        scaled_data[col] = data[col] * 25.0

    strat = KalmanTrend()
    p1 = strat.generate_positions(data, process_noise=1e-3, obs_noise=0.5, entry_z=0.5)
    p2 = strat.generate_positions(scaled_data, process_noise=1e-3, obs_noise=0.5, entry_z=0.5)
    assert np.allclose(p1.to_numpy(), p2.to_numpy(), atol=1e-12)


def test_sharpe_momentum_volatility_targeting_scales_exposure():
    data_low_vol = _make_ohlcv(n=200, seed=10, drift=0.004, vol=0.005)
    data_high_vol = _make_ohlcv(n=200, seed=10, drift=0.004, vol=0.030)
    strat = SharpeMomentum()

    pos_unit = strat.generate_positions(data_low_vol, lookback=21, vol_lookback=21, entry_ir=0.1, vol_target=0.0)
    pos_low_v = strat.generate_positions(data_low_vol, lookback=21, vol_lookback=21, entry_ir=0.1, vol_target=0.15)
    pos_high_v = strat.generate_positions(data_high_vol, lookback=21, vol_lookback=21, entry_ir=0.1, vol_target=0.15)

    assert set(np.unique(pos_unit.to_numpy())).issubset({-1.0, 0.0, 1.0})
    assert pos_low_v.iloc[-50:].abs().mean() > pos_high_v.iloc[-50:].abs().mean()


def test_chandelier_ratcheting_trailing_stop_exits_on_sharp_reversal():
    idx = pd.date_range("2021-01-01", periods=80, freq="B")
    # Steady climb for 60 bars followed by a sharp drop
    prices = np.concatenate([np.linspace(100.0, 160.0, 60), np.linspace(155.0, 120.0, 20)])
    close = pd.Series(prices, index=idx)
    data = {"high": close + 0.5, "low": close - 0.5, "close": close}

    pos = Chandelier().generate_positions(data, period=15, atr_period=10, multiplier=2.0, long_short=False)
    assert (pos.iloc[20:59] == 1.0).all()
    assert (pos.iloc[65:] == 0.0).all()


def test_trend_pullback_core_boost_and_trim_levels():
    idx = pd.date_range("2021-01-01", periods=140, freq="B")
    # Build secular uptrend above 50-bar MA, inject an overbought surge then a sharp 3-day dip still above MA
    base = np.linspace(100.0, 150.0, 100)
    surge = np.array([153.0, 157.0, 162.0, 168.0, 175.0])  # pushes short RSI > 80 -> trim (0.5)
    dip = np.array([170.0, 165.0, 160.0, 156.0, 153.0])  # sharp drop while still well above 50-MA -> boost (1.5)
    tail = np.linspace(154.0, 165.0, 30)
    close = pd.Series(np.concatenate([base, surge, dip, tail]), index=idx)

    pos = TrendPullback().generate_positions(
        {"close": close},
        trend_period=50,
        rsi_period=4,
        dip_threshold=35,
        trim_threshold=80,
        dip_boost=1.5,
        long_short=False,
    )
    vals = set(np.round(pos.to_numpy(), 4))
    assert {0.0, 0.5, 1.0, 1.5}.issubset(vals)


@pytest.mark.parametrize("sname", ALL_EXTRA_NAMES)
def test_integer_valued_float_params_from_csv_deserialization_are_accepted(sname):
    """CSV/DataFrame deserialization can turn int params into e.g. 42.0; must match int run."""
    data = _make_ohlcv(n=220, seed=88)
    strat = EXTRA_STRATEGY_REGISTRY[sname]()
    base_params = next(strat.iter_param_combinations())
    floatified = {
        k: (float(v) if not isinstance(v, bool) and isinstance(v, (int, np.integer)) else v)
        for k, v in base_params.items()
    }
    assert strat.is_valid_params(floatified)
    pos_int = strat.run(data, **base_params)
    pos_flt = strat.run(data, **floatified)
    assert np.allclose(pos_int.to_numpy(), pos_flt.to_numpy(), atol=1e-12)


@pytest.mark.parametrize(
    ("cls", "fractional_params"),
    [
        (KAMA, {"er_period": 10.5, "fast_period": 2, "slow_period": 30}),
        (Keltner, {"ema_period": 20.5, "atr_period": 14, "multiplier": 2.0}),
        (HMA, {"period": 20.25, "mode": "price_cross"}),
        (Ichimoku, {"tenkan": 9.5, "kijun": 26, "senkou_b": 52}),
        (ADXDMI, {"period": 14.5, "adx_threshold": 20}),
        (Chandelier, {"period": 22.5, "atr_period": 14, "multiplier": 3.0}),
        (TSI, {"long_period": 25.5, "short_period": 13, "signal_period": 7, "mode": "zero"}),
        (SharpeMomentum, {"lookback": 21.5, "vol_lookback": 21, "entry_ir": 0.3, "vol_target": 0.0}),
        (MLHistGBDT, {"lookback": 42.5, "forward": 5, "max_iter": 50, "max_depth": 3, "learning_rate": 0.05}),
        (TrendPullback, {"trend_period": 100.5, "rsi_period": 7, "dip_threshold": 35, "trim_threshold": 80}),
    ],
)
def test_non_integer_floats_rejected_for_integer_params(cls, fractional_params):
    assert not cls().is_valid_params(fractional_params)


def test_kalman_trend_prefix_invariance_with_nonpositive_suffix_bars():
    """Appending 0.0 or negative bars must never switch earlier bars from log space to raw space."""
    strat = KalmanTrend()
    vals = [100.0, 30.0, 40.0, 300.0, 150.0, 30.0, 350.0]
    s_base = pd.Series(vals, index=pd.date_range("2022-01-03", periods=len(vals), freq="B"), dtype=float)
    s_zero = pd.Series(vals + [0.0], index=pd.date_range("2022-01-03", periods=len(vals) + 1, freq="B"), dtype=float)
    s_neg = pd.Series(
        vals + [-5.0, 0.0], index=pd.date_range("2022-01-03", periods=len(vals) + 2, freq="B"), dtype=float
    )

    p_base = strat.generate_positions({"close": s_base}, entry_z=0.25)
    p_zero = strat.generate_positions({"close": s_zero}, entry_z=0.25)
    p_neg = strat.generate_positions({"close": s_neg}, entry_z=0.25)

    assert np.isfinite(p_zero.to_numpy()).all()
    assert np.isfinite(p_neg.to_numpy()).all()
    assert np.array_equal(p_zero.iloc[: len(vals)].to_numpy(), p_base.to_numpy())
    assert np.array_equal(p_neg.iloc[: len(vals)].to_numpy(), p_base.to_numpy())

    # All non-positive series returns clean 0.0
    s_all_nonpos = pd.Series([0.0, -2.0, -5.0], index=pd.date_range("2022-01-03", periods=3, freq="B"), dtype=float)
    p_nonpos = strat.generate_positions({"close": s_all_nonpos}, entry_z=0.25)
    assert (p_nonpos == 0.0).all()


@pytest.mark.parametrize(
    ("cls", "bad_kwargs"),
    [
        (KAMA, {"er_period": 10, "fast_period": 30, "slow_period": 15}),
        (Keltner, {"ema_period": 20, "atr_period": 14, "multiplier": 0.0}),
        (HMA, {"period": 1, "mode": "price_cross"}),
        (Ichimoku, {"tenkan": 26, "kijun": 20, "senkou_b": 52}),
        (ParabolicSAR, {"af_start": 0.3, "af_step": 0.02, "af_max": 0.2}),
        (ADXDMI, {"period": 1, "adx_threshold": 20}),
        (Chandelier, {"period": 20, "atr_period": 14, "multiplier": -1.0}),
        (TSI, {"long_period": 10, "short_period": 15, "signal_period": 7}),
        (SharpeMomentum, {"lookback": 21, "vol_lookback": 1, "entry_ir": 0.3}),
        (KalmanTrend, {"process_noise": 0.0, "obs_noise": 1.0, "entry_z": 0.5}),
        (MLHistGBDT, {"lookback": 42, "forward": 0, "max_iter": 50, "max_depth": 3, "learning_rate": 0.05}),
        (TrendPullback, {"trend_period": 50, "rsi_period": 7, "dip_threshold": 80, "trim_threshold": 70}),
    ],
)
def test_generate_positions_raises_value_error_on_invalid_direct_params(cls, bad_kwargs):
    data = _make_ohlcv(n=100, seed=12)
    with pytest.raises(ValueError, match="Invalid"):
        cls().generate_positions(data, **bad_kwargs)


def test_ml_hist_gbdt_first_fit_caps_openmp_threads_in_fresh_process():
    """Verify OpenMP runtime is loaded BEFORE threadpool_limits(1) on the very first fit."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parent.parent)
    code = """
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info
from momentum_lab.extra_strategies import MLHistGBDT

seen_omp = []
orig_make_model = MLHistGBDT._make_model

def spy_make_model(self, *args, **kwargs):
    if not seen_omp:
        seen_omp.extend([d for d in threadpool_info() if d.get("user_api") == "openmp"])
    return orig_make_model(self, *args, **kwargs)

MLHistGBDT._make_model = spy_make_model

rng = np.random.RandomState(42)
idx = pd.date_range("2020-01-01", periods=320, freq="B")
close = pd.Series(100.0 * np.cumprod(1.0 + 0.01 * rng.randn(320)), index=idx)
pos = MLHistGBDT().generate_positions({"close": close}, lookback=42, forward=5, max_iter=10)
assert np.isfinite(pos.to_numpy()).all()
if seen_omp:
    assert all(d["num_threads"] == 1 for d in seen_omp), f"OpenMP not capped on first fit: {seen_omp}"
"""
    env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONPATH": repo_root}
    res = subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=repo_root, capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
