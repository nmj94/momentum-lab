"""Regression tests for v0.20 strategy expansion and signal/robustness audit fixes."""

import numpy as np
import pandas as pd
import pytest

from momentum_lab.data import compute_features
from momentum_lab.indicators import IndicatorDAG
from momentum_lab.robustness import robustness_check
from momentum_lab.strategies import (
    CLASSIC_STRATEGIES,
    COMBO_STRATEGIES,
    ML_STRATEGIES,
    STRATEGY_REGISTRY,
    get_strategy,
)


def test_v20_registry_exposes_all_38_strategies():
    assert len(STRATEGY_REGISTRY) == 38
    assert len(ML_STRATEGIES) == 9
    assert len(COMBO_STRATEGIES) == 4
    assert len(CLASSIC_STRATEGIES) == 29
    assert "ml_hist_gbdt" in ML_STRATEGIES
    assert "trend_pullback" in COMBO_STRATEGIES
    assert "sharpe_mom" in CLASSIC_STRATEGIES


def test_flat_price_neutrality_across_features_dag_and_strategies():
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    flat = pd.Series(100.0, index=idx)
    df = pd.DataFrame({"open": flat, "high": flat, "low": flat, "close": flat, "volume": 1000.0}, index=idx)
    feats = compute_features(df)
    assert np.allclose(feats["rsi_14"].dropna(), 50.0)
    assert np.allclose(feats["bb_pos_20_2.0"].dropna(), 0.5)

    data = {"close": flat, "high": flat, "low": flat, "open": flat, "volume": df["volume"]}
    dag = IndicatorDAG(data)
    assert np.allclose(dag.rsi(14).dropna(), 50.0)
    assert np.allclose(dag.zscore(20).dropna(), 0.0)

    rsi_pos = get_strategy("rsi").generate_positions(data, period=14, buy_threshold=55, sell_threshold=45)
    assert (rsi_pos == 0.0).all()


def test_bollinger_lagged_channel_can_break_out_on_small_period():
    idx = pd.date_range("2024-01-01", periods=30, freq="D")
    prices = pd.Series([100.0] * 20 + [108.0] * 10, index=idx)
    pos = get_strategy("bollinger").generate_positions(
        {"close": prices}, period=5, num_std=2.5, mode="breakout", long_short=False
    )
    assert pos.iloc[20] == 1.0


def test_zscore_exits_on_single_bar_gap_across_band():
    idx = pd.date_range("2024-01-01", periods=40, freq="D")
    vals = [100.0 + (i % 2) * 0.2 for i in range(25)] + [110.0, 92.0] + [92.0] * 13
    close = pd.Series(vals, index=idx)
    pos = get_strategy("zscore").generate_positions(
        {"close": close}, lookback=10, entry_z=1.5, exit_z=0.5, mode="momentum", long_short=False
    )
    assert pos.iloc[25] == 1.0
    assert pos.iloc[26] == 0.0


def test_ensemble_long_only_cancels_minority_bull_with_bear_votes():
    idx = pd.date_range("2024-01-01", periods=80, freq="D")
    # Secular decline with tiny recent bounce so 1 fast member is +1 while 2 slow members are -1
    vals = np.linspace(120.0, 80.0, 75).tolist() + [80.5, 81.0, 81.5, 82.0, 82.5]
    close = pd.Series(vals, index=idx)
    pos = get_strategy("ensemble").generate_positions(
        {"close": close},
        strategies=("tsmom_3", "tsmom_30", "tsmom_60"),
        vote_threshold=0.2,
        long_short=False,
    )
    assert pos.iloc[-1] == 0.0


def test_regime_aware_cash_mode_never_emits_negative_positions():
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-01", periods=300, freq="D")
    rets = rng.normal(-0.003, 0.025, size=300)
    rets[220:240] -= 0.03
    close = pd.Series(100.0 * np.cumprod(1.0 + rets), index=idx)
    data = {"close": close, "high": close * 1.01, "low": close * 0.99, "annualization": 252}
    pos = get_strategy("regime_aware").generate_positions(data, bearish_mode="cash")
    assert (pos >= 0.0).all()


def test_robustness_negative_baseline_plateau_not_marked_degraded(monkeypatch):
    import momentum_lab.robustness as rob_mod

    monkeypatch.setattr(rob_mod, "_val_sharpe", lambda *args, **kwargs: -1.0)
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    df = pd.DataFrame({"close": np.linspace(100.0, 90.0, 60)}, index=idx)
    periods = {"val": (idx[20], idx[59])}
    res = robustness_check(
        {"close": df["close"]},
        df,
        periods,
        "tsmom",
        {"lookback": 10, "threshold": 0.01, "skip_recent": 1, "signal_smooth": 2},
    )
    assert res["pct_degrade"] == pytest.approx(0.0)
    assert res["grade"] == "D"
