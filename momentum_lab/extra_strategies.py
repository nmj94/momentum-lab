"""extra_strategies.py - 12 institutional-grade technical, CTA, ML, and adaptive strategies.

Strategies:
    Classic / Technical Trend & Breakout (8):
        KAMA (kama): Kaufman Adaptive Moving Average via Efficiency Ratio
        Keltner (keltner): Keltner Channel breakout with optional TTM Squeeze filter
        HMA (hma): Hull Moving Average zero-lag trend (price cross / slope)
        Ichimoku (ichimoku): Strictly causal Ichimoku Kinko Hyo cloud breakout
        ParabolicSAR (parabolic_sar): Wilder's Parabolic Stop-and-Reverse
        ADXDMI (adx_dmi): Wilder's +DI/-DI crossover gated by ADX strength
        Chandelier (chandelier): Chuck LeBeau's ATR Chandelier trailing-stop breakout
        TSI (tsi): William Blau's True Strength Index double-smoothed momentum
    Quantitative / CTA Statistical Momentum (2):
        SharpeMomentum (sharpe_mom): Risk-adjusted / Information-Ratio CTA momentum
        KalmanTrend (kalman_trend): Causal 2-state Local Linear Trend Kalman filter
    Machine Learning Walk-Forward (1):
        MLHistGBDT (ml_hist_gbdt): Walk-forward Histogram Gradient Boosting classifier
    Adaptive / Combo (1):
        TrendPullback (trend_pullback): Macro trend core + RSI pullback boost / spike trim
"""

from typing import ClassVar

import numpy as np
import pandas as pd

from .strategies import BaseStrategy, _MLBase, _wma

_NUM_TYPES = (int, float, np.integer, np.floating)


def _is_finite_num(val) -> bool:
    return not isinstance(val, bool) and isinstance(val, _NUM_TYPES) and bool(np.isfinite(float(val)))


def _is_pos_int(val, minimum: int = 1) -> bool:
    return _is_finite_num(val) and float(val).is_integer() and int(val) >= minimum


def _valid_universal(params: dict) -> bool:
    pos_size = params.get("position_size", 1.0)
    sig_smooth = params.get("signal_smooth", 0)
    if not _is_finite_num(pos_size) or float(pos_size) <= 0.0:
        return False
    return _is_finite_num(sig_smooth) and (float(sig_smooth) == 0.0 or float(sig_smooth) >= 1.0)


def _ohlc(data: dict) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Extract float (high, low, close) aligned to close.index with close-only fallback."""
    close = data["close"].astype(float)
    high_raw = data.get("high")
    low_raw = data.get("low")
    high = close if high_raw is None else high_raw.astype(float).reindex(close.index)
    low = close if low_raw is None else low_raw.astype(float).reindex(close.index)
    return high, low, close


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Strictly causal Wilder True Range."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1, skipna=True)
    tr[close.isna() | high.isna() | low.isna()] = np.nan
    return tr


def _safe_wma(series: pd.Series, period: int) -> pd.Series:
    """Wrapper around _wma handling series shorter than period cleanly."""
    period = int(period)
    n = len(series)
    if n == 0:
        return series.astype(float).copy()
    if period <= 1:
        return series.astype(float).copy()
    if n < period:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return _wma(series, period)


def _bar_eps(close: pd.Series, scale: float = 1e-12) -> pd.Series:
    """Elementwise causal floating-point deadzone to suppress 1-ULP flat-price noise."""
    return scale * close.abs().clip(lower=1.0)


# =====================================================================
# 1. Classic / Technical Trend & Breakout (8)
# =====================================================================


class KAMA(BaseStrategy):
    """Kaufman Adaptive Moving Average strategy using Efficiency Ratio."""

    name = "kama"
    param_grid: ClassVar[dict] = {
        "er_period": [5, 8, 10, 15, 21, 30, 50],
        "fast_period": [2, 3, 5, 8],
        "slow_period": [15, 20, 30, 50, 75],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        er_p = params.get("er_period", 10)
        fast_p = params.get("fast_period", 2)
        slow_p = params.get("slow_period", 30)
        if not (_is_pos_int(er_p, 1) and _is_pos_int(fast_p, 1) and _is_pos_int(slow_p, 2)):
            return False
        return int(fast_p) < int(slow_p)

    def generate_positions(self, data, er_period=10, fast_period=2, slow_period=30, long_short=True):
        if not self.is_valid_params(
            {"er_period": er_period, "fast_period": fast_period, "slow_period": slow_period, "long_short": long_short}
        ):
            raise ValueError("Invalid KAMA parameters")
        er_period = int(er_period)
        fast_period = int(fast_period)
        slow_period = int(slow_period)
        close = data["close"].astype(float)
        n = len(close)
        if n == 0:
            return close.copy()
        if n <= er_period:
            return pd.Series(0.0, index=close.index, dtype=float)

        direction = (close - close.shift(er_period)).abs()
        volatility = close.diff().abs().rolling(er_period, min_periods=er_period).sum()

        dir_arr = direction.to_numpy(dtype=float)
        vol_arr = volatility.to_numpy(dtype=float)
        c_arr = close.to_numpy(dtype=float)

        fast_sc = 2.0 / (fast_period + 1.0)
        slow_sc = 2.0 / (slow_period + 1.0)
        span_sc = fast_sc - slow_sc

        kama = np.full(n, np.nan, dtype=float)
        seeded = False
        prev_kama = 0.0
        for i in range(n):
            ci = c_arr[i]
            di = dir_arr[i]
            vi = vol_arr[i]
            if not (np.isfinite(ci) and np.isfinite(di) and np.isfinite(vi)):
                if seeded:
                    kama[i] = prev_kama
                continue
            er = di / vi if vi > 1e-12 else 0.0
            sc = (er * span_sc + slow_sc) ** 2
            if not seeded:
                prev_kama = ci
                kama[i] = prev_kama
                seeded = True
            else:
                prev_kama = prev_kama + sc * (ci - prev_kama)
                kama[i] = prev_kama

        kama_s = pd.Series(kama, index=close.index, dtype=float)
        eps = _bar_eps(close)
        diff = close - kama_s
        pos = pd.Series(0.0, index=close.index, dtype=float)
        pos[diff > eps] = 1.0
        if long_short:
            pos[diff < -eps] = -1.0
        return pos


class Keltner(BaseStrategy):
    """Keltner Channel breakout with optional Bollinger-inside-Keltner TTM Squeeze filter."""

    name = "keltner"
    param_grid: ClassVar[dict] = {
        "ema_period": [10, 15, 20, 30, 50, 75],
        "atr_period": [10, 14, 21],
        "multiplier": [1.0, 1.5, 2.0, 2.5, 3.0],
        "squeeze_filter": [False, True],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        ema_p = params.get("ema_period", 20)
        atr_p = params.get("atr_period", 14)
        mult = params.get("multiplier", 2.0)
        if not (_is_pos_int(ema_p, 2) and _is_pos_int(atr_p, 2)):
            return False
        return _is_finite_num(mult) and float(mult) > 0.0

    def generate_positions(
        self, data, ema_period=20, atr_period=14, multiplier=2.0, squeeze_filter=False, long_short=True
    ):
        if not self.is_valid_params(
            {
                "ema_period": ema_period,
                "atr_period": atr_period,
                "multiplier": multiplier,
                "squeeze_filter": squeeze_filter,
                "long_short": long_short,
            }
        ):
            raise ValueError("Invalid Keltner parameters")
        ema_period = int(ema_period)
        atr_period = int(atr_period)
        multiplier = float(multiplier)
        high, low, close = _ohlc(data)
        n = len(close)
        if n == 0:
            return close.copy()

        ema = close.ewm(span=ema_period, min_periods=ema_period, adjust=False).mean()
        tr = _true_range(high, low, close)
        atr = tr.ewm(alpha=1.0 / atr_period, min_periods=atr_period, adjust=False).mean()

        kc_upper = ema + multiplier * atr
        kc_lower = ema - multiplier * atr

        if squeeze_filter:
            bb_ma = close.rolling(ema_period, min_periods=ema_period).mean()
            bb_std = close.rolling(ema_period, min_periods=ema_period).std(ddof=0)
            bb_upper = bb_ma + 2.0 * bb_std
            bb_lower = bb_ma - 2.0 * bb_std
            squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)
            # Allow breakouts firing out of a squeeze active on bar t or within the prior 4 bars.
            entry_gate = (squeeze_on.rolling(5, min_periods=1).max() > 0).to_numpy(dtype=bool)
        else:
            entry_gate = np.ones(n, dtype=bool)

        c_arr = close.to_numpy(dtype=float)
        ema_arr = ema.to_numpy(dtype=float)
        ku_arr = kc_upper.to_numpy(dtype=float)
        kl_arr = kc_lower.to_numpy(dtype=float)
        eps_arr = _bar_eps(close).to_numpy(dtype=float)

        pos = np.zeros(n, dtype=float)
        state = 0.0
        for i in range(n):
            ci = c_arr[i]
            emai = ema_arr[i]
            kui = ku_arr[i]
            kli = kl_arr[i]
            epsi = eps_arr[i]
            if not (np.isfinite(ci) and np.isfinite(emai) and np.isfinite(kui) and np.isfinite(kli)):
                pos[i] = state
                continue

            if (state > 0.0 and ci < emai - epsi) or (state < 0.0 and ci > emai + epsi):
                state = 0.0

            if entry_gate[i]:
                if ci > kui + epsi:
                    state = 1.0
                elif ci < kli - epsi:
                    state = -1.0 if long_short else 0.0

            pos[i] = state
        return pd.Series(pos, index=close.index, dtype=float)


class HMA(BaseStrategy):
    """Hull Moving Average zero-lag trend strategy."""

    name = "hma"
    param_grid: ClassVar[dict] = {
        "period": [6, 9, 12, 16, 20, 25, 30, 42, 55, 75, 100, 150, 200],
        "mode": ["price_cross", "slope"],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        period = params.get("period", 20)
        mode = params.get("mode", "price_cross")
        return _is_pos_int(period, 2) and mode in ("price_cross", "slope")

    def generate_positions(self, data, period=20, mode="price_cross", long_short=True):
        if not self.is_valid_params({"period": period, "mode": mode, "long_short": long_short}):
            raise ValueError("Invalid HMA parameters")
        period = int(period)
        close = data["close"].astype(float)
        if close.empty:
            return close.copy()

        half_p = max(1, period // 2)
        sqrt_p = max(1, round(float(np.sqrt(period))))

        wma_half = _safe_wma(close, half_p)
        wma_full = _safe_wma(close, period)
        raw_hma = 2.0 * wma_half - wma_full
        hma = _safe_wma(raw_hma, sqrt_p)

        eps = _bar_eps(close)
        sig = hma.diff() if mode == "slope" else close - hma

        pos = pd.Series(0.0, index=close.index, dtype=float)
        pos[sig > eps] = 1.0
        if long_short:
            pos[sig < -eps] = -1.0
        return pos


class Ichimoku(BaseStrategy):
    """Strictly causal Ichimoku Kinko Hyo cloud breakout & TK alignment strategy."""

    name = "ichimoku"
    param_grid: ClassVar[dict] = {
        "tenkan": [5, 7, 9, 12, 15],
        "kijun": [15, 20, 26, 30, 42],
        "senkou_b": [30, 42, 52, 65, 104],
        "use_cloud_lag": [True, False],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        tenkan = params.get("tenkan", 9)
        kijun = params.get("kijun", 26)
        senkou_b = params.get("senkou_b", 52)
        if not (_is_pos_int(tenkan, 1) and _is_pos_int(kijun, 2) and _is_pos_int(senkou_b, 3)):
            return False
        return int(tenkan) < int(kijun) < int(senkou_b)

    def generate_positions(self, data, tenkan=9, kijun=26, senkou_b=52, use_cloud_lag=True, long_short=True):
        if not self.is_valid_params(
            {
                "tenkan": tenkan,
                "kijun": kijun,
                "senkou_b": senkou_b,
                "use_cloud_lag": use_cloud_lag,
                "long_short": long_short,
            }
        ):
            raise ValueError("Invalid Ichimoku parameters")
        tenkan = int(tenkan)
        kijun = int(kijun)
        senkou_b = int(senkou_b)
        high, low, close = _ohlc(data)
        if close.empty:
            return close.copy()

        tenkan_sen = 0.5 * (
            high.rolling(tenkan, min_periods=tenkan).max() + low.rolling(tenkan, min_periods=tenkan).min()
        )
        kijun_sen = 0.5 * (high.rolling(kijun, min_periods=kijun).max() + low.rolling(kijun, min_periods=kijun).min())
        span_a = 0.5 * (tenkan_sen + kijun_sen)
        span_b = 0.5 * (
            high.rolling(senkou_b, min_periods=senkou_b).max() + low.rolling(senkou_b, min_periods=senkou_b).min()
        )

        # Positive shift only: cloud plotted at bar t was computed kijun bars earlier (zero lookahead).
        if use_cloud_lag:
            span_a = span_a.shift(int(kijun))
            span_b = span_b.shift(int(kijun))

        ready = span_a.notna() & span_b.notna() & tenkan_sen.notna() & kijun_sen.notna() & close.notna()
        cloud_top = pd.Series(np.where(ready, np.maximum(span_a, span_b), np.nan), index=close.index, dtype=float)
        cloud_bot = pd.Series(np.where(ready, np.minimum(span_a, span_b), np.nan), index=close.index, dtype=float)

        eps = _bar_eps(close)
        bull = ready & (close > cloud_top + eps) & (tenkan_sen > kijun_sen + eps)
        bear = ready & (close < cloud_bot - eps) & (tenkan_sen < kijun_sen - eps)

        pos = pd.Series(0.0, index=close.index, dtype=float)
        pos[bull] = 1.0
        if long_short:
            pos[bear] = -1.0
        return pos


class ParabolicSAR(BaseStrategy):
    """Wilder's Parabolic Stop and Reverse (SAR) trend-following strategy."""

    name = "parabolic_sar"
    param_grid: ClassVar[dict] = {
        "af_start": [0.01, 0.015, 0.02, 0.025, 0.03],
        "af_step": [0.01, 0.015, 0.02, 0.025, 0.03],
        "af_max": [0.10, 0.15, 0.20, 0.25, 0.30, 0.40],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        af_start = params.get("af_start", 0.02)
        af_step = params.get("af_step", 0.02)
        af_max = params.get("af_max", 0.20)
        if not (_is_finite_num(af_start) and _is_finite_num(af_step) and _is_finite_num(af_max)):
            return False
        s, step, m = float(af_start), float(af_step), float(af_max)
        return s > 0.0 and step > 0.0 and m > 0.0 and s <= m <= 1.0

    def generate_positions(self, data, af_start=0.02, af_step=0.02, af_max=0.20, long_short=True):
        if not self.is_valid_params(
            {"af_start": af_start, "af_step": af_step, "af_max": af_max, "long_short": long_short}
        ):
            raise ValueError("Invalid ParabolicSAR parameters")
        high, low, close = _ohlc(data)
        n = len(close)
        if n == 0:
            return close.copy()

        h = high.to_numpy(dtype=float)
        l = low.to_numpy(dtype=float)
        c = close.to_numpy(dtype=float)

        pos = np.zeros(n, dtype=float)
        trend = 0
        have_seed = False
        prev1_h = prev2_h = 0.0
        prev1_l = prev2_l = 0.0
        prev1_c = 0.0
        sar = 0.0
        ep = 0.0
        af = float(af_start)

        for i in range(n):
            hi, li, ci = h[i], l[i], c[i]
            if not (np.isfinite(hi) and np.isfinite(li) and np.isfinite(ci)):
                if trend == 1:
                    pos[i] = 1.0
                elif trend == -1 and long_short:
                    pos[i] = -1.0
                continue

            if hi < li:
                hi, li = li, hi

            if not have_seed:
                prev1_h = prev2_h = hi
                prev1_l = prev2_l = li
                prev1_c = ci
                have_seed = True
                continue

            eps = 1e-12 * max(abs(ci), 1.0)
            if trend == 0:
                if ci > prev1_c + eps or (abs(ci - prev1_c) <= eps and hi > prev1_h + eps and li >= prev1_l - eps):
                    trend = 1
                    sar = min(prev1_l, li)
                    ep = max(prev1_h, hi)
                    af = float(af_start)
                elif ci < prev1_c - eps or (abs(ci - prev1_c) <= eps and li < prev1_l - eps and hi <= prev1_h + eps):
                    trend = -1
                    sar = max(prev1_h, hi)
                    ep = min(prev1_l, li)
                    af = float(af_start)
                prev2_h, prev1_h = prev1_h, hi
                prev2_l, prev1_l = prev1_l, li
                prev1_c = ci
                pos[i] = 1.0 if trend == 1 else (-1.0 if (trend == -1 and long_short) else 0.0)
                continue

            next_sar = sar + af * (ep - sar)
            if trend == 1:
                next_sar = min(next_sar, prev1_l, prev2_l)
                if li < next_sar - eps:
                    trend = -1
                    sar = max(ep, hi, prev1_h)
                    ep = li
                    af = float(af_start)
                else:
                    sar = next_sar
                    if hi > ep + eps:
                        ep = hi
                        af = min(af + af_step, af_max)
            else:
                next_sar = max(next_sar, prev1_h, prev2_h)
                if hi > next_sar + eps:
                    trend = 1
                    sar = min(ep, li, prev1_l)
                    ep = hi
                    af = float(af_start)
                else:
                    sar = next_sar
                    if li < ep - eps:
                        ep = li
                        af = min(af + af_step, af_max)

            prev2_h, prev1_h = prev1_h, hi
            prev2_l, prev1_l = prev1_l, li
            prev1_c = ci
            pos[i] = 1.0 if trend == 1 else (-1.0 if long_short else 0.0)

        return pd.Series(pos, index=close.index, dtype=float)


class ADXDMI(BaseStrategy):
    """Wilder's +DI / -DI directional movement crossover gated by ADX trend strength."""

    name = "adx_dmi"
    param_grid: ClassVar[dict] = {
        "period": [5, 7, 10, 14, 20, 28, 35, 50],
        "adx_threshold": [10, 15, 20, 25, 30, 35, 40],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        period = params.get("period", 14)
        thresh = params.get("adx_threshold", 20)
        if not (_is_pos_int(period, 2) and _is_finite_num(thresh)):
            return False
        return 0.0 <= float(thresh) < 100.0

    def generate_positions(self, data, period=14, adx_threshold=20, long_short=True):
        if not self.is_valid_params({"period": period, "adx_threshold": adx_threshold, "long_short": long_short}):
            raise ValueError("Invalid ADXDMI parameters")
        period = int(period)
        high, low, close = _ohlc(data)
        if close.empty:
            return close.copy()

        up_move = high.diff()
        down_move = -low.diff()
        valid_bar = up_move.notna() & down_move.notna() & close.notna() & close.shift(1).notna()

        pdm = pd.Series(np.nan, index=close.index, dtype=float)
        mdm = pd.Series(np.nan, index=close.index, dtype=float)
        pdm[valid_bar] = np.where(
            (up_move[valid_bar] > down_move[valid_bar]) & (up_move[valid_bar] > 0.0),
            up_move[valid_bar],
            0.0,
        )
        mdm[valid_bar] = np.where(
            (down_move[valid_bar] > up_move[valid_bar]) & (down_move[valid_bar] > 0.0),
            down_move[valid_bar],
            0.0,
        )

        tr = _true_range(high, low, close)
        tr[~valid_bar] = np.nan

        alpha = 1.0 / float(period)
        atr = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
        plus_dm = pdm.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
        minus_dm = mdm.ewm(alpha=alpha, min_periods=period, adjust=False).mean()

        atr_arr = atr.to_numpy(dtype=float)
        pdm_arr = plus_dm.to_numpy(dtype=float)
        mdm_arr = minus_dm.to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            pdi_arr = np.where(np.isnan(atr_arr), np.nan, np.where(atr_arr > 1e-12, 100.0 * pdm_arr / atr_arr, 0.0))
            mdi_arr = np.where(np.isnan(atr_arr), np.nan, np.where(atr_arr > 1e-12, 100.0 * mdm_arr / atr_arr, 0.0))
            di_sum = pdi_arr + mdi_arr
            dx_arr = np.where(
                np.isnan(di_sum), np.nan, np.where(di_sum > 1e-12, 100.0 * np.abs(pdi_arr - mdi_arr) / di_sum, 0.0)
            )

        dx = pd.Series(dx_arr, index=close.index, dtype=float)
        adx = dx.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
        plus_di = pd.Series(pdi_arr, index=close.index, dtype=float)
        minus_di = pd.Series(mdi_arr, index=close.index, dtype=float)

        trending = adx >= float(adx_threshold)
        pos = pd.Series(0.0, index=close.index, dtype=float)
        pos[trending & (plus_di > minus_di + 1e-9)] = 1.0
        if long_short:
            pos[trending & (minus_di > plus_di + 1e-9)] = -1.0
        return pos


class Chandelier(BaseStrategy):
    """Chuck LeBeau's ATR Chandelier trailing-stop channel breakout strategy."""

    name = "chandelier"
    param_grid: ClassVar[dict] = {
        "period": [10, 15, 20, 22, 30, 55, 100],
        "atr_period": [10, 14, 22],
        "multiplier": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        period = params.get("period", 22)
        atr_p = params.get("atr_period", 22)
        mult = params.get("multiplier", 3.0)
        if not (_is_pos_int(period, 2) and _is_pos_int(atr_p, 2)):
            return False
        return _is_finite_num(mult) and float(mult) > 0.0

    def generate_positions(self, data, period=22, atr_period=22, multiplier=3.0, long_short=True):
        if not self.is_valid_params(
            {"period": period, "atr_period": atr_period, "multiplier": multiplier, "long_short": long_short}
        ):
            raise ValueError("Invalid Chandelier parameters")
        period = int(period)
        atr_period = int(atr_period)
        multiplier = float(multiplier)
        high, low, close = _ohlc(data)
        n = len(close)
        if n == 0:
            return close.copy()

        hh = high.rolling(period, min_periods=period).max()
        ll = low.rolling(period, min_periods=period).min()
        tr = _true_range(high, low, close)
        atr = tr.ewm(alpha=1.0 / float(atr_period), min_periods=atr_period, adjust=False).mean()

        c_arr = close.to_numpy(dtype=float)
        hh_arr = hh.to_numpy(dtype=float)
        ll_arr = ll.to_numpy(dtype=float)
        atr_arr = atr.to_numpy(dtype=float)
        eps_arr = _bar_eps(close).to_numpy(dtype=float)

        pos = np.zeros(n, dtype=float)
        state = 0.0
        active_stop = np.nan

        for i in range(1, n):
            ci = c_arr[i]
            prev_hh = hh_arr[i - 1]
            prev_ll = ll_arr[i - 1]
            cur_hh = hh_arr[i]
            cur_ll = ll_arr[i]
            cur_atr = atr_arr[i]
            epsi = eps_arr[i]

            if not (np.isfinite(ci) and np.isfinite(prev_hh) and np.isfinite(prev_ll) and np.isfinite(cur_atr)):
                pos[i] = state
                continue

            # Check causal trailing stop from bar i-1 before considering new entries.
            if state > 0.0:
                if ci < active_stop - epsi:
                    state = 0.0
                    active_stop = np.nan
                else:
                    active_stop = max(active_stop, cur_hh - multiplier * cur_atr)
            elif state < 0.0:
                if ci > active_stop + epsi:
                    state = 0.0
                    active_stop = np.nan
                else:
                    active_stop = min(active_stop, cur_ll + multiplier * cur_atr)

            # Breakout entry against strictly prior period high/low (zero lookahead).
            if state == 0.0:
                if ci > prev_hh + epsi:
                    state = 1.0
                    active_stop = cur_hh - multiplier * cur_atr
                elif ci < prev_ll - epsi and long_short:
                    state = -1.0
                    active_stop = cur_ll + multiplier * cur_atr
            elif state > 0.0 and ci < prev_ll - epsi:
                state = -1.0 if long_short else 0.0
                active_stop = (cur_ll + multiplier * cur_atr) if long_short else np.nan
            elif state < 0.0 and ci > prev_hh + epsi:
                state = 1.0
                active_stop = cur_hh - multiplier * cur_atr

            pos[i] = state

        return pd.Series(pos, index=close.index, dtype=float)


class TSI(BaseStrategy):
    """William Blau's True Strength Index double-smoothed momentum oscillator."""

    name = "tsi"
    param_grid: ClassVar[dict] = {
        "long_period": [13, 20, 25, 32, 40, 50],
        "short_period": [5, 7, 10, 13, 18],
        "signal_period": [5, 9, 13],
        "mode": ["zero", "signal"],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        long_p = params.get("long_period", 25)
        short_p = params.get("short_period", 13)
        sig_p = params.get("signal_period", 7)
        mode = params.get("mode", "zero")
        if not (_is_pos_int(short_p, 1) and _is_pos_int(long_p, 2) and _is_pos_int(sig_p, 1)):
            return False
        return int(short_p) < int(long_p) and mode in ("zero", "signal")

    def generate_positions(self, data, long_period=25, short_period=13, signal_period=7, mode="zero", long_short=True):
        if not self.is_valid_params(
            {
                "long_period": long_period,
                "short_period": short_period,
                "signal_period": signal_period,
                "mode": mode,
                "long_short": long_short,
            }
        ):
            raise ValueError("Invalid TSI parameters")
        long_period = int(long_period)
        short_period = int(short_period)
        signal_period = int(signal_period)
        close = data["close"].astype(float)
        if close.empty:
            return close.copy()

        mom = close.diff()
        pc_ds = (
            mom.ewm(span=long_period, min_periods=long_period, adjust=False)
            .mean()
            .ewm(span=short_period, min_periods=short_period, adjust=False)
            .mean()
        )
        abs_pc_ds = (
            mom.abs()
            .ewm(span=long_period, min_periods=long_period, adjust=False)
            .mean()
            .ewm(span=short_period, min_periods=short_period, adjust=False)
            .mean()
        )

        num = pc_ds.to_numpy(dtype=float)
        den = abs_pc_ds.to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            tsi_arr = np.where(np.isnan(den) | np.isnan(num), np.nan, np.where(den > 1e-12, 100.0 * num / den, 0.0))
        tsi = pd.Series(tsi_arr, index=close.index, dtype=float)

        if mode == "signal":
            sig_line = tsi.ewm(span=signal_period, min_periods=signal_period, adjust=False).mean()
            trigger = tsi - sig_line
        else:
            trigger = tsi

        pos = pd.Series(0.0, index=close.index, dtype=float)
        pos[trigger > 1e-9] = 1.0
        if long_short:
            pos[trigger < -1e-9] = -1.0
        return pos


# =====================================================================
# 2. Quantitative / CTA Statistical Momentum (2)
# =====================================================================


class SharpeMomentum(BaseStrategy):
    """Institutional CTA Risk-Adjusted / Information-Ratio Momentum strategy."""

    name = "sharpe_mom"
    param_grid: ClassVar[dict] = {
        "lookback": [10, 21, 42, 63, 126, 252],
        "vol_lookback": [10, 21, 63],
        "entry_ir": [0.0, 0.3, 0.6, 1.0],
        "vol_target": [0.0, 0.12, 0.20],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        lb = params.get("lookback", 63)
        vol_lb = params.get("vol_lookback", 21)
        entry_ir = params.get("entry_ir", 0.5)
        vol_target = params.get("vol_target", 0.0)
        if not (_is_pos_int(lb, 1) and _is_pos_int(vol_lb, 2)):
            return False
        if not _is_finite_num(entry_ir) or float(entry_ir) < 0.0:
            return False
        return vol_target is None or (_is_finite_num(vol_target) and float(vol_target) >= 0.0)

    def generate_positions(self, data, lookback=63, vol_lookback=21, entry_ir=0.5, vol_target=0.0, long_short=True):
        if not self.is_valid_params(
            {
                "lookback": lookback,
                "vol_lookback": vol_lookback,
                "entry_ir": entry_ir,
                "vol_target": vol_target,
                "long_short": long_short,
            }
        ):
            raise ValueError("Invalid SharpeMomentum parameters")
        lookback = int(lookback)
        vol_lookback = int(vol_lookback)
        close = data["close"].astype(float)
        if close.empty:
            return close.copy()

        ann = float(data.get("annualization", 252.0))
        ret = close.pct_change(lookback)
        bar_std = close.pct_change().rolling(vol_lookback, min_periods=vol_lookback).std()
        horizon_vol = bar_std * np.sqrt(float(lookback))

        ret_arr = ret.to_numpy(dtype=float)
        hvol_arr = horizon_vol.to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ir_arr = np.where(
                np.isnan(ret_arr) | np.isnan(hvol_arr),
                np.nan,
                np.where(hvol_arr > 1e-12, ret_arr / hvol_arr, 0.0),
            )
        ir = pd.Series(ir_arr, index=close.index, dtype=float)

        raw = pd.Series(0.0, index=close.index, dtype=float)
        thresh = max(float(entry_ir), 0.0)
        raw[ir > thresh + 1e-12] = 1.0
        if long_short:
            raw[ir < -(thresh + 1e-12)] = -1.0

        if vol_target is not None and float(vol_target) > 0.0:
            ann_vol = (bar_std * np.sqrt(ann)).to_numpy(dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                scale_arr = np.where(
                    np.isfinite(ann_vol) & (ann_vol > 1e-12),
                    np.clip(float(vol_target) / ann_vol, 0.0, 2.0),
                    0.0,
                )
            scale = pd.Series(scale_arr, index=close.index, dtype=float)
            return raw * scale

        return raw


class KalmanTrend(BaseStrategy):
    """Causal 2-state Local Linear Trend Kalman Filter tracking level and Studentized velocity."""

    name = "kalman_trend"
    param_grid: ClassVar[dict] = {
        "process_noise": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2],
        "obs_noise": [0.05, 0.2, 0.5, 1.0, 2.0, 5.0],
        "entry_z": [0.0, 0.25, 0.5, 1.0, 1.5, 2.0],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        q = params.get("process_noise", 1e-3)
        r = params.get("obs_noise", 1.0)
        ez = params.get("entry_z", 0.5)
        if not (_is_finite_num(q) and _is_finite_num(r) and _is_finite_num(ez)):
            return False
        return float(q) > 0.0 and float(r) > 0.0 and float(ez) >= 0.0

    def generate_positions(self, data, process_noise=1e-3, obs_noise=1.0, entry_z=0.5, long_short=True):
        if not self.is_valid_params(
            {
                "process_noise": process_noise,
                "obs_noise": obs_noise,
                "entry_z": entry_z,
                "long_short": long_short,
            }
        ):
            raise ValueError("Invalid KalmanTrend parameters")
        close = data["close"].astype(float)
        n = len(close)
        if n == 0:
            return close.copy()

        c_arr = close.to_numpy(dtype=float)
        finite_mask = np.isfinite(c_arr)
        pos_mask = finite_mask & (c_arr > 0.0)
        if not pos_mask.any():
            return pd.Series(0.0, index=close.index, dtype=float)

        # Always operate in log-price space and treat non-positive values as missing
        # observations so future <= 0 bars never alter earlier bar transforms.
        y = np.where(pos_mask, np.log(np.where(pos_mask, c_arr, 1.0)), np.nan)

        q0 = float(process_noise)
        q1 = q0 * q0
        r = float(obs_noise)
        ez = float(entry_z)
        scale_alpha = 0.05
        warmup_bars = 5

        pos = np.zeros(n, dtype=float)
        seeded = False
        valid_seen = 0
        level = 0.0
        vel = 0.0
        p00 = r
        p01 = 0.0
        p11 = q0
        sigma2_hat = 0.0

        for i in range(n):
            yi = y[i]
            if not np.isfinite(yi):
                if valid_seen >= warmup_bars and seeded:
                    pos[i] = pos[i - 1] if i > 0 else 0.0
                continue

            if not seeded:
                level = yi
                vel = 0.0
                p00 = r
                p01 = 0.0
                p11 = q0
                sigma2_hat = 0.0
                seeded = True
                valid_seen = 1
                continue

            valid_seen += 1

            # Predict step: x_{t|t-1} = F x_{t-1}, P_{t|t-1} = F P_{t-1} F' + Q
            pred_level = level + vel
            pred_vel = vel
            pp00 = p00 + 2.0 * p01 + p11 + q0
            pp01 = p01 + p11
            pp11 = p11 + q1

            innov = yi - pred_level
            s_var = pp00 + r
            k0 = pp00 / s_var
            k1 = pp01 / s_var

            # Posterior update
            level = pred_level + k0 * innov
            vel = pred_vel + k1 * innov
            p00 = (1.0 - k0) * pp00
            p01 = (1.0 - k0) * pp01
            p11 = pp11 - k1 * pp01

            # Causal concentrated variance calibration (Harvey 1989)
            std_innov2 = (innov * innov) / s_var
            if valid_seen == 2:
                sigma2_hat = std_innov2
            else:
                sigma2_hat = (1.0 - scale_alpha) * sigma2_hat + scale_alpha * std_innov2

            if valid_seen < warmup_bars:
                continue

            vel_var = max(sigma2_hat * p11, 0.0)
            if vel_var <= 1e-24 or abs(vel) <= 1e-13:
                z = 0.0
            else:
                z = vel / np.sqrt(vel_var)

            if z > ez + 1e-12:
                pos[i] = 1.0
            elif long_short and z < -(ez + 1e-12):
                pos[i] = -1.0

        return pd.Series(pos, index=close.index, dtype=float)


# =====================================================================
# 3. Machine Learning Walk-Forward (1)
# =====================================================================


class MLHistGBDT(_MLBase):
    """Walk-forward Histogram Gradient Boosting classifier (pure scikit-learn, no libomp required)."""

    name = "ml_hist_gbdt"
    param_grid: ClassVar[dict] = {
        "lookback": [42, 84],
        "forward": [5],
        "max_iter": [50, 100],
        "max_depth": [2, 4],
        "learning_rate": [0.03, 0.08, 0.15],
        "long_short": [True, False],
        "retrain": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        lookback = params.get("lookback", 42)
        forward = params.get("forward", 5)
        max_iter = params.get("max_iter", 50)
        max_depth = params.get("max_depth", 3)
        lr = params.get("learning_rate", 0.05)
        if not (_is_pos_int(lookback, 2) and _is_pos_int(forward, 1) and _is_pos_int(max_iter, 1)):
            return False
        if max_depth is not None and not _is_pos_int(max_depth, 1):
            return False
        return _is_finite_num(lr) and 0.0 < float(lr) <= 1.0

    def _make_model(self, max_iter=50, max_depth=3, learning_rate=0.05):
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=int(max_iter),
            max_depth=None if max_depth is None else int(max_depth),
            learning_rate=float(learning_rate),
            min_samples_leaf=5,
            early_stopping=False,
            random_state=42,
        )

    def generate_positions(
        self,
        data,
        lookback=42,
        forward=5,
        max_iter=50,
        max_depth=3,
        learning_rate=0.05,
        long_short=True,
        retrain=True,
    ):
        if not self.is_valid_params(
            {
                "lookback": lookback,
                "forward": forward,
                "max_iter": max_iter,
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "long_short": long_short,
                "retrain": retrain,
            }
        ):
            raise ValueError("Invalid MLHistGBDT parameters")

        close = data["close"].astype(float)
        if close.empty:
            return close.copy()

        # Pre-load HistGradientBoosting's compiled OpenMP extension BEFORE entering
        # threadpool_limits(limits=1) so threadpoolctl caps OpenMP on the very first fit.
        import sklearn.ensemble._hist_gradient_boosting.gradient_boosting as _hgb_gb  # noqa: F401
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401
        from threadpoolctl import threadpool_limits

        lookback = int(lookback)
        forward = int(forward)
        feats, label = self._prepare_data(data, lookback, forward)

        def fn():
            return self._make_model(max_iter=max_iter, max_depth=max_depth, learning_rate=learning_rate)

        with threadpool_limits(limits=1):
            preds = self._walk_forward(feats, label, fn, train_size=lookback, step=63, retrain=retrain, forward=forward)
        return self._preds_to_positions(preds, long_short)


# =====================================================================
# 4. Adaptive / Combo (1)
# =====================================================================


class TrendPullback(BaseStrategy):
    """Macro trend core exposure with RSI oversold pullback boost and overbought spike trim."""

    name = "trend_pullback"
    param_grid: ClassVar[dict] = {
        "trend_period": [50, 100, 150, 200],
        "rsi_period": [3, 7, 14],
        "dip_threshold": [25, 35, 45],
        "trim_threshold": [70, 80, 85],
        "dip_boost": [1.25, 1.5],
        "long_short": [True, False],
    }

    def is_valid_params(self, params):
        if not super().is_valid_params(params) or not _valid_universal(params):
            return False
        tp = params.get("trend_period", 100)
        rp = params.get("rsi_period", 7)
        dip = params.get("dip_threshold", 35)
        trim = params.get("trim_threshold", 80)
        boost = params.get("dip_boost", 1.5)
        if not (_is_pos_int(tp, 2) and _is_pos_int(rp, 2) and int(rp) < int(tp)):
            return False
        if not (_is_finite_num(dip) and _is_finite_num(trim) and _is_finite_num(boost)):
            return False
        return 0.0 < float(dip) < float(trim) < 100.0 and float(boost) >= 1.0

    def generate_positions(
        self,
        data,
        trend_period=100,
        rsi_period=7,
        dip_threshold=35,
        trim_threshold=80,
        dip_boost=1.5,
        long_short=True,
    ):
        if not self.is_valid_params(
            {
                "trend_period": trend_period,
                "rsi_period": rsi_period,
                "dip_threshold": dip_threshold,
                "trim_threshold": trim_threshold,
                "dip_boost": dip_boost,
                "long_short": long_short,
            }
        ):
            raise ValueError("Invalid TrendPullback parameters")
        trend_period = int(trend_period)
        rsi_period = int(rsi_period)
        close = data["close"].astype(float)
        if close.empty:
            return close.copy()

        trend_ma = close.rolling(trend_period, min_periods=trend_period).mean()

        delta = close.diff()
        alpha = 1.0 / float(rsi_period)
        gain = delta.clip(lower=0.0).ewm(alpha=alpha, min_periods=rsi_period, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=alpha, min_periods=rsi_period, adjust=False).mean()

        g_arr = gain.to_numpy(dtype=float)
        l_arr = loss.to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rsi_arr = np.where(
                np.isnan(g_arr) | np.isnan(l_arr),
                np.nan,
                np.where(
                    (g_arr <= 1e-12) & (l_arr <= 1e-12),
                    50.0,
                    np.where(l_arr <= 1e-12, 100.0, 100.0 - 100.0 / (1.0 + g_arr / l_arr)),
                ),
            )
        rsi = pd.Series(rsi_arr, index=close.index, dtype=float)

        eps = _bar_eps(close)
        ready = trend_ma.notna() & rsi.notna() & close.notna()
        uptrend = ready & (close > trend_ma + eps)
        downtrend = ready & (close < trend_ma - eps)

        dip_f = float(dip_threshold)
        trim_f = float(trim_threshold)
        boost_f = float(dip_boost)

        pos = pd.Series(0.0, index=close.index, dtype=float)
        pos[uptrend] = 1.0
        pos[uptrend & (rsi <= dip_f)] = boost_f
        pos[uptrend & (rsi >= trim_f)] = 0.5

        if long_short:
            short_dip = 100.0 - dip_f
            short_trim = 100.0 - trim_f
            pos[downtrend] = -1.0
            pos[downtrend & (rsi >= short_dip)] = -boost_f
            pos[downtrend & (rsi <= short_trim)] = -0.5

        return pos


EXTRA_STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    "kama": KAMA,
    "keltner": Keltner,
    "hma": HMA,
    "ichimoku": Ichimoku,
    "parabolic_sar": ParabolicSAR,
    "adx_dmi": ADXDMI,
    "chandelier": Chandelier,
    "tsi": TSI,
    "sharpe_mom": SharpeMomentum,
    "kalman_trend": KalmanTrend,
    "ml_hist_gbdt": MLHistGBDT,
    "trend_pullback": TrendPullback,
}

EXTRA_COMBO_STRATEGIES: list[str] = ["trend_pullback"]
