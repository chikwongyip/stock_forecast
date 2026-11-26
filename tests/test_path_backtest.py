"""Phase 8.3 路径回测机制单测: fold 切分/基线构造/采纳闸门/评估口径.

evaluate 用手搓明细做确定性断言(不训练); run_path_backtest 用小合成数据
端到端跑通(含 LightGBM 训练, 秒级)。
"""

import numpy as np
import pandas as pd

from stock_forecast.model import path_backtest

# ---------------------------------------------------------------------------
# evaluate: 确定性口径断言
# ---------------------------------------------------------------------------


def _detail(y_true, y_pred, b1) -> pd.DataFrame:
    days = pd.to_datetime(["2024-01-02"] * 8 + ["2024-01-03"] * 8)
    return pd.DataFrame({
        "date": days, "symbol": "600519", "slot": list(range(1, 9)) * 2,
        "fold": 0, "p_down": 0.3, "p_flat": 0.3, "p_up": 0.4,
        "y_true": y_true, "y_pred": y_pred,
        "prev_slot_ret": 0.001, "prev_day_ret": 0.001,
        "b1": b1, "b2": np.nan, "b3": np.nan,
    })


def test_evaluate_gate_pass():
    y_true = [1, -1, 1, -1, 1, -1, 1, -1] * 2
    y_pred = [1, -1, 1, -1, 1, -1, 1, 0] + [1, -1, 1, -1, 1, -1, 1, -1]  # 15/16
    b1 = [1] * 8 + [-1] * 8  # 8/16 = 0.5
    ev = path_backtest.evaluate(_detail(y_true, y_pred, b1))
    assert ev["summary"]["direction_accuracy"] == 15 / 16
    assert ev["baselines"]["b1"]["direction_accuracy"] == 0.5
    assert ev["best_baseline"] == 0.5
    assert ev["gate_passed"] is True
    # 两天各 ≥5/8 段正确(8 与 7)
    assert ev["path_day_hit_rate"] == 1.0
    assert set(ev["per_slot_direction_accuracy"]) == set(range(1, 9))


def test_evaluate_gate_fail():
    y_true = [1, -1, 1, -1, 1, -1, 1, -1] * 2
    y_pred = [1, 1, -1, -1, 1, 1, -1, -1] * 2  # 8/16 = 0.5
    b1 = list(y_true)  # 完美基线 1.0
    ev = path_backtest.evaluate(_detail(y_true, y_pred, b1))
    assert ev["summary"]["direction_accuracy"] == 0.5
    assert ev["gate_passed"] is False


def test_evaluate_all_baselines_nan_no_crash():
    y_true = [1, -1, 1, -1, 1, -1, 1, -1] * 2
    d = _detail(y_true, y_true, [np.nan] * 16)
    d["b2"] = np.nan
    ev = path_backtest.evaluate(d)
    assert np.isnan(ev["best_baseline"])
    assert ev["gate_passed"] is False


# ---------------------------------------------------------------------------
# run_path_backtest: 小合成数据端到端
# ---------------------------------------------------------------------------


def _synth_long(n_days: int = 60, seed: int = 3):
    """带真实信号(f1)的长表: y 由 f1 + 噪声生成, 模型应可学习."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-02", periods=n_days, freq="B")
    n = n_days * 8
    f1 = rng.normal(0, 1, n)
    noise = rng.normal(0, 0.7, n)
    score = f1 + noise
    y = np.where(score > 0.4, 1.0, np.where(score < -0.4, -1.0, 0.0))
    X = pd.DataFrame({
        "ret1": rng.normal(0, 0.01, n),
        "f1": f1,
        "f2": rng.normal(0, 1, n),
        "slot": np.tile(np.arange(1, 9), n_days),
        "symbol": "600519",
    })
    for k in range(1, 9):
        X[f"ip_ret{k}"] = rng.normal(0, 0.003, n)
    X.index = pd.DatetimeIndex(np.repeat(days.values, 8))
    return X, pd.Series(y, index=X.index)


def test_run_path_backtest_end_to_end():
    X, y = _synth_long()
    detail = path_backtest.run_path_backtest(X, y, train_ratio=0.6, test_window=20)
    n_days = X.index.nunique()
    n_train = max(30, int(n_days * 0.6))
    expect_test_days = n_days - n_train
    assert len(detail) == expect_test_days * 8
    assert detail["fold"].nunique() >= 1
    for col in ("date", "symbol", "slot", "y_true", "y_pred", "b1", "b2", "b3",
                "p_down", "p_flat", "p_up"):
        assert col in detail.columns
    # 有信号的合成数据: 模型主指标应显著优于瞎猜(宽松下限, 防脆弱断言)
    ev = path_backtest.evaluate(detail)
    assert ev["summary"]["direction_accuracy"] > 0.55


def test_heads8_column_present():
    X, y = _synth_long(n_days=90)
    detail = path_backtest.run_path_backtest(
        X, y, train_ratio=0.66, test_window=20, heads8=True)
    assert "y_pred_h8" in detail.columns
    assert detail["y_pred_h8"].notna().any()


# ---------------------------------------------------------------------------
# 转向方案 a: 波动幅度(band)回测机制
# ---------------------------------------------------------------------------


def test_feature_cols_exclude_label_material():
    X, _ = _synth_long(n_days=31)
    X["target_ret"] = 0.001
    feats = path_backtest._feature_cols(X)
    assert "symbol" not in feats and "target_ret" not in feats
    assert "f1" in feats


def _synth_vol(n_days: int = 250, seed: int = 5):
    """AR 波动聚集合成数据: f1 = 昨日波动水平(合法信息), target_ret ~ N(0, v_d)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-02", periods=n_days, freq="B")
    v = np.empty(n_days)
    v[0] = 0.004
    for i in range(1, n_days):
        v[i] = max(0.0008, 0.002 + 0.75 * (v[i - 1] - 0.002) + rng.normal(0, 0.001))
    rets = rng.normal(0, 1, (n_days, 8)) * v[:, None]
    X = pd.DataFrame({
        "f1": np.repeat(np.concatenate([[0.002], v[:-1]]), 8),  # 昨日 v(信息时点合法)
        "slot": np.tile(np.arange(1, 9), n_days),
        "symbol": "600519",
        "target_ret": rets.ravel(),
    })
    prev = np.vstack([np.zeros((1, 8)), rets[:-1]])  # 昨日各 slot 收益
    for k in range(1, 9):
        X[f"ip_ret{k}"] = prev[:, k - 1].repeat(8)
    X.index = pd.DatetimeIndex(np.repeat(days.values, 8))
    return X


def test_vol_backtest_mechanics():
    X = _synth_vol()
    detail = path_backtest.run_path_vol_backtest(X, train_ratio=0.6, test_window=20)
    for col in ("y_true", "y_pred", "b1v", "b3v", "p_low", "p_mid", "p_high", "slot"):
        assert col in detail.columns
    assert set(detail["y_true"].unique()) <= {-1.0, 0.0, 1.0}
    assert set(detail["y_pred"].unique()) <= {-1.0, 0.0, 1.0}
    ev = path_backtest.evaluate_vol(detail)
    assert 0.0 <= ev["accuracy"] <= 1.0
    assert isinstance(ev["gate_passed"], bool)
    # 强波动聚集 + 昨日波动水平特征: 模型应显著优于多数带基线(≈1/3)
    assert ev["accuracy"] > 0.42
    assert ev["accuracy"] > ev["baselines"]["b3v"]["accuracy"]
    assert set(ev["per_slot_accuracy"]) == set(range(1, 9))
