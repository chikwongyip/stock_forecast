"""Phase 8.2 日内路径数据集单测: 防前视硬断言 + 标签帧内闭环锚定 + schema 稳定.

合成数据: 日频 K 线 + 一致的 30 分钟帧(slot8 close = 日频 close), 全程离线。
"""

import numpy as np
import pandas as pd

from stock_forecast.features import build, labeling, path_build

THRESHOLD = 0.002
N_DAYS = 120
STARTS = ["09:30", "10:00", "10:30", "11:00", "13:00", "13:30", "14:00", "14:30"]


def _make_daily(n: int = N_DAYS, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n, freq="B")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    kline = pd.DataFrame({
        "date": dates,
        "open": close * (1 + rng.normal(0, 0.005, n)),
        "close": close,
        "high": close * (1 + np.abs(rng.normal(0, 0.01, n))),
        "low": close * (1 - np.abs(rng.normal(0, 0.01, n))),
        "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    })
    idx_close = 3000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    index = pd.DataFrame({
        "date": dates, "open": idx_close, "close": idx_close,
        "high": idx_close * 1.005, "low": idx_close * 0.995,
        "volume": np.full(n, 1e8),
    })
    fund_flow = pd.DataFrame({
        "date": dates[-60:],
        "main_net_pct": rng.normal(0, 3, 60),
        "super_net_pct": rng.normal(0, 2, 60),
        "big_net_pct": rng.normal(0, 2, 60),
    })
    extras = {
        "industry": pd.DataFrame({
            "date": dates,
            "close": 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
        }),
        # 外盘: 挖掉几天模拟美股假日缺口(ffill 只向后填充)
        "global": pd.DataFrame({
            "date": dates.delete([3, 25, 60]),
            "nasdaq": 15000 * np.exp(np.cumsum(rng.normal(0, 0.01, n - 3))),
            "spx": 5000 * np.exp(np.cumsum(rng.normal(0, 0.008, n - 3))),
            "vix": 15 + np.abs(rng.normal(0, 2, n - 3)),
        }),
    }
    return kline, index, fund_flow, extras


def _make_minute(kline: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """由日频 K 线合成一致的 30 分钟帧: 日内按 Dirichlet 权重分配对数收益,
    slot8 close 精确 = 日频 close; day0 的锚(前日 slot8)不存在 -> ret1 NaN."""
    rng = np.random.default_rng(seed)
    closes = kline["close"].to_numpy()
    dates = pd.to_datetime(kline["date"])
    rows = []
    for i, d in enumerate(dates):
        prev = closes[i - 1] if i > 0 else closes[i] / 1.001
        target = closes[i]
        slot_close = prev * np.exp(np.log(target / prev) * np.cumsum(rng.dirichlet(np.ones(8) * 2)))
        slot_close[-1] = target
        for k in range(8):
            c = slot_close[k]
            o = prev if k == 0 else slot_close[k - 1]
            rows.append({
                "date": d.normalize(),
                "dt": pd.Timestamp(f"{d.date()} {STARTS[k]}"),
                "slot": k + 1,
                "open": o, "close": c,
                "high": max(o, c) * 1.001, "low": min(o, c) * 0.999,
                "volume": float(rng.integers(1000, 5000)),
                "amount": 1e6,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 长表布局与标签口径
# ---------------------------------------------------------------------------


def test_long_layout_slot_and_dow():
    kline, index, ff, extras = _make_daily()
    m30 = _make_minute(kline)
    X, y, opt = path_build.build_path_frame(kline, index, ff, extras, m30, THRESHOLD)
    n_days = len(kline) - 1  # 首日无锚, 不作目标日
    assert len(X) == n_days * 8 and len(y) == n_days * 8
    assert X["slot"].tolist() == list(range(1, 9)) * n_days
    tgt_days = pd.to_datetime(kline["date"]).iloc[1:]
    assert X.index.equals(pd.DatetimeIndex(np.repeat(tgt_days.values, 8)))
    assert (X["dow"].to_numpy() == np.repeat(tgt_days.dt.day_of_week.values, 8)).all()
    assert set(path_build.B_COLS) <= set(opt)


def test_slot_returns_hand_computed():
    """ret1 = 当日 slot1 close / 前一交易日 slot8 close − 1(帧内闭环锚定)."""
    day1, day2 = pd.Timestamp("2026-11-04"), pd.Timestamp("2026-11-05")
    c1 = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.8]
    c2 = [11.0, 11.1, 11.0, 10.9, 11.2, 11.3, 11.1, 11.4]
    rows = []
    for k in range(8):
        for day, cs in ((day1, c1), (day2, c2)):
            rows.append({
                "date": day, "dt": day + pd.Timedelta(minutes=30 * k), "slot": k + 1,
                "open": cs[k], "close": cs[k], "high": cs[k], "low": cs[k],
                "volume": 100.0, "amount": 1e5,
            })
    ret = path_build.slot_returns(pd.DataFrame(rows))
    assert np.isclose(ret.loc[day2, 1], 11.0 / 10.8 - 1)   # 锚 = 前日 slot8
    assert np.isclose(ret.loc[day2, 2], 11.1 / 11.0 - 1)
    assert np.isnan(ret.loc[day1, 1])                        # 首日无锚


def test_labels_use_minute_anchor_not_daily_cache():
    """日频与分钟故意失配时, 标签仍按分钟帧锚定(严禁日频缓存做锚, 8.1 修正)."""
    kline, index, ff, extras = _make_daily()
    m30 = _make_minute(kline)
    k2 = kline.copy()
    k2.loc[k2.index[-10:], "close"] *= 1.03  # 只篡改日频, 分钟帧不动
    X, y, _ = path_build.build_path_frame(k2, index, ff, extras, m30, THRESHOLD)
    d = pd.to_datetime(kline["date"]).iloc[-5]
    closes = m30.pivot(index="date", columns="slot", values="close")
    prev_day = closes.index[closes.index.get_loc(d) - 1]
    r1 = closes.loc[d, 1] / closes.loc[prev_day, 8] - 1
    got = y[(X.index == d) & (X["slot"] == 1)].iloc[0]
    assert got == labeling.pct_to_label(r1, THRESHOLD)


# ---------------------------------------------------------------------------
# 防前视硬断言
# ---------------------------------------------------------------------------


def test_no_lookahead_path_features():
    """篡改第 T 日及之后的全部原始数据(日K/指数/资金流/分钟/扩展源),
    目标日 ≤ T 的特征行必须一字不变(其信息时点 ≤ T−1); 标签对目标日 < T 不变,
    目标日 == T 合法改变(标签描述目标日自身走势)。"""
    kline, index, ff, extras = _make_daily()
    m30 = _make_minute(kline)
    X1, y1, _ = path_build.build_path_frame(kline, index, ff, extras, m30, THRESHOLD)

    t = 80
    cut = pd.Timestamp(kline["date"].iloc[t])
    k2 = kline.copy()
    k2.loc[t:, ["open", "close", "high", "low", "volume"]] *= 1.5
    i2 = index.copy()
    i2.loc[t:, "close"] *= 0.5
    f2 = ff.copy()
    f2.loc[20:, "main_net_pct"] = 999.0  # ff 行 j <-> kline 行 60+j
    m2 = m30.copy()
    m2.loc[m2["date"] >= cut, ["open", "close", "high", "low", "volume"]] *= 1.3
    ex2 = {}
    for key, df in extras.items():
        d2 = df.copy()
        mask = pd.to_datetime(d2["date"]) >= cut
        num_cols = [c for c in d2.columns if c != "date"]
        d2.loc[mask, num_cols] = d2.loc[mask, num_cols] * 3.0 + 999.0
        ex2[key] = d2

    X2, y2, _ = path_build.build_path_frame(k2, i2, f2, ex2, m2, THRESHOLD)

    # 特征列(target_ret 除外 —— 它是标签原料, 对目标日 == cut 合法地随篡改而变)
    feat_cols = [c for c in X1.columns if c != "target_ret"]
    pd.testing.assert_frame_equal(X1[X1.index <= cut][feat_cols],
                                  X2[X2.index <= cut][feat_cols])
    pd.testing.assert_series_equal(y1[y1.index < cut], y2[y2.index < cut])
    pd.testing.assert_series_equal(X1.loc[X1.index < cut, "target_ret"],
                                   X2.loc[X2.index < cut, "target_ret"])
    assert not y1[y1.index == cut].equals(y2[y2.index == cut])
    # 后续目标日特征必须受影响(防测试退化), A/B 组各抽查一列
    after1, after2 = X1[X1.index > cut], X2[X2.index > cut]
    assert not after1["ret1"].equals(after2["ret1"])
    assert not after1["ip_ret1"].equals(after2["ip_ret1"])
    # B 组列"是活的"(合成数据确实产生非 NaN 信号)
    for col in ("ip_ret1", "ip_ret5", "ip_ivol", "s5_ret1", "s5_ivol", "ip_range_pos"):
        assert X1[col].notna().any(), f"{col} 全为 NaN, 合成数据或特征函数失效"


def test_A_row_equals_daily_matrix_row():
    """A 组 = 日频线 X 的同目标日行(不变量 9 时点语义的交叉验证):
    路径行(目标日 D)的日频特征 == build_feature_matrix 的 X[D](两者同为 f[D−1])."""
    kline, index, ff, extras = _make_daily()
    m30 = _make_minute(kline)
    Xp, _, _ = path_build.build_path_frame(kline, index, ff, extras, m30, THRESHOLD)
    Xd, _, _ = build.build_feature_matrix(kline, index, ff, THRESHOLD, extras=extras)
    d = pd.Timestamp(kline["date"].iloc[60])
    row_p = Xp[Xp.index == d].iloc[0][Xd.columns]
    pd.testing.assert_series_equal(row_p, Xd.loc[d], check_names=False)


# ---------------------------------------------------------------------------
# schema 稳定性与 optional 口径
# ---------------------------------------------------------------------------


def test_schema_stable_without_minute():
    """分钟源缺失 -> 空长表但列集合完整(B 组全 NaN 列语义由空帧承载), 不 crash."""
    kline, index, ff, extras = _make_daily()
    X, y, opt = path_build.build_path_frame(kline, index, ff, extras, None, THRESHOLD)
    assert len(X) == 0 and len(y) == 0
    for c in list(path_build.B_COLS) + ["slot", "dow", "target_ret"]:
        assert c in X.columns
    assert set(path_build.B_COLS) <= set(opt)
    assert "target_ret" in opt  # 标签原料恒为 optional(不进 dropna 核心)


def test_target_ret_is_label_raw_material():
    """target_ret = 目标日原始 slot 收益(帧内闭环锚定), 与标签严格同源."""
    kline, index, ff, extras = _make_daily()
    m30 = _make_minute(kline)
    X, y, _ = path_build.build_path_frame(kline, index, ff, extras, m30, THRESHOLD)
    expect = y.map(lambda v: labeling.pct_to_label(v, THRESHOLD) if pd.notna(v) else v)
    got = X["target_ret"].map(
        lambda r: labeling.pct_to_label(r, THRESHOLD) if pd.notna(r) else r)
    pd.testing.assert_series_equal(got.astype(float), expect.astype(float),
                                   check_names=False)
    d = pd.to_datetime(kline["date"]).iloc[10]
    closes = m30.pivot(index="date", columns="slot", values="close")
    prev = closes.index[closes.index.get_loc(d) - 1]
    r1 = closes.loc[d, 1] / closes.loc[prev, 8] - 1
    assert np.isclose(X[(X.index == d) & (X["slot"] == 1)]["target_ret"].iloc[0], r1)


def test_b_warmup_rows_kept():
    """B 组暖机 NaN 不导致整行丢弃(optional 口径): 首目标日 8 行仍在."""
    kline, index, ff, extras = _make_daily()
    m30 = _make_minute(kline)
    X, y, _ = path_build.build_path_frame(kline, index, ff, extras, m30, THRESHOLD)
    first_day = X.index[0]
    rows = X[X.index == first_day]
    assert len(rows) == 8
    assert rows["ip_ret1"].isna().all()   # info=day0 无更早锚(slot1 收益不存在)
    assert rows["ip_ret2"].notna().all()  # 日内 slot 收益 day0 即有值
    assert rows["s5_ret1"].isna().all()   # rolling(5) 暖机
    # 暖机期后 s5 列有值
    assert X["s5_ret1"].notna().sum() > 0
