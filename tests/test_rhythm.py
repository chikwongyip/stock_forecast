"""Phase 8 转向方案 b: 日内节奏参考(output/rhythm)单测.

覆盖: 手算统计值 / 防前视硬断言(as_of 当日与未来行一字不变) / 降级 None /
条件轮廓分组。合成分钟帧离线构造, 不触网。
"""

import json

import numpy as np
import pandas as pd

from stock_forecast.output import rhythm

START = "2026-01-05"  # 周一


def _minute_frame(n_days: int, slot_ret_fn, start: str = START) -> pd.DataFrame:
    """按 slot 收益函数生成合成分钟帧(链式复利, 锚定自动一致)."""
    days = pd.bdate_range(start, periods=n_days)
    rows = []
    price = 100.0
    for i, d in enumerate(days):
        for k in range(1, 9):
            prev = price
            price *= 1.0 + slot_ret_fn(i, k)
            rows.append({
                "date": d.normalize(),
                "dt": d.normalize() + pd.Timedelta(hours=9, minutes=30 * k),
                "slot": k,
                "open": prev, "close": price,
                "high": max(prev, price), "low": min(prev, price),
                "volume": 1000.0, "amount": 1e6,
            })
    return pd.DataFrame(rows)


def test_hand_computed_constant_up():
    """每 slot 恒定 +0.3%: 分位带退化为常数, 全 up, 轮廓 = 1.003^k − 1."""
    m30 = _minute_frame(70, lambda i, k: 0.003)
    out = rhythm.rhythm_stats(m30, as_of=None, min_days=60)
    assert out is not None
    assert out["lookback_days"] == 70
    for s in out["slots"]:
        assert s["abs_p25"] == s["abs_p50"] == s["abs_p75"] == 0.003
        assert s["up_share"] == 1.0 and s["down_share"] == 0.0
        # slot1 首日无锚 -> 样本少 1 天; 其余 slot 全量
        assert s["n_days"] == 69 if s["slot"] == 1 else s["n_days"] == 70
    # 日收益 1.003^8-1 ≈ 2.43% > 0.005 -> 全部涨日, 平/跌组样本不足不展示
    prof = out["profiles"]
    assert set(prof) == {"up_day"}
    assert prof["up_day"]["n_days"] == 69  # 首日 cum 含 NaN 不入组
    expect = [round(1.003 ** k - 1, 4) for k in range(1, 9)]
    assert np.allclose(prof["up_day"]["avg_path"], expect, atol=2e-4)


def test_no_lookahead_beyond_as_of():
    """防前视硬断言: as_of 当日及其后的任何数据(含极端值)不得影响输出."""
    m30 = _minute_frame(70, lambda i, k: 0.003)
    as_of = str(pd.bdate_range(START, periods=66)[-1].date())  # 用前 65 天
    base = rhythm.rhythm_stats(m30, as_of=as_of, min_days=60)
    assert base is not None and base["lookback_days"] == 65

    # 追加 20 天极端行情(±10% 乱跳) -> as_of 之前的统计必须一字不变
    ext = pd.concat([m30, _minute_frame(
        20, lambda i, k: 0.10 if (i + k) % 2 == 0 else -0.10,
        start=str(pd.bdate_range(START, periods=71)[-1].date()))], ignore_index=True)
    after = rhythm.rhythm_stats(ext, as_of=as_of, min_days=60)
    assert json.dumps(after, ensure_ascii=False, sort_keys=True) == \
        json.dumps(base, ensure_ascii=False, sort_keys=True)


def test_as_of_day_strictly_excluded():
    """as_of 语义 = 严格小于: 含 as_of 当日数据的帧与截掉当日的帧输出一致."""
    m30 = _minute_frame(70, lambda i, k: 0.002)
    day65 = pd.bdate_range(START, periods=66)[-1]
    with_d65 = rhythm.rhythm_stats(m30, as_of=str(day65.date()), min_days=60)
    trunc = m30[pd.to_datetime(m30["date"]) < day65]
    without = rhythm.rhythm_stats(trunc, as_of=None, min_days=60)
    for out in (with_d65, without):
        out.pop("as_of")  # as_of 字段本身允许不同(None vs 字符串)
    assert json.dumps(with_d65, sort_keys=True) == json.dumps(without, sort_keys=True)


def test_degrades_to_none():
    assert rhythm.rhythm_stats(None) is None
    assert rhythm.rhythm_stats(pd.DataFrame()) is None
    short = _minute_frame(10, lambda i, k: 0.001)
    assert rhythm.rhythm_stats(short, min_days=60) is None       # 样本不足
    assert rhythm.rhythm_stats(short, min_days=5) is not None     # 阈值可注入(测试用)


def test_mixed_direction_profiles():
    """涨/跌日交替: 轮廓组含 up_day 与 down_day, 各 8 个累计值."""
    def _fn(i, k):
        return 0.0012 if i % 2 == 0 else -0.0010  # 日累计 ≈ +0.97% / -0.80%
    m30 = _minute_frame(80, _fn)
    out = rhythm.rhythm_stats(m30, as_of=None, min_days=60, day_threshold=0.005)
    prof = out["profiles"]
    assert "up_day" in prof and "down_day" in prof
    assert "flat_day" not in prof  # 无平日样本(±组都超日阈值)
    for p in prof.values():
        assert len(p["avg_path"]) == 8 and p["n_days"] >= 5
    assert prof["up_day"]["avg_path"][-1] > 0 > prof["down_day"]["avg_path"][-1]
    # slot 收益 0.0012/0.0010 均 < path 阈值 0.0015 -> slot 层面几乎全"平"
    flat_share = np.mean([s["flat_share"] for s in out["slots"]])
    assert flat_share > 0.9
