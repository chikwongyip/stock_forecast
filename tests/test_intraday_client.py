"""Phase 8.1 分钟数据层单测: 口径归一/双源降级/增量合并/健康检查, 全部离线不触网.

合成数据约定: baostock time 字段为 17 位 bar 终点口径字符串(YYYYMMDD HHMMSSmmm),
新浪 day 字段为 bar 终点口径 datetime —— 与 Phase 8.0 实测口径一致。
"""

import pandas as pd
import pytest

from stock_forecast.data import cache, collector, intraday_client

DAY = "2026-11-05"
# bar 终点时刻(两源原始口径一致, Phase 8.0 实测)
BAR_ENDS = ["10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30", "15:00"]
BAR_STARTS = ["09:30", "10:00", "10:30", "11:00", "13:00", "13:30", "14:00", "14:30"]


def _bs_raw(day: str = DAY, closes: tuple[float, ...] = (10.0,) * 8) -> pd.DataFrame:
    """合成 baostock 原始帧(17 位 time 字符串, bar 终点口径)."""
    d = day.replace("-", "")
    return pd.DataFrame({
        "date": [day] * 8,
        "time": [d + e.replace(":", "") + "000" for e in BAR_ENDS],
        "open": list(closes), "high": list(closes),
        "low": list(closes), "close": list(closes),
        "volume": [1614753.0] * 8, "amount": [1.1e9] * 8,
    })


def _sina_raw(day: str = DAY) -> pd.DataFrame:
    """合成新浪原始帧(day 列, bar 终点口径; 无 amount 列)."""
    return pd.DataFrame({
        "day": [f"{day} {t}:00" for t in BAR_ENDS],
        "open": [10.0] * 8, "high": [10.0] * 8, "low": [10.0] * 8,
        "close": [10.0] * 8, "volume": [1614753.0] * 8,
    })


def _intraday_frame(day: str = DAY) -> pd.DataFrame:
    """归一化后的标准帧(collector/健康检查测试用)."""
    return intraday_client._normalize_bs(_bs_raw(day))


# ---------------------------------------------------------------------------
# 口径归一
# ---------------------------------------------------------------------------


def test_bs_normalize_bar_start_slot_and_volume_unit():
    df = intraday_client._normalize_bs(_bs_raw())
    assert list(df.columns) == intraday_client.INTRADAY_COLUMNS
    # 终点口径 10:00..15:00 归一为起点口径 09:30..14:30
    assert df["dt"].dt.strftime("%H:%M").tolist() == BAR_STARTS
    assert df["slot"].tolist() == list(range(1, 9))
    assert str(df["date"].iloc[0].date()) == DAY
    # volume 股 -> 手
    assert df["volume"].iloc[0] == pytest.approx(16147.53)


def test_sina_normalize_bar_start_and_missing_amount():
    df = intraday_client._normalize_sina(_sina_raw())
    assert df["dt"].dt.strftime("%H:%M").tolist() == BAR_STARTS
    assert df["slot"].tolist() == list(range(1, 9))
    assert df["amount"].isna().all()
    assert df["volume"].iloc[0] == pytest.approx(16147.53)


def test_non_standard_bar_times_dropped():
    """防御: 源返回非 8 时段的行(如集合竞价碎片)被丢弃, slot 恒为 1..8."""
    raw = _bs_raw()
    extra = raw.iloc[[0]].copy()
    extra["time"] = raw["time"].iloc[0][:8] + "092500000"  # 09:25 集合竞价
    df = intraday_client._normalize_bs(pd.concat([raw, extra], ignore_index=True))
    assert len(df) == 8
    assert df["slot"].tolist() == list(range(1, 9))


def test_sina_schema_drift_raises():
    """列名漂移 -> 明确报错(收敛点修复原则), 不静默兜底."""
    bad = _sina_raw().rename(columns={"day": "rq"})
    with pytest.raises(intraday_client.IntradayError):
        intraday_client._normalize_sina(bad)


# ---------------------------------------------------------------------------
# 双源降级
# ---------------------------------------------------------------------------


def test_fallback_to_sina_when_bs_fails(monkeypatch):
    def _boom(*args, **kwargs):
        raise intraday_client.IntradayError("模拟主源失败")
    monkeypatch.setattr(intraday_client, "_bs_fetch", _boom)
    monkeypatch.setattr(intraday_client, "_sina_fetch", lambda code: _sina_raw())
    df = intraday_client.get_kline_30m("600519")
    assert len(df) == 8
    assert df["slot"].tolist() == list(range(1, 9))


def test_fallback_when_bs_returns_empty(monkeypatch):
    monkeypatch.setattr(intraday_client, "_bs_fetch",
                        lambda *a, **k: pd.DataFrame(columns=["date", "time"]))
    monkeypatch.setattr(intraday_client, "_sina_fetch", lambda code: _sina_raw())
    assert len(intraday_client.get_kline_30m("600519")) == 8


def test_both_sources_fail_raises(monkeypatch):
    def _boom(*args, **kwargs):
        raise intraday_client.IntradayError("模拟失败")
    monkeypatch.setattr(intraday_client, "_bs_fetch", _boom)
    monkeypatch.setattr(intraday_client, "_sina_fetch", _boom)
    with pytest.raises(intraday_client.IntradayError):
        intraday_client.get_kline_30m("600519")


def test_index_prefix_sh_and_sz(monkeypatch):
    """上证指数走 sh 前缀, 399 开头深证指数走 sz(与 get_index_kline 市场位同规则)."""
    seen = []

    def _fake(code):
        seen.append(code)
        return _sina_raw()
    monkeypatch.setattr(intraday_client, "_sina_fetch", _fake)
    intraday_client.get_index_kline_30m("000001")
    intraday_client.get_index_kline_30m("399001")
    assert seen == ["sh000001", "sz399001"]


# ---------------------------------------------------------------------------
# collector: 增量合并 / 失败降级 / 缓存新鲜度
# ---------------------------------------------------------------------------


def test_fetch_intraday_incremental_merge_dedup(tmp_path, monkeypatch):
    """缓存到 D-1, 新拉到 D-1+D 两天 -> 按 dt 去重合并(新数据覆盖重叠日), 16 行."""
    monkeypatch.setattr(cache, "_CACHE_DIR", tmp_path)
    old = _intraday_frame("2026-11-04")  # 缓存(昨日)
    # 缓存最新日期远早于最近应有交易日 -> is_fresh False -> 触发拉取
    cache.save("kline30m_600519", old)
    new = pd.concat([_intraday_frame("2026-11-04"), _intraday_frame("2026-11-05")],
                    ignore_index=True)
    monkeypatch.setattr(intraday_client, "get_kline_30m",
                        lambda symbol, start_date=None: new)
    df = collector.fetch_intraday("600519")
    assert len(df) == 16
    assert df["dt"].is_monotonic_increasing
    assert df["dt"].duplicated().sum() == 0


def test_fetch_intraday_fresh_cache_skips_network(tmp_path, monkeypatch):
    """缓存已覆盖最近应有交易日 -> 不触网直接返回."""
    monkeypatch.setattr(cache, "_CACHE_DIR", tmp_path)
    today = str(cache.latest_expected_trade_date())
    fresh = _intraday_frame(today)
    cache.save("kline30m_600519", fresh)

    def _boom(*args, **kwargs):
        raise AssertionError("不应触网")
    monkeypatch.setattr(intraday_client, "get_kline_30m", _boom)
    df = collector.fetch_intraday("600519")
    assert len(df) == 8


def test_fetch_intraday_failure_degrades_to_cache(tmp_path, monkeypatch):
    """拉取失败 -> 旧缓存继续可用; 无缓存 -> None, 不 crash."""
    monkeypatch.setattr(cache, "_CACHE_DIR", tmp_path)
    old = _intraday_frame("2026-11-04")
    cache.save("kline30m_600519", old)

    def _boom(*args, **kwargs):
        raise intraday_client.IntradayError("模拟双源失败")
    monkeypatch.setattr(intraday_client, "get_kline_30m", _boom)
    df = collector.fetch_intraday("600519")
    assert df is not None and len(df) == 8
    assert collector.fetch_intraday("000858") is None  # 无缓存票 -> None


# ---------------------------------------------------------------------------
# 健康检查接入
# ---------------------------------------------------------------------------


def test_source_health_includes_kline30m():
    today = str(cache.latest_expected_trade_date())
    kline = pd.DataFrame({
        "date": pd.bdate_range(end=today, periods=3), "open": [1.0] * 3,
        "close": [1.0] * 3, "high": [1.0] * 3, "low": [1.0] * 3, "volume": [1.0] * 3,
    })
    store = {
        "kline_600519": kline,
        "index_000001": kline,
        "fundflow_600519": pd.DataFrame({
            "date": pd.bdate_range(end=today, periods=3), "main_net_pct": [0.0] * 3}),
        "kline30m_600519": _intraday_frame(today),
    }
    report, _ = collector.source_health("600519", loader=store.get)
    by = {e["source"]: e for e in report}
    assert by["kline30m"]["status"] == "ok"
    assert by["kline30m"]["rows"] == 8
    # 缺失时: 可选源口径(missing 但不影响 kline 的退出码判定位置 report[0])
    del store["kline30m_600519"]
    report, _ = collector.source_health("600519", loader=store.get)
    by = {e["source"]: e for e in report}
    assert by["kline30m"]["status"] == "missing"
    assert report[0]["source"] == "kline"
