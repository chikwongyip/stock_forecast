#!/usr/bin/env python
"""Phase 8.0 探测脚本: 30分钟K线数据源深度与口径实测(临时工具, 不进 src)。

用法(容器内, 按 WAF 风险从低到高的顺序执行):
    python /app/scripts/probe_intraday.py sina   # 新浪
    python /app/scripts/probe_intraday.py bs     # baostock(需先 pip install baostock)
    python /app/scripts/probe_intraday.py em     # 东财(最后跑: WAF 指纹拦截前科, 少量调用)

探测项(对应 docs/intraday_design.md §4.2):
    1. 历史深度: 全部默认参数下最早/最晚数据日期、总行数;
    2. bar 时间戳口径: 每日首根 bar 的时间(09:30=起点口径, 10:00=终点口径);
    3. 每日 bar 数分布(正常应为 8);
    4. volume 单位量级: 最后一根完整交易日的 bar 量合计 vs 本地日K缓存同日 volume;
    5. baostock 专项: 分钟线前复权是否生效(除权季窗口 adjustflag=2 vs 3 对比)、指数分钟线;
    6. 东财专项: 实际调用成败(WAF 拦截表现为 RemoteDisconnected/502)。

结果打印 JSON 行到 stdout, 人工整理进 docs/experiments.md。
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

# 探测标的: 沪市大盘 / 深市 / 科创板 + 上证指数
STOCKS = {"600519": "贵州茅台", "000858": "五粮液", "688235": "百济神州"}
INDEX = "000001"
TODAY = "2026-11-06"
CACHE_DIR = Path("/app/data/cache")


def _dt_col(df: pd.DataFrame) -> str:
    """找到时间列: 东财/新浪接口列名不稳定, 按可解析为日期时间判定."""
    for c in df.columns:
        try:
            pd.to_datetime(df[c].head(20))
            return c
        except (ValueError, TypeError):
            continue
    raise ValueError(f"找不到时间列: {list(df.columns)}")


def _daily_volume_ref(symbol: str, date: str) -> float | None:
    """本地日K缓存(东财口径, volume 单位=手)同日 volume, 供单位量级对比; 无缓存返回 None."""
    for p in CACHE_DIR.glob(f"*{symbol}*.parquet"):
        if "fundflow" in p.name or "30m" in p.name:
            continue
        try:
            df = pd.read_parquet(p)
        except Exception:  # noqa: 探测脚本, 任何读取失败都跳过
            continue
        if "date" not in df.columns or "volume" not in df.columns:
            continue
        hit = df[df["date"].astype(str).str[:10] == date]
        if len(hit) == 1:
            return float(hit["volume"].iloc[0])
    return None


def _report(source: str, symbol: str, df: pd.DataFrame) -> dict:
    """通用口径分析: 深度 / bar口径 / 每日bar数 / 量能单位参考."""
    dtc = _dt_col(df)
    ts = pd.to_datetime(df[dtc])
    df = df.assign(_ts=ts).sort_values("_ts")
    day = df["_ts"].dt.strftime("%Y-%m-%d")
    tod = df["_ts"].dt.strftime("%H:%M")
    per_day = df.groupby(day).size()
    first_bar_time = df.groupby(day)["_ts"].min().dt.strftime("%H:%M").value_counts()
    # 最后一个完整交易日(排除今日, 今日可能未收盘)的量能合计(统一转数值, baostock 返回字符串)
    last_full_day = max(d for d in per_day.index if d < TODAY)
    if "volume" in df.columns:
        vol_sum = float(pd.to_numeric(
            df.loc[day == last_full_day, "volume"], errors="coerce").sum())
    else:
        vol_sum = None
    return {
        "source": source,
        "symbol": symbol,
        "rows": int(len(df)),
        "earliest": str(df["_ts"].min()),
        "latest": str(df["_ts"].max()),
        "days": int(per_day.size),
        "bars_per_day_dist": {str(k): int(v) for k, v in per_day.value_counts().items()},
        "first_bar_time_dist": {str(k): int(v) for k, v in first_bar_time.items()},
        "sample_day_times": sorted(tod[day == last_full_day].tolist()),
        "vol_sum_last_full_day": vol_sum,
        "vol_ref_date": last_full_day,
        "vol_ref_daily_cache": _daily_volume_ref(symbol, last_full_day),
    }


def _emit(source: str, symbol: str, func) -> None:
    """统一调用+异常兜底: 单标的失败不阻塞整体."""
    try:
        df = func()
        if df is None or len(df) == 0:
            print(json.dumps({"source": source, "symbol": symbol, "error": "空帧"}, ensure_ascii=False))
            return
        print(json.dumps(_report(source, symbol, df), ensure_ascii=False))
    except Exception as e:  # noqa: 探测脚本, 打印异常类型+摘要即可
        msg = f"{type(e).__name__}: {str(e)[:200]}"
        print(json.dumps({"source": source, "symbol": symbol, "error": msg}, ensure_ascii=False))


def probe_sina() -> None:
    import akshare as ak

    for sym in STOCKS:
        prefix = "sh" if sym.startswith(("6", "9")) else "sz"
        _emit("sina", sym, lambda s=f"{prefix}{sym}": ak.stock_zh_a_minute(
            symbol=s, period="30", adjust="qfq"))
        time.sleep(2)
    _emit("sina", f"index:{INDEX}", lambda: ak.stock_zh_a_minute(
        symbol=f"sh{INDEX}", period="30", adjust=""))


def probe_bs() -> None:
    import baostock as bs

    lg = bs.login()
    print(json.dumps({"source": "bs", "step": "login",
                      "error": None if lg.error_code == "0" else lg.error_msg}, ensure_ascii=False))
    fields = "date,time,code,open,high,low,close,volume,amount,adjustflag"

    def _query(code: str, start: str, end: str, adj: str) -> pd.DataFrame:
        rs = bs.query_history_k_data_plus(
            code, fields, start_date=start, end_date=end, frequency="30", adjustflag=adj)
        if rs.error_code != "0":
            raise RuntimeError(f"baostock error_code={rs.error_code} {rs.error_msg}")
        # 手工迭代: baostock 0.8.x 的 rs.get_data() 内部用 DataFrame.append,
        # 与 pandas>=2.0 不兼容, 绕过
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        df = pd.DataFrame(rows, columns=rs.fields)
        if len(df) == 0:
            return df
        # 分钟线 time 格式 YYYYMMDDHHMMSSmmm, 直接 to_datetime 无法解析, 显式格式转换
        for fmt in ("%Y%m%d%H%M%S%f", "%Y%m%d%H%M%S"):
            try:
                df["time"] = pd.to_datetime(df["time"], format=fmt)
                break
            except ValueError:
                continue
        return df

    for sym in STOCKS:
        code = ("sh." if sym.startswith(("6", "9")) else "sz.") + sym
        # 深度探测: start 故意给很早, 看实际最早返回到哪
        _emit("bs", sym, lambda c=code: _query(c, "2015-01-01", TODAY, "2"))
        time.sleep(1)
    _emit("bs", f"index:{INDEX}", lambda: _query(f"sh.{INDEX}", "2015-01-01", TODAY, "3"))

    # 复权专项: 除权季窗口(茅台近年 6~7 月分红) adjustflag=2(前复权) vs 3(不复权) 是否同值
    try:
        a = _query("sh.600519", "2026-06-01", "2026-07-15", "2")
        b = _query("sh.600519", "2026-06-01", "2026-07-15", "3")
        same = a["close"].astype(float).round(4).equals(b["close"].astype(float).round(4))
        print(json.dumps({"source": "bs", "step": "adjustflag_check",
                          "qfq_equals_raw": bool(same),
                          "rows": [int(len(a)), int(len(b))]}, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({"source": "bs", "step": "adjustflag_check",
                          "error": f"{type(e).__name__}: {str(e)[:200]}"}, ensure_ascii=False))
    bs.logout()


def probe_em() -> None:
    import akshare as ak

    # 注意: 该接口默认 start/end 是单日, 必须显式给宽区间才能测真实深度
    start, end = "2020-01-01 09:30:00", f"{TODAY} 15:00:00"
    for sym in STOCKS:
        _emit("em", sym, lambda s=sym: ak.stock_zh_a_hist_min_em(
            symbol=s, start_date=start, end_date=end, period="30", adjust="qfq"))
        time.sleep(5)  # WAF 卫生: 低速
    try:
        _emit("em", f"index:{INDEX}", lambda: ak.index_zh_a_hist_min_em(
            symbol=INDEX, period="30"))
    except Exception as e:
        print(json.dumps({"source": "em", "symbol": f"index:{INDEX}",
                          "error": f"{type(e).__name__}: {str(e)[:200]}"}, ensure_ascii=False))


def probe_bsdebug() -> None:
    """baostock 原始字段调试: 打印 time 字段原始值 + 指数分钟/日线可用性确认."""
    import baostock as bs

    bs.login()
    rs = bs.query_history_k_data_plus(
        "sh.600519", "date,time,code,close,volume",
        start_date="2026-11-04", end_date="2026-11-05", frequency="30", adjustflag="2")
    while rs.error_code == "0" and rs.next():
        print(json.dumps({"raw_row": rs.get_row_data()}, ensure_ascii=False))
    # 指数: 日线 vs 分钟线对照(确认 sh.000001 代码本身有效)
    for freq in ("d", "30"):
        rs = bs.query_history_k_data_plus(
            "sh.000001", "date,time,code,close",
            start_date="2026-11-01", end_date=TODAY, frequency=freq, adjustflag="3")
        n = 0
        while rs.error_code == "0" and rs.next():
            n += 1
        print(json.dumps({"source": "bs", "step": "index_check", "freq": freq,
                          "error_code": rs.error_code, "rows": n}, ensure_ascii=False))
    bs.logout()


def probe_validate() -> None:
    """Phase 8.1 一致性校验(需先跑过 fetch, 本地有日K缓存):
    1. baostock 分钟 qfq 最后 bar close vs 本地日K缓存同日 close(应一致, 容差 0.5%);
    2. 分钟量全日合计(手, 已÷100) vs 日K缓存 volume(手) —— 验证量纲换算;
    3. 新浪原始量(adjust="")全日合计 vs baostock 原始量(股) —— 判定新浪量单位。
    """
    sys.path.insert(0, "/app/src")
    from stock_forecast.data import cache, intraday_client as ic

    symbol = "600519"
    # 直连 baostock(不走降级链), 避免备源数据掩盖主源口径问题
    try:
        raw = ic._bs_fetch(symbol, "2026-10-20", TODAY)
        m30 = ic._normalize_bs(raw)
        print(json.dumps({"step": "bs_direct", "rows": int(len(m30)),
                          "earliest": str(m30["dt"].min()), "latest": str(m30["dt"].max())},
                         ensure_ascii=False))
    except Exception as e:
        print(json.dumps({"step": "bs_direct",
                          "error": f"{type(e).__name__}: {str(e)[:300]}"}, ensure_ascii=False))
        ic._bs_logout()
        return
    ic._bs_logout()
    daily = cache.load(f"kline_{symbol}")
    if daily is None:
        print(json.dumps({"step": "validate", "error": "无日K缓存, 先 fetch"}))
        return
    daily = daily.assign(date=pd.to_datetime(daily["date"]))
    day_close = m30.groupby("date")["close"].last().rename("m_close")
    day_vol = m30.groupby("date")["volume"].sum().rename("m_vol_hand")
    cmp = pd.concat([day_close, day_vol], axis=1).join(
        daily.set_index("date")[["close", "volume"]]
        .rename(columns={"close": "d_close", "volume": "d_vol_hand"}), how="inner")
    cmp["close_diff_pct"] = (cmp["m_close"] - cmp["d_close"]).abs() / cmp["d_close"] * 100
    cmp["vol_ratio"] = cmp["m_vol_hand"] / cmp["d_vol_hand"]
    print(json.dumps({"step": "bs_vs_daily_cache", "days": int(len(cmp)),
                      "max_close_diff_pct": round(float(cmp["close_diff_pct"].max()), 4),
                      "vol_ratio_mean": round(float(cmp["vol_ratio"].mean()), 4)},
                     ensure_ascii=False))

    import akshare as ak
    sina = ak.stock_zh_a_minute(symbol=f"sh{symbol}", period="30", adjust="")
    sina_day = pd.to_datetime(sina["day"]).dt.strftime("%Y-%m-%d")
    sina_vol = sina.assign(d=sina_day, v=pd.to_numeric(sina["volume"], errors="coerce")) \
        .groupby("d")["v"].sum()
    bs_vol_share = day_vol * 100  # 还原回股
    common = [d for d in sina_vol.index if d in bs_vol_share.index and d < TODAY]
    if common:
        d = max(common)
        ratio = float(sina_vol[d] / bs_vol_share[d])
        print(json.dumps({"step": "sina_vs_bs_volume", "date": d,
                          "sina_sum": float(sina_vol[d]), "bs_sum_shares": float(bs_vol_share[d]),
                          "ratio(≈1则新浪单位=股)": round(ratio, 3)}, ensure_ascii=False))


def probe_offline() -> None:
    """离线一致性校验: 只读本地缓存(kline30m_* 缓存须为 baostock 来源, 由行数佐证), 不触网.

    1. 分钟 qfq 每根最后 bar close vs 日K缓存(东财 qfq)同日 close —— 复权口径一致性;
    2. 分钟量全日合计(手) vs 日K volume(手) —— 量纲换算;
    3. 与 8.0 探测记录的新浪原始量数字交叉验证(2026-11-05: 新浪 4668220 股)。
    """
    sys.path.insert(0, "/app/src")
    from stock_forecast.data import cache

    symbol = "600519"
    m30 = cache.load(f"kline30m_{symbol}")
    daily = cache.load(f"kline_{symbol}")
    if m30 is None or daily is None:
        print(json.dumps({"step": "offline", "error": "缓存缺失, 先 fetch"}))
        return
    daily = daily.assign(date=pd.to_datetime(daily["date"]))
    cmp = pd.concat([
        m30.groupby("date")["close"].last().rename("m_close"),
        m30.groupby("date")["volume"].sum().rename("m_vol_hand"),
    ], axis=1).join(
        daily.set_index("date")[["close", "volume"]]
        .rename(columns={"close": "d_close", "volume": "d_vol_hand"}), how="inner")
    cmp["close_diff_pct"] = (cmp["m_close"] - cmp["d_close"]).abs() / cmp["d_close"] * 100
    cmp["vol_ratio"] = cmp["m_vol_hand"] / cmp["d_vol_hand"]
    worst = cmp["close_diff_pct"].nlargest(3)
    v1105 = cmp.loc["2026-11-05", "m_vol_hand"] if "2026-11-05" in cmp.index else None
    print(json.dumps({
        "step": "offline_consistency", "source_of_m30": "baostock(13264行=6.8年佐证)",
        "days": int(len(cmp)),
        "close_diff_pct_mean": round(float(cmp["close_diff_pct"].mean()), 4),
        "close_diff_pct_max": round(float(cmp["close_diff_pct"].max()), 4),
        "worst_days": {str(k.date()): round(float(v), 3) for k, v in worst.items()},
        "vol_ratio_mean": round(float(cmp["vol_ratio"].mean()), 4),
        "vol_1105_hand": None if v1105 is None else round(float(v1105), 1),
        "sina_1105_shares_probe": 4668220,
    }, ensure_ascii=False))


def probe_poolfetch() -> None:
    """全票池分钟缓存预热: 单进程串行 fetch_intraday(baostock 只登录一次)."""
    sys.path.insert(0, "/app/src")
    from stock_forecast.config import get_settings
    from stock_forecast.data import collector

    t0 = time.time()
    for sym in get_settings().stock_pool:
        ts = time.time()
        df = collector.fetch_intraday(sym)
        print(json.dumps({"symbol": sym, "rows": 0 if df is None else int(len(df)),
                          "sec": round(time.time() - ts, 1)}, ensure_ascii=False))
    df = collector.fetch_index_intraday()
    print(json.dumps({"symbol": f"index:{collector.INDEX_SYMBOL}",
                      "rows": 0 if df is None else int(len(df)),
                      "total_sec": round(time.time() - t0, 1)}, ensure_ascii=False))


def probe_pathfetch() -> None:
    """全票池长历史日K缓存预热(path 数据集 A 组依赖); 东财 WAF 卫生: 低速串行."""
    sys.path.insert(0, "/app/src")
    from stock_forecast.config import get_settings
    from stock_forecast.data import collector

    t0 = time.time()
    df = collector.fetch_index_long()
    print(json.dumps({"index_long": int(len(df))}, ensure_ascii=False))
    for sym in get_settings().stock_pool:
        ts = time.time()
        try:
            df = collector.fetch_kline_long(sym)
            print(json.dumps({"symbol": sym, "rows": int(len(df)),
                              "sec": round(time.time() - ts, 1)}, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001 - 单票失败不阻塞整体预热
            print(json.dumps({"symbol": sym, "error": f"{type(e).__name__}"[:60],
                              "sec": round(time.time() - ts, 1)}, ensure_ascii=False))
        time.sleep(3)
    print(json.dumps({"total_sec": round(time.time() - t0, 1)}, ensure_ascii=False))


def probe_thr() -> None:
    """阈值标定: 全票池 |slot收益| 分布 + 各候选阈值下"平"占比(目标 25%~35%)."""
    sys.path.insert(0, "/app/src")
    import numpy as np

    from stock_forecast.config import get_settings
    from stock_forecast.data import cache
    from stock_forecast.features import path_build

    rets, per_sym = [], {}
    for sym in get_settings().stock_pool:
        m30 = cache.load(f"kline30m_{sym}")
        if m30 is None or len(m30) == 0:
            continue
        r = path_build.slot_returns(m30).to_numpy().ravel()
        r = r[np.isfinite(r)]
        rets.append(r)
        per_sym[sym] = round(float(np.median(np.abs(r))), 5)
    allr = np.concatenate(rets)
    absr = np.abs(allr)
    print(json.dumps({
        "n_slot_returns": int(len(allr)),
        "abs_ret_quantiles": {str(q): round(float(np.quantile(absr, q)), 5)
                              for q in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8)},
        "flat_share_by_thr": {str(t): round(float((absr <= t).mean()), 3)
                              for t in (0.001, 0.0015, 0.002, 0.0025, 0.003)},
        "median_abs_ret_by_symbol": dict(sorted(per_sym.items(), key=lambda kv: kv[1])),
    }, ensure_ascii=False))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    {"sina": probe_sina, "bs": probe_bs, "bsdebug": probe_bsdebug, "em": probe_em,
     "validate": probe_validate, "offline": probe_offline, "poolfetch": probe_poolfetch,
     "pathfetch": probe_pathfetch, "thr": probe_thr}.get(
        which, lambda: sys.exit(
            "用法: probe_intraday.py sina|bs|bsdebug|em|validate|offline|poolfetch|pathfetch|thr"))()
