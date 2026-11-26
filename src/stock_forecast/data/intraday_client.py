"""分钟级行情客户端: 所有 30 分钟 K 线外部请求的唯一出口(与 akshare_client 并列收敛点).

Phase 8.0 实测定型(详见 docs/experiments.md):
- 主源 baostock: 2020-01 起 ~6.8 年 30 分钟历史, 前复权分钟线生效(adjustflag=2),
  独立 TCP 协议, 无东财 WAF 风险; 不支持指数分钟线;
- 备源新浪: 仅 ~12 个月深度, qfq 成交量损坏(复权因子连乘溢出), 降级时恒用
  adjust="" 取原始量;
- 东财分钟级弃用: 服务端硬顶 256 bar ≈ 32 交易日。

落库口径归一(三源原始时间戳均为 bar 终点, 首根 10:00):
固定 schema = date/dt/slot/open/close/high/low/volume/amount, 其中 dt = bar 起点
(09:30/10:00/.../14:30), slot ∈ 1..8; volume 统一为手(baostock/新浪原始均为股,
÷100, 与日频东财缓存口径一致)。

baostock 为可选重依赖: 函数内延迟 import, 缺库时主源不可用自动降级新浪
(与 registry 缺库剔除成员同哲学); akshare 同理延迟 import。
"""

from __future__ import annotations

import atexit
import time
from datetime import datetime

import pandas as pd

from stock_forecast.data.akshare_client import market_of

RETRIES = 3
RETRY_BACKOFF = 2.0  # 秒, 线性退避基数

BS_HISTORY_FLOOR = "2020-01-01"  # baostock 30 分钟线实测数据起点(Phase 8.0)

BAR_MINUTES = 30
# bar 起点 -> slot(A股 8 根 30 分钟 bar, 见 docs/intraday_design.md §1.2)
SLOT_BY_BAR_START = {
    "09:30": 1, "10:00": 2, "10:30": 3, "11:00": 4,
    "13:00": 5, "13:30": 6, "14:00": 7, "14:30": 8,
}

# 落库固定列序(全部消费方依赖此 schema, 与日频 kline 列序风格一致: close 在 high 前)
INTRADAY_COLUMNS = ["date", "dt", "slot", "open", "close", "high", "low", "volume", "amount"]


class IntradayError(RuntimeError):
    """分钟级数据调用最终失败."""


def _retry(func, *args, **kwargs) -> pd.DataFrame:
    """与 akshare_client._retry 同构的小重试: 最终失败抛 IntradayError."""
    last_err: Exception | None = None
    for attempt in range(RETRIES):
        try:
            df = func(*args, **kwargs)
            if df is None:
                raise IntradayError(f"{func.__name__} 返回 None")
            return df
        except IntradayError:
            raise
        except Exception as e:  # noqa: BLE001 - 分钟源异常类型杂, 统一捕获
            last_err = e
            if attempt < RETRIES - 1:
                time.sleep(RETRY_BACKOFF * (attempt + 1))
    raise IntradayError(f"分钟级数据调用失败 (重试{RETRIES}次): {last_err}") from last_err


# ---------------------------------------------------------------------------
# 主源: baostock(登录态为进程级全局, 懒登录 + atexit 登出)
# ---------------------------------------------------------------------------

_BS_LOGGED_IN = False


def _bs_login() -> None:
    global _BS_LOGGED_IN
    if _BS_LOGGED_IN:
        return
    import baostock as bs  # 延迟 import: 缺库时主源不可用, 调用侧降级新浪
    lg = bs.login()
    if lg.error_code != "0":
        raise IntradayError(f"baostock 登录失败: {lg.error_code} {lg.error_msg}")
    _BS_LOGGED_IN = True
    atexit.register(_bs_logout)  # 多次注册无害: 登出前有标志位检查


def _bs_logout() -> None:
    global _BS_LOGGED_IN
    if not _BS_LOGGED_IN:
        return
    try:
        import baostock as bs
        bs.logout()
    except Exception:  # noqa: BLE001 - 进程退出路径, 静默
        pass
    _BS_LOGGED_IN = False


def _bs_fetch(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """baostock 原始拉取(前复权). 手工行迭代: 0.8.x 的 rs.get_data() 内部
    DataFrame.append 与 pandas>=2 不兼容(Phase 8.0 实测验证绕过方案)."""
    _bs_login()
    import baostock as bs
    code = f"{market_of(symbol)}.{symbol}"
    rs = bs.query_history_k_data_plus(
        code, "date,time,open,high,low,close,volume,amount",
        start_date=start_date, end_date=end_date, frequency="30", adjustflag="2")
    if rs.error_code != "0":
        raise IntradayError(f"baostock 查询失败({code}): {rs.error_code} {rs.error_msg}")
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    """归一尾部(两源共用): slot 映射(非 8 时段行丢弃, 防御)、数值化、
    量单位股->手、按 dt 排序去重、固定列序。"""
    df["slot"] = df["dt"].dt.strftime("%H:%M").map(SLOT_BY_BAR_START)
    df = df.dropna(subset=["slot"])
    df["slot"] = df["slot"].astype(int)
    df["date"] = df["dt"].dt.normalize()
    for c in ("open", "close", "high", "low", "volume", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = df["volume"] / 100.0  # 股 -> 手, 与日频东财缓存口径一致
    df = df.drop_duplicates(subset=["dt"], keep="last")
    return df[INTRADAY_COLUMNS].sort_values("dt").reset_index(drop=True)


def _normalize_bs(raw: pd.DataFrame) -> pd.DataFrame:
    """baostock 原始帧 -> 落库 schema. time = 17 位字符串 YYYYMMDDHHMMSSmmm
    (bar 终点口径), pandas format 解析不稳, 用字符串切片提取时分秒(Phase 8.0 结论)."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=INTRADAY_COLUMNS)
    df = raw.copy()
    t = df["time"].astype(str)
    dt_end = pd.to_datetime(df["date"]) + pd.to_timedelta(
        t.str[8:10] + ":" + t.str[10:12] + ":" + t.str[12:14])
    df["dt"] = dt_end - pd.Timedelta(minutes=BAR_MINUTES)  # 终点口径 -> 起点口径
    return _finalize(df)


# ---------------------------------------------------------------------------
# 备源: 新浪(仅 ~12 个月深度; qfq 量损坏 -> 恒取 adjust="" 原始量)
# ---------------------------------------------------------------------------


def _sina_fetch(prefixed_code: str) -> pd.DataFrame:
    """新浪 30 分钟原始拉取. prefixed_code 形如 sh600519 / sz000858."""
    import akshare as ak  # 延迟 import: 备源依赖与主源解耦
    df = ak.stock_zh_a_minute(symbol=prefixed_code, period="30", adjust="")
    if df is None or len(df) == 0:
        raise IntradayError(f"新浪分钟线返回空({prefixed_code})")
    return df


def _normalize_sina(raw: pd.DataFrame) -> pd.DataFrame:
    """新浪原始帧 -> 落库 schema. day 列为 bar 终点口径; 列名漂移即明确报错
    (收敛点修复原则, 不在别处兜底猜测)."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=INTRADAY_COLUMNS)
    if "day" not in raw.columns:
        raise IntradayError(f"新浪分钟线列名漂移: {list(raw.columns)}")
    df = raw.copy()
    df["dt"] = pd.to_datetime(df["day"]) - pd.Timedelta(minutes=BAR_MINUTES)
    if "amount" not in df.columns:
        df["amount"] = None
    return _finalize(df)


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------


def get_kline_30m(symbol: str, start_date: str = BS_HISTORY_FLOOR) -> pd.DataFrame:
    """个股 30 分钟 K 线(前复权, dt=bar 起点, volume=手), 主源 baostock 失败降级新浪.

    新浪备源不支持 start_date(固定返回最近 ~12 个月窗口), 增量语义由调用侧
    (collector 合并去重)保证。双源皆失败抛 IntradayError。
    """
    end_date = datetime.now().strftime("%Y-%m-%d")
    try:
        df = _normalize_bs(_retry(_bs_fetch, symbol, start_date, end_date))
        if len(df) > 0:
            return df
    except IntradayError:
        pass  # 主源失败/缺库 -> 降级备源
    df = _normalize_sina(_retry(_sina_fetch, f"{market_of(symbol)}{symbol}"))
    if len(df) == 0:
        raise IntradayError(f"双源均无 30 分钟数据({symbol})")
    return df


def get_index_kline_30m(symbol: str = "000001") -> pd.DataFrame:
    """指数 30 分钟 K 线. 唯一来源: 新浪(baostock 无指数分钟线, Phase 8.0 实测);
    深度 ~12 个月, 仅够近端特征用, 回测早期 fold 该组特征按 NaN 降级。"""
    prefix = "sz" if symbol.startswith("399") else "sh"
    df = _normalize_sina(_retry(_sina_fetch, f"{prefix}{symbol}"))
    if len(df) == 0:
        raise IntradayError(f"指数 30 分钟无数据({symbol})")
    return df
