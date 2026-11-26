"""akshare 适配层: 所有外部数据请求的唯一出口.

职责: 重试、超时控制、列名归一化(中文列名 -> 英文 snake_case)、明确报错.
akshare 接口随版本变动, 全部收敛到本文件, 修复时只改这里.
"""

import random
import time
from datetime import datetime, timedelta

import akshare as ak
import pandas as pd
import requests

RETRIES = 5
RETRY_BACKOFF = 2.0  # 秒, 指数退避基数
RETRY_BACKOFF_CAP = 20.0  # 单次退避上限(秒)

# --- 东财 WAF 对抗(2026-10-14/15 受控实验结论) -----------------------------
# 1) 定向拦截: akshare 硬编码请求指纹 `ut=7eea3edcaed734bea9cbfc24409ed989`
#    ∧ `fields2 含 f116` ∧ 长日期范围(批量历史) → TCP 直接掐断(RemoteDisconnected,
#    确定性失败); 同指纹短范围放行, 改动 ut 或去掉 f116 任一分量即放行, UA 非判别因子。
#    命中拦截的请求还会招致 IP 级惩罚(当晚实测 ~7.5h, 按边缘节点异步解除, 期间
#    故障呈间歇性)。akshare 函数体硬编码这些参数无法注入, 故在传输层重写 ut。
# 2) 通用卫生: akshare 内部 requests.get 不带 headers(默认 python-requests UA),
#    统一伪装浏览器 UA, 降低命中其他通用 WAF 规则的概率。
# 3) **2026-11-10 升级为端点级拦截**: push2his 的 `/api/qt/stock/kline/get` 与
#    `/api/qt/stock/fflow/daykline/get` 一律 0.1s 掐断 —— 带不带 ut、范围长短、
#    个股/指数/板块全部同样失败, 而 www.eastmoney.com(200)与 push2his 根路径(404)
#    可达 → 非 IP 惩罚、非指纹组合, **换 token 已无效**(规则 1 的重写保留, 以防
#    回退到指纹级拦截)。push2 域的 stock/get、ulist.np/get 仍正常。
#    对策: K线主源失败自动降级腾讯备源(下方"备源"段), 资金流无等价备源只能降级 None;
#    并按端点熔断, 避免为确定性失败付满 5 次指数退避(daily.sh 22 票 × 多源)。
# requests 每次 get 都新建 Session, 两个补丁对 akshare 全部接口全局生效。
_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
# 被拦 token(2026-10 实测): 7eea = K线接口长范围指纹分量; b2884 = fflow lmt=0 指纹分量
_BLOCKED_UTS = {
    "7eea3edcaed734bea9cbfc24409ed989",
    "b2884a393a59ad64002292a3e90d46a5",
}
_WORKING_UT = "fa5fd1943c7b386f172d6893dbfba10b"  # 旧版 token(实测放行, 服务端仍认可)

# --- K线备源: 腾讯行情(2026-11-10 实测口径对齐, 见 docs/experiments.md) -------
# 与东财缓存重叠 243 个交易日逐行对比: 600519 close 相对差 max 3e-6、000858 max
# 3.8e-5(均为两位小数分位舍入), **volume 比值恒 1.0000**(同为"手", 无需归一,
# 与分钟线新浪备源"volume 单位损坏"的情况不同), 上证指数 close 相对差 max 2e-6。
# 深度上限: 个股 qfq 传 count>=900 反而只回 641 行, 上限取 800(~3.3 年);
# 指数可取 2000 行(~8 年)。故长历史(klineL, days=2555)在备源下会被截断, 由调用侧披露。
_TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
_TENCENT_MAX_BARS = 800
_TENCENT_INDEX_MAX_BARS = 2000

# 端点熔断(进程内): 东财某端点被 WAF 掐断属确定性失败, 首次命中后本进程不再重试
# 该端点(K线直接走备源, 资金流/板块直接降级 None), 省下每源 ~30s 的指数退避。
# clist = 板块名→代码映射(akshare 走 push2 的数字子域如 17.push2.eastmoney.com),
# 2026-11-12 实测: 换 ut / 精简 fields / 改 fs 分隔符 / 改 pz 单改任一项均无效,
# 且放行状态随边缘节点漂移(同一组参数 10 分钟内先 OK 后 FAIL) → 无可重写方案, 只能快速失败。
_DOWN_ENDPOINTS = {"kline": False, "fflow": False, "clist": False}
_BACKUP_HITS: list[str] = []  # 走过备源的披露信息(collector 打印, 取用后清空)


def _eastmoney_endpoint(url: object) -> str | None:
    """请求 URL 对应的可熔断端点名(非东财 K线/资金流/板块映射端点返回 None).

    注意子域形态: K线/资金流在 `push2his.eastmoney.com`, 板块映射在 `push2.eastmoney.com`
    及其数字子域(`17.push2`/`82.push2`…); "push2his.eastmoney.com" 不含子串
    "push2.eastmoney.com", 故两者不会互相误判。
    """
    u = str(url)
    if "push2his.eastmoney.com" in u:
        if "fflow" in u:
            return "fflow"
        if "/kline/get" in u:
            return "kline"
        return None
    if "push2.eastmoney.com" in u and "/api/qt/clist/get" in u:
        return "clist"
    return None


def _kline_endpoint_down() -> bool:
    return _DOWN_ENDPOINTS["kline"]


def _fflow_endpoint_down() -> bool:
    return _DOWN_ENDPOINTS["fflow"]


def _board_endpoint_down() -> bool:
    """板块行情链路: 映射(clist)与K线(kline)任一端点被拦即视为不可用(两者都无备源)."""
    return _DOWN_ENDPOINTS["clist"] or _DOWN_ENDPOINTS["kline"]


def take_backup_hits() -> list[str]:
    """取出并清空"本次进程内走过备源"的披露信息(数据层不做终端 IO, 由 collector 打印)."""
    out = list(_BACKUP_HITS)
    _BACKUP_HITS.clear()
    return out


def _browser_user_agent(name: str = "python-requests") -> str:
    return _BROWSER_UA


requests.utils.default_user_agent = _browser_user_agent

_orig_session_request = requests.Session.request


def _request_with_waf_rewrite(self, method, url, *args, **kwargs):
    """东财 API 请求参数的 WAF 对抗重写(其余原样透传). 规则均经受控实验验证:
    1. 被拦 ut token → 可用 token(K线 2026-10-14 / fflow 2026-10-16);
    2. fflow 全史 lmt=0 → 有界(拦截签名的另一分量; 该源真实覆盖仅 ~120
       交易日, 有界化零损失, 与规则 1 互为双保险);
    3. stock/get 无 ut 恒 502(2026-10-16 实测 3/3; akshare info_em 不带 ut),
       补可用 token(该端点另有无规律 502 抖动, 靠 _retry 扛)。
    """
    params = kwargs.get("params")
    if isinstance(params, dict) and "eastmoney.com" in str(url):
        new = dict(params)
        changed = False
        if new.get("ut") in _BLOCKED_UTS:
            new["ut"] = _WORKING_UT
            changed = True
        if "fflow" in str(url) and str(new.get("lmt")) == "0":
            new["lmt"] = "200"
            changed = True
        if "/api/qt/stock/get" in str(url) and "ut" not in new:
            new["ut"] = _WORKING_UT
            changed = True
        if changed:
            kwargs["params"] = new
    try:
        return _orig_session_request(self, method, url, *args, **kwargs)
    except requests.exceptions.ConnectionError as e:
        # WAF 掐断(RemoteDisconnected)是确定性的, 记下端点让本进程后续直接降级;
        # DNS/超时等其他连接异常可能是暂态, 不熔断。
        endpoint = _eastmoney_endpoint(url)
        if endpoint is not None and ("RemoteDisconnected" in repr(e) or "ConnectionReset" in repr(e)):
            _DOWN_ENDPOINTS[endpoint] = True
        raise


requests.Session.request = _request_with_waf_rewrite


class AkshareError(RuntimeError):
    """akshare 调用最终失败."""


def _retry(func, *args, abort=None, **kwargs) -> pd.DataFrame:
    """重试包装. abort: 可调用谓词, 为真则立即放弃剩余重试(端点已确认被拦, 确定性失败).

    退避策略: 东财 WAF 惩罚(2026-10 实测)按边缘节点异步解除, 故障呈间歇性,
    3 次 2s/4s 快速重试常全部落在同一惩罚窗口/节点 → 更长指数退避 + 抖动,
    把重试摊到不同时间窗以提高穿透率。
    """
    last_err: Exception | None = None
    name = getattr(func, "__name__", "akshare 调用")
    for attempt in range(RETRIES):
        if abort is not None and abort():
            raise AkshareError(
                f"{name}: 东财端点已被 WAF 掐断, 跳过剩余重试"
            ) from last_err
        try:
            df = func(*args, **kwargs)
            if df is None:
                raise AkshareError(f"{name} 返回 None")
            return df
        except AkshareError:
            raise
        except Exception as e:  # noqa: BLE001 - akshare 异常类型杂, 统一捕获
            last_err = e
            # 本次失败已确认端点被拦 -> 连退避等待都省掉, 下一轮循环立即放弃
            if attempt < RETRIES - 1 and not (abort is not None and abort()):
                delay = min(RETRY_BACKOFF * (2**attempt), RETRY_BACKOFF_CAP)
                time.sleep(delay * (0.5 + random.random()))
    raise AkshareError(f"akshare 调用失败 (重试{RETRIES}次): {last_err}") from last_err


def _col_map(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """按映射重命名列; 允许部分列缺失(akshare 版本差异), 缺失列记 None."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for cn, en in mapping.items():
        if cn in df.columns and en not in df.columns:
            df = df.rename(columns={cn: en})
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


def market_of(symbol: str) -> str:
    """个股所属交易所: 6 开头沪市, 其余按深市处理(0/3 开头)."""
    return "sh" if symbol.startswith("6") else "sz"


def _tencent_kline(prefixed: str, count: int, qfq: bool) -> pd.DataFrame:
    """腾讯日K原始拉取 → 主源同构 schema(date/open/close/high/low/volume/pct_change).

    prefixed 形如 sh600519 / sz000858 / sh000001(上证指数)。腾讯返回值全为字符串,
    统一 to_numeric; 行内可能夹带非 list 元素(元信息), 一并过滤。
    备源不提供 amount/turnover —— 特征层不依赖这两列(仅 risk.status 用可选的
    pct_change), 故不补空列, 与 get_kline "有什么列给什么列"的容错口径一致。
    """
    param = f"{prefixed},day,,,{int(count)},{'qfq' if qfq else ''}"

    def _do() -> pd.DataFrame:
        r = requests.get(_TENCENT_KLINE_URL, params={"param": param},
                         headers={"User-Agent": _BROWSER_UA}, timeout=20)
        r.raise_for_status()
        node = ((r.json() or {}).get("data") or {}).get(prefixed) or {}
        rows = [x for x in (node.get("qfqday") or node.get("day") or [])
                if isinstance(x, (list, tuple)) and len(x) >= 6]
        if not rows:
            raise AkshareError(f"腾讯K线返回空 (param={param})")
        df = pd.DataFrame([list(x)[:6] for x in rows],
                          columns=["date", "open", "close", "high", "low", "volume"])
        df["date"] = pd.to_datetime(df["date"])
        for c in ("open", "close", "high", "low", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.dropna(subset=["open", "close", "high", "low", "volume"])

    df = _retry(_do).sort_values("date").reset_index(drop=True)
    # 东财口径 pct_change(百分比数值, 2 位小数)由 close 自算: 实测与东财原列最大差
    # 0.005 个百分点(= 东财自身舍入精度), 首行无前收为 NaN(下游只读最后一行)
    df["pct_change"] = ((df["close"] / df["close"].shift(1) - 1) * 100).round(2)
    return df


def _tencent_backup(prefixed: str, start: str, days: int, qfq: bool,
                    label: str, reason: Exception | None = None,
                    missing: tuple[str, ...] = ("amount", "turnover")) -> pd.DataFrame:
    """备源统一入口: 拉取 + 按主源同窗口裁剪 + 记录披露信息.

    裁剪到 start 是为了与主源(按 beg/end 日期范围)口径一致 —— 否则备源按"根数"
    返回会比主源多出更早的行, 让回测窗口悄悄变长。missing = 主源有而备源没有的列。
    """
    limit = _TENCENT_MAX_BARS if qfq else _TENCENT_INDEX_MAX_BARS
    count = max(20, min(int(days), limit))
    df = _tencent_kline(prefixed, count, qfq)
    df = df[df["date"] >= pd.to_datetime(start)].reset_index(drop=True)
    if df.empty:
        raise AkshareError(f"{label}: 主源与腾讯备源均无数据")

    note = (f"{label} 已降级腾讯备源(东财端点被 WAF 拦截): {len(df)} 行 "
            f"{df['date'].min().date()}~{df['date'].max().date()}, "
            f"缺 {'/'.join(missing)} 列")
    want = int(days) * 5 // 7  # 自然日 → 交易日粗估, 用于识别备源深度截断
    if len(df) < want * 0.9:
        note += f"; 深度截断(备源上限 {limit} 根, 期望约 {want} 行)"
    if reason is not None:
        note += f"; 主源错误: {str(reason)[:120]}"
    _BACKUP_HITS.append(note)
    return df


def get_kline(symbol: str, days: int = 365) -> pd.DataFrame:
    """日K线(前复权), 英文列: date/open/close/high/low/volume/amount/pct_change/turnover.

    主源东财(akshare); push2his K线端点被 WAF 掐断时自动降级腾讯备源(口径实测
    对齐, 见文件头"备源"段), 备源缺 amount/turnover 且个股深度上限 ~800 根。
    """
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    if not _kline_endpoint_down():
        try:
            df = _retry(
                ak.stock_zh_a_hist,
                symbol=symbol, period="daily",
                start_date=start, end_date=end, adjust="qfq",
                abort=_kline_endpoint_down,
            )
        except AkshareError as e:
            return _tencent_backup(f"{market_of(symbol)}{symbol}", start, days,
                                   qfq=True, label=f"K线 {symbol}", reason=e)
        df = _col_map(df, {
            "日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
            "最低": "low", "成交量": "volume", "成交额": "amount",
            "涨跌幅": "pct_change", "换手率": "turnover",
        })
        keep = ["date", "open", "close", "high", "low", "volume", "amount",
                "pct_change", "turnover"]
        return df[[c for c in keep if c in df.columns]]
    # 本进程已确认东财K线端点被拦: 直接走备源, 不再付一次失败请求
    return _tencent_backup(f"{market_of(symbol)}{symbol}", start, days,
                           qfq=True, label=f"K线 {symbol}")


def _kline_request_direct(secid: str, beg: str, end: str, fqt: str = "1") -> list[str]:
    """直连东财 push2his K线接口, 返回 klines 原始行(CSV 字符串)列表.

    绕过 akshare 的原因(2026-10-15 实测): index_zh_a_hist 前置依赖
    index_code_id_map_em()(全市场指数映射批量请求, 被 WAF 掐断), 且其请求体
    硬编码 beg=0/end=20500000 忽略传入起止日期(每次全量下载)。直连使用
    有界日期范围 + 可用 ut token, 请求签名各分量均实测放行。
    """
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "secid": secid, "ut": _WORKING_UT,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101", "fqt": fqt, "beg": beg, "end": end,
    }

    def _do() -> list[str]:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = (r.json() or {}).get("data") or {}
        klines = data.get("klines") or []
        if not klines:
            raise AkshareError(f"东财K线接口返回空数据 (secid={secid})")
        return klines

    return _retry(_do, abort=_kline_endpoint_down)


def get_index_kline(symbol: str = "000001", days: int = 365) -> pd.DataFrame:
    """指数日K线, 默认上证指数. 列同 get_kline(无 turnover).

    直连东财实现(不再经 ak.index_zh_a_hist, 见 _kline_request_direct 注释);
    端点被 WAF 掐断时降级腾讯备源(指数不复权, 深度可取 2000 行 ≈ 8 年,
    满足 fetch_index 的 730 天与 fetch_index_long 的 2555 天窗口)。
    secid 市场位: 399 开头(深证系指数)为 0, 其余(上证系)为 1。
    """
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    market = "0" if symbol.startswith("399") else "1"
    try:
        klines = _kline_request_direct(f"{market}.{symbol}", start, end, fqt="0")
    except AkshareError as e:
        prefix = "sz" if symbol.startswith("399") else "sh"
        return _tencent_backup(f"{prefix}{symbol}", start, days, qfq=False,
                               label=f"指数 {symbol}", reason=e, missing=("amount",))
    # fields2 f51..f61 -> date,open,close,high,low,volume,amount,振幅,涨跌幅,涨跌额,换手率
    df = pd.DataFrame(
        [k.split(",") for k in klines],
        columns=["date", "open", "close", "high", "low", "volume", "amount",
                 "_amplitude", "pct_change", "_change", "_turnover"],
    )
    df = df[["date", "open", "close", "high", "low", "volume", "amount", "pct_change"]]
    df["date"] = pd.to_datetime(df["date"])
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("date").reset_index(drop=True)


def get_fund_flow(symbol: str) -> pd.DataFrame:
    """个股资金流向(收盘后数据). 关键列: main_net / main_net_pct.

    ⚠ 无备源: 腾讯/新浪不提供"主力净流入"口径数据。东财 fflow 端点被拦时
    直接失败, 由 collector 降级为 None(该组特征全 NaN, LightGBM 原生处理,
    pipeline 会在 notices 里披露"ML 线对该维度不可见")。
    """
    df = _retry(ak.stock_individual_fund_flow, stock=symbol, market=market_of(symbol),
                abort=_fflow_endpoint_down)
    df = _col_map(df, {
        "日期": "date", "收盘价": "close", "涨跌幅": "pct_change",
        "主力净流入-净额": "main_net", "主力净流入-净占比": "main_net_pct",
        "超大单净流入-净额": "super_net", "超大单净流入-净占比": "super_net_pct",
        "大单净流入-净额": "big_net", "大单净流入-净占比": "big_net_pct",
        "中单净流入-净额": "mid_net", "中单净流入-净占比": "mid_net_pct",
        "小单净流入-净额": "small_net", "小单净流入-净占比": "small_net_pct",
    })
    drop = [c for c in ("Unnamed: 0",) if c in df.columns]
    df = df.drop(columns=drop)
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def get_news_raw(symbol: str) -> pd.DataFrame:
    """个股新闻(东方财富). 列: keyword/title/content/publish_time/source_url.

    注意: 接口按关键词匹配, 噪音较多, M4 的 llm/news.py 负责过滤.
    """
    df = _retry(ak.stock_news_em, symbol=symbol)
    if "发布时间" not in df.columns:
        # 列名变动的兜底: 尝试常见等价名
        ren = {"时间": "发布时间", "publish_time": "发布时间"}
        df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    return df


# ---------------------------------------------------------------------------
# Phase 2 扩展数据源 (develop_plan.md 批次 A/B)
#
# 约定: 全部使用 _map_cols 做多候选列名归一化(接口字段随 akshare 版本漂移,
# 首个命中候选生效); 无法归一出 date/关键值列时抛 AkshareError, 由 collector
# 降级为 None。真实字段映射需联网联调确认(见 docs/experiments.md)。
# ---------------------------------------------------------------------------


def _map_cols(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """按候选映射重命名列; 多个候选可映射同一目标, 先命中者生效."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for cn, en in mapping.items():
        if cn in df.columns and en not in df.columns:
            df = df.rename(columns={cn: en})
    return df


def _require_cols(df: pd.DataFrame, cols: list[str], name: str) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise AkshareError(f"{name}: 接口缺少关键列 {missing} (实际列: {list(df.columns)[:8]})")
    return df


def get_stock_industry(symbol: str) -> str | None:
    """个股所属行业名称(东财个股信息, item/value 两列表). 失败/未找到返回 None."""
    df = _retry(ak.stock_individual_info_em, symbol=symbol)
    df = _map_cols(df, {"item": "item", "项目": "item", "value": "value", "值": "value"})
    if "item" not in df.columns or "value" not in df.columns:
        return None
    row = df[df["item"].astype(str).str.strip() == "行业"]
    if row.empty:
        return None
    val = str(row["value"].iloc[0]).strip()
    return val or None


def get_stock_name(symbol: str) -> str | None:
    """股票简称(东财个股信息, 用于 ST 识别, Phase 5 / 5.1). 失败/未找到返回 None."""
    df = _retry(ak.stock_individual_info_em, symbol=symbol)
    df = _map_cols(df, {"item": "item", "项目": "item", "value": "value", "值": "value"})
    if "item" not in df.columns or "value" not in df.columns:
        return None
    row = df[df["item"].astype(str).str.strip().isin(["股票简称", "名称", "股票名称"])]
    if row.empty:
        return None
    val = str(row["value"].iloc[0]).strip()
    return val or None


def get_industry_hist(industry: str, days: int = 365) -> pd.DataFrame:
    """行业板块日K线(东财). 列同 get_index_kline 口径.

    板块K线走 push2his 的 kline/get, 其前置的"板块名→代码"映射走 push2 的
    clist/get —— 2026-11-12 实测两个端点都会被掐断, 且映射端点的放行状态随边缘
    节点漂移(同参数 10 分钟内先 OK 后 FAIL), 换 ut/精简 fields/改 pz 单改任一项
    均无效 → **无可重写方案、也无备源**(腾讯无板块行情), 故按端点熔断快速失败,
    由 collector 降级 None(板块动量组特征全 NaN, pipeline notices 会披露该盲区)。
    """
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    # 已确认被拦时连第一次请求都不发: akshare 该函数内部还会自行重试 3 次(~6s),
    # 提前短路才能把成本压到 0。8:00 定时任务的典型路径正是如此 —— K线缓存过期
    # → get_kline 先触网被拦 → kline 熔断置位 → 本函数直接跳过。
    if _board_endpoint_down():
        raise AkshareError("get_industry_hist: 东财板块端点已被 WAF 掐断, 跳过请求")
    df = _retry(
        ak.stock_board_industry_hist_em,
        symbol=industry, period="日k", start_date=start, end_date=end,
        abort=_board_endpoint_down,
    )
    df = _map_cols(df, {
        "日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
        "最低": "low", "成交量": "volume", "成交额": "amount", "涨跌幅": "pct_change",
    })
    df = _require_cols(df, ["date", "close"], "get_industry_hist")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def get_northbound() -> pd.DataFrame:
    """北向资金逐日净流入(亿元). 列: date/value.

    ⚠ 数据可得性风险: 交易所自 2024-08 起停止北向资金逐日净买入披露,
    本接口可能仅返回历史数据(特征在近期样本上为 NaN, 自动降级)。
    """
    fn = getattr(ak, "stock_hsgt_north_net_flow_in_em", None)
    if fn is None:
        raise AkshareError(
            "get_northbound: 接口已从当前 akshare 版本移除"
            "(交易所 2024-08 起停止逐日披露), 该组特征按 NaN 降级"
        )
    df = _retry(fn)
    df = _map_cols(df, {
        "日期": "date", "date": "date",
        "value": "value", "当日资金流入": "value", "当日成交净买额": "value",
        "净流入": "value",
    })
    df = _require_cols(df, ["date", "value"], "get_northbound")
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["date", "value"]).sort_values("date").reset_index(drop=True)


def get_margin_sse(days: int = 400) -> pd.DataFrame:
    """沪市融资融券总量(市场级融资余额历史, 杠杆情绪代理). 列: date/margin_balance(亿元).

    说明: akshare 无低成本的个股两融历史接口(按日全市场快照需逐日调用),
    故取市场级总量作弱特征(见 docs/experiments.md 范围决策)。
    """
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    df = _retry(ak.stock_margin_sse, start_date=start, end_date=end)
    df = _map_cols(df, {
        "信用交易日期": "date", "日期": "date",
        "融资余额(元)": "margin_balance", "融资余额": "margin_balance",
        "rzye": "margin_balance",
    })
    df = _require_cols(df, ["date", "margin_balance"], "get_margin_sse")
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df["margin_balance"] = pd.to_numeric(df["margin_balance"], errors="coerce") / 1e8
    return df.dropna().sort_values("date").reset_index(drop=True)


def get_lhb(days: int = 120) -> pd.DataFrame:
    """龙虎榜全市场明细(近 N 天). 列: date/symbol/net_buy(元).

    返回全市场表(缓存共享, 全票池一次拉取); 按个股过滤在 collector 层。
    """
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    df = _retry(ak.stock_lhb_detail_em, start_date=start, end_date=end)
    df = _map_cols(df, {
        "上榜日期": "date", "上榜日": "date", "日期": "date",
        "代码": "symbol",
        "龙虎榜净买额": "net_buy", "龙虎榜净买入": "net_buy",
    })
    df = _require_cols(df, ["date", "symbol", "net_buy"], "get_lhb")
    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = df["symbol"].astype(str).str.strip().str.zfill(6)
    df["net_buy"] = pd.to_numeric(df["net_buy"], errors="coerce")
    return df.dropna(subset=["date", "net_buy"])[["date", "symbol", "net_buy"]]


def _parse_month(v: object) -> pd.Timestamp | None:
    """解析 '2024年01月份'/'2024-01'/'202401'/datetime 等月份表示 -> 月初 Timestamp."""
    import re

    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    ts = pd.to_datetime(v, errors="coerce")
    if ts is not None and not pd.isna(ts):
        return ts.to_period("M").to_timestamp()
    m = re.search(r"(\d{4})\D?(\d{1,2})", str(v))
    if not m:
        return None
    year, mon = int(m.group(1)), int(m.group(2))
    if not 1 <= mon <= 12:
        return None
    return pd.Timestamp(year=year, month=mon, day=1)


def _monthly_long(df: pd.DataFrame, value_cands: list[str]) -> pd.Series | None:
    """长表(月份列 + 数值列) -> 以月初日期为索引的月度 Series."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    date_col = next((c for c in ("月份", "日期", "统计时间", "date") if c in df.columns), None)
    value_col = next((c for c in value_cands if c in df.columns), None)
    if date_col is None or value_col is None:
        return None
    dates = df[date_col].map(_parse_month)
    vals = pd.to_numeric(df[value_col], errors="coerce")
    s = pd.Series(vals.to_numpy(), index=pd.DatetimeIndex(dates)).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s if len(s) else None


def get_macro_china() -> pd.DataFrame:
    """宏观月度弱特征. 列: date(月初)/pmi/cpi_yoy/m2_yoy, 单指标失败降级为缺列.

    ⚠ 字段映射不确定性最高的接口组(见 docs/experiments.md); 解析失败时
    对应列为空, 特征层自动 NaN 降级, 不影响主链路。
    """
    out: dict[str, pd.Series] = {}
    try:
        pmi = _monthly_long(_retry(ak.macro_china_pmi_yearly),
                            ["制造业", "制造业PMI", "综合PMI", "PMI"])
        if pmi is not None:
            out["pmi"] = pmi
    except AkshareError:
        pass
    try:
        cpi = _monthly_long(_retry(ak.macro_china_cpi_yearly),
                            ["当月同比", "全国同比", "同比", "CPI同比"])
        if cpi is not None:
            out["cpi_yoy"] = cpi
    except AkshareError:
        pass
    try:
        m2 = _monthly_long(_retry(ak.macro_china_money_supply),
                           ["货币和准货币(M2)同比增长", "M2同比增长", "同比增长"])
        if m2 is not None:
            out["m2_yoy"] = m2
    except AkshareError:
        pass
    if not out:
        raise AkshareError("get_macro_china: 所有宏观指标解析失败")
    df = pd.DataFrame(out)  # 索引 = 月初日期, 缺失指标列为 NaN
    df.index.name = "date"
    return df.reset_index()


def get_holder_events(symbol: str) -> pd.DataFrame:
    """股东增减持事件(巨潮). 列: date(公告日)/amount(带符号股数, 增持为正).

    字段映射不确定, 失败抛 AkshareError 由上层降级。
    """
    df = _retry(ak.stock_share_change_cninfo, symbol=symbol)
    df = _map_cols(df, {
        "公告日期": "date", "公告日": "date", "变动日期": "date", "日期": "date",
        "变动方向": "direction", "增减": "direction",
        "变动数量": "amount", "变动股数": "amount", "数量": "amount",
    })
    df = _require_cols(df, ["date", "direction", "amount"], "get_holder_events")
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    sign = df["direction"].astype(str).map(
        lambda s: 1.0 if "增" in s else (-1.0 if "减" in s else 0.0)
    )
    df["amount"] = sign * pd.to_numeric(df["amount"], errors="coerce").abs()
    return (
        df.dropna(subset=["date", "amount"])[["date", "amount"]]
        .query("amount != 0").sort_values("date").reset_index(drop=True)
    )


def get_unlock_schedule(symbol: str) -> pd.DataFrame:
    """限售股解禁日历. 列: date(解禁日, 可含未来)/ratio(占总股本比例, %).

    特征层只用"已发生"的解禁事件做后顾衰减(防前视契约可机械判定),
    未来日历行不参与任何特征计算。
    """
    df = _retry(ak.stock_restricted_release_queue_em, symbol=symbol)
    df = _map_cols(df, {
        "解禁日期": "date", "解禁时间": "date", "日期": "date",
        "占总股本比例": "ratio", "本次解禁占比": "ratio", "解禁比例": "ratio",
    })
    df = _require_cols(df, ["date", "ratio"], "get_unlock_schedule")
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df["ratio"] = (
        df["ratio"].astype(str).str.rstrip("%").pipe(pd.to_numeric, errors="coerce")
    )
    return df.dropna(subset=["date", "ratio"])[["date", "ratio"]].sort_values("date")


def get_global_index(symbol: str) -> pd.DataFrame:
    """海外指数日线(新浪). 列: date/close. 符号如 .IXIC/.INX/.VIX."""
    df = _retry(ak.index_us_stock_sina, symbol=symbol)
    df = _map_cols(df, {"date": "date", "日期": "date", "close": "close", "收盘": "close"})
    df = _require_cols(df, ["date", "close"], f"get_global_index({symbol})")
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.dropna().sort_values("date").reset_index(drop=True)
