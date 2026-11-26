"""K线备源(data/akshare_client 腾讯降级 + 端点熔断)离线单测: 全程不触网.

背景(2026-11-10 实测): 东财 push2his 的 kline/get 与 fflow/daykline/get 已被
WAF **端点级**拦截(带不带 ut、范围长短、个股/指数/板块一律 0.1s RemoteDisconnected,
而站点首页可达 → 非 IP 惩罚, 换 token 无效)。本测试覆盖:
- 腾讯响应解析(字符串数值、夹带非 list 行、乱序、qfqday/day 两种键);
- 主源失败 → 备源降级, 且 schema 满足 collector.EXPECTED_COLUMNS 的最小列集合;
- volume **不做单位归一**(腾讯日K 与东财同为"手", 实测比值恒 1.0000);
- pct_change 由前复权 close 自算(东财同口径);
- 按主源同窗口裁剪(避免备源按"根数"返回让回测窗口悄悄变长) + 深度截断披露;
- 端点熔断: 首次 RemoteDisconnected 后本进程不再重试东财, 且**不退避等待**;
- 资金流/板块无等价备源 → 快速失败交由 collector 降级 None。
"""

import json

import pandas as pd
import pytest
import requests

from stock_forecast.data import akshare_client as akc
from stock_forecast.data import collector


def _days(n: int) -> list[str]:
    """最近 n 个工作日(以今天为终点): 保证与主源的"近 days 天"窗口有重叠."""
    return list(pd.bdate_range(end=pd.Timestamp.now().normalize(),
                               periods=n).strftime("%Y-%m-%d"))


def _row(day: str, close: float, volume: float = 25000.0) -> list[str]:
    """腾讯行格式: [date, open, close, high, low, volume](全字符串)."""
    return [day, f"{close - 1:.2f}", f"{close:.2f}", f"{close + 2:.2f}",
            f"{close - 2:.2f}", f"{volume:.3f}"]


def _rows(n: int, close0: float = 1400.0) -> list[list[str]]:
    return [_row(d, close0 + i, 25000.0 + i) for i, d in enumerate(_days(n))]


class _Resp:
    def __init__(self, payload: dict, status: int = 200):
        self._payload = payload
        self.status_code = status
        self.text = json.dumps(payload, ensure_ascii=False)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeGet:
    """按 param 里的代码返回预置腾讯响应; 记录调用参数便于断言."""

    def __init__(self, payloads: dict[str, list]):
        self.payloads = payloads
        self.calls: list[str] = []

    def __call__(self, url, params=None, headers=None, timeout=None):
        assert url == akc._TENCENT_KLINE_URL, url
        param = (params or {}).get("param", "")
        self.calls.append(param)
        code = param.split(",")[0]
        rows = self.payloads.get(code)
        if rows is None:
            return _Resp({"code": 0, "msg": "", "data": {}})
        key = "qfqday" if param.endswith("qfq") else "day"
        return _Resp({"code": 0, "msg": "", "data": {code: {key: rows}}})


def _install(monkeypatch, payloads: dict[str, list]) -> _FakeGet:
    fake = _FakeGet(payloads)
    monkeypatch.setattr(akc.requests, "get", fake)
    return fake


def _primary_down(monkeypatch, name="stock_zh_a_hist"):
    """主源模拟东财被 WAF 掐断(未触发熔断, 走满重试后降级备源)."""
    def boom(*args, **kwargs):
        raise requests.exceptions.ConnectionError(
            "('Connection aborted.', RemoteDisconnected('Remote end closed connection'))"
        )

    monkeypatch.setattr(akc.ak, name, boom)


def _forbid(msg: str):
    """被调用即测试失败(pytest.fail 抛 Failed, 不会被业务 except 吞掉)."""
    def _f(*args, **kwargs):
        pytest.fail(msg)

    return _f


def _raise(msg: str):
    def _f(*args, **kwargs):
        raise akc.AkshareError(msg)

    return _f


@pytest.fixture(autouse=True)
def defused(monkeypatch):
    """熔断标志/披露队列是进程内状态, 每个测试前后复位; 退避 sleep 换成计数桩."""
    class _NoSleep:
        calls = 0

        @staticmethod
        def sleep(seconds):
            _NoSleep.calls += 1

    monkeypatch.setattr(akc, "time", _NoSleep)
    akc._DOWN_ENDPOINTS.update({"kline": False, "fflow": False, "clist": False})
    akc._BACKUP_HITS.clear()
    yield _NoSleep
    akc._DOWN_ENDPOINTS.update({"kline": False, "fflow": False, "clist": False})
    akc._BACKUP_HITS.clear()


# ---------- 腾讯响应解析 ----------

def test_tencent_parse_handles_strings_junk_and_unordered(monkeypatch):
    rows = _rows(5)
    rows.append({"nd": "2026"})                # 夹带的非 list 元信息行
    rows.append(["2026-01-09", "1.0", "2.0"])  # 字段不足的行
    rows[1], rows[2] = rows[2], rows[1]        # 乱序, 应按日期排序
    _install(monkeypatch, {"sh600519": rows})

    df = akc._tencent_kline("sh600519", 400, qfq=True)
    assert len(df) == 5
    assert list(df.columns) == ["date", "open", "close", "high", "low", "volume", "pct_change"]
    assert df["date"].is_monotonic_increasing
    for c in ("open", "close", "high", "low", "volume"):
        assert pd.api.types.is_numeric_dtype(df[c]), c
    # 首行无前收 -> NaN; 其余由 close 自算(东财口径: 百分比数值, 2 位小数)
    assert pd.isna(df["pct_change"].iloc[0])
    expected = round((df["close"].iloc[1] / df["close"].iloc[0] - 1) * 100, 2)
    assert df["pct_change"].iloc[1] == pytest.approx(expected)


def test_tencent_empty_response_raises(monkeypatch):
    _install(monkeypatch, {})
    with pytest.raises(akc.AkshareError):
        akc._tencent_kline("sh600519", 400, qfq=True)


# ---------- get_kline 降级 ----------

def test_get_kline_falls_back_to_tencent(monkeypatch):
    _primary_down(monkeypatch)
    fake = _install(monkeypatch, {"sh600519": _rows(300)})

    df = akc.get_kline("600519", days=365)
    assert fake.calls and fake.calls[0].startswith("sh600519,day,,,")
    assert fake.calls[0].endswith(",qfq")            # 个股走前复权
    # 满足 collector 健康检查的最小列集合(amount/turnover 备源不提供)
    assert set(collector.EXPECTED_COLUMNS["kline"]) <= set(df.columns)
    assert "amount" not in df.columns and "turnover" not in df.columns
    hits = akc.take_backup_hits()
    assert len(hits) == 1 and "腾讯备源" in hits[0] and "600519" in hits[0]
    assert "缺 amount/turnover 列" in hits[0]        # 个股主源有这两列
    assert akc.take_backup_hits() == []              # 取用后清空


def test_backup_volume_unit_is_not_rescaled(monkeypatch):
    """腾讯日K volume 与东财同为"手"(实测比值恒 1.0000), 备源不得再 /100."""
    _primary_down(monkeypatch)
    today = pd.Timestamp.now().normalize().strftime("%Y-%m-%d")
    _install(monkeypatch, {"sh600519": [_row(today, 1439.0, volume=25000.0)]})
    df = akc.get_kline("600519", days=365)
    assert float(df["volume"].iloc[0]) == 25000.0


def test_backup_crops_to_primary_window(monkeypatch):
    """备源按根数返回, 须裁剪到主源同一日期窗口(否则回测窗口悄悄变长)."""
    _primary_down(monkeypatch)
    _install(monkeypatch, {"sh600519": _rows(400)})
    df = akc.get_kline("600519", days=365)
    cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=365)
    assert df["date"].min() >= cutoff
    assert 0 < len(df) < 400


def test_deep_market_uses_sz_prefix(monkeypatch):
    _primary_down(monkeypatch)
    fake = _install(monkeypatch, {"sz000858": _rows(30)})
    df = akc.get_kline("000858", days=365)
    assert fake.calls[0].startswith("sz000858,")
    assert len(df) == 30


def test_long_window_discloses_truncation(monkeypatch):
    """Phase 8 长历史(2555 天)超出备源个股深度上限 -> 必须显式披露截断."""
    _primary_down(monkeypatch)
    _install(monkeypatch, {"sh600519": _rows(akc._TENCENT_MAX_BARS + 1)})
    df = akc.get_kline("600519", days=collector.LONG_KLINE_DAYS)
    assert len(df) == akc._TENCENT_MAX_BARS + 1
    assert "深度截断" in akc.take_backup_hits()[0]


def test_backup_also_fails_raises(monkeypatch):
    """主源与备源都拿不到数据 -> 抛 AkshareError(由 collector 降级 None, 不 crash)."""
    _primary_down(monkeypatch)
    _install(monkeypatch, {})
    with pytest.raises(akc.AkshareError):
        akc.get_kline("600519")


# ---------- get_index_kline 降级 ----------

def test_index_kline_falls_back(monkeypatch):
    monkeypatch.setattr(akc, "_kline_request_direct", _raise("东财端点被拦"))
    fake = _install(monkeypatch, {"sh000001": _rows(500)})

    df = akc.get_index_kline("000001", days=730)
    assert fake.calls[0].startswith("sh000001,day,,,")
    assert not fake.calls[0].endswith("qfq")         # 指数不复权
    assert set(collector.EXPECTED_COLUMNS["index"]) <= set(df.columns)
    hit = akc.take_backup_hits()[0]
    assert "指数 000001" in hit and "缺 amount 列" in hit   # 指数主源本就无 turnover


def test_sz_index_prefix(monkeypatch):
    monkeypatch.setattr(akc, "_kline_request_direct", _raise("被拦"))
    fake = _install(monkeypatch, {"sz399001": _rows(20)})
    akc.get_index_kline("399001", days=365)
    assert fake.calls[0].startswith("sz399001,")


def test_index_long_window_within_backup_limit(monkeypatch):
    """指数备源可取 2000 根, 长历史窗口(2555 天 ≈ 1825 交易日)不被截断."""
    monkeypatch.setattr(akc, "_kline_request_direct", _raise("被拦"))
    _install(monkeypatch, {"sh000001": _rows(1800)})
    df = akc.get_index_kline("000001", days=collector.LONG_KLINE_DAYS)
    assert "深度截断" not in akc.take_backup_hits()[0]
    assert len(df) > 1700


# ---------- 端点熔断 ----------

def test_eastmoney_endpoint_classification():
    kline = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    fflow = "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get"
    assert akc._eastmoney_endpoint(kline) == "kline"
    assert akc._eastmoney_endpoint(fflow) == "fflow"
    assert akc._eastmoney_endpoint("https://push2.eastmoney.com/api/qt/stock/get") is None
    assert akc._eastmoney_endpoint(akc._TENCENT_KLINE_URL) is None


def test_clist_endpoint_classification():
    """板块映射走 push2 的数字子域; push2his 不得被误判成 clist(反之亦然)."""
    for host in ("17.push2.eastmoney.com", "82.push2.eastmoney.com", "push2.eastmoney.com"):
        url = f"https://{host}/api/qt/clist/get"
        assert akc._eastmoney_endpoint(url) == "clist", url
    # 同为 push2 域的其他端点仍正常(stock/get 与 ulist 实测可用), 不得熔断
    assert akc._eastmoney_endpoint("https://17.push2.eastmoney.com/api/qt/ulist.np/get") is None
    assert akc._eastmoney_endpoint("https://push2.eastmoney.com/api/qt/ulist.np/get") is None
    assert akc._eastmoney_endpoint("https://datacenter-web.eastmoney.com/api/data/v1/get") is None
    # push2his 的 K线不能被 clist 规则抢走
    assert akc._eastmoney_endpoint(
        "https://push2his.eastmoney.com/api/qt/stock/kline/get") == "kline"


def _waf_call(monkeypatch, url, exc):
    """经传输层补丁发一次请求, 触发(或不触发)熔断."""
    def boom(self, method, u, *args, **kwargs):
        raise exc

    monkeypatch.setattr(akc, "_orig_session_request", boom)
    with pytest.raises(type(exc)):
        akc._request_with_waf_rewrite(None, "GET", url)


def test_remote_disconnect_trips_breaker(monkeypatch):
    err = requests.exceptions.ConnectionError(
        "('Connection aborted.', RemoteDisconnected('Remote end closed connection'))")
    _waf_call(monkeypatch, "https://push2his.eastmoney.com/api/qt/stock/kline/get", err)
    assert akc._DOWN_ENDPOINTS["kline"] is True
    assert akc._DOWN_ENDPOINTS["fflow"] is False


def test_transient_network_error_does_not_trip(monkeypatch):
    """DNS/超时等暂态故障不熔断(仍靠退避重试穿透)."""
    _waf_call(monkeypatch, "https://push2his.eastmoney.com/api/qt/stock/kline/get",
              requests.exceptions.ConnectionError("Name or service not known"))
    assert akc._DOWN_ENDPOINTS["kline"] is False


def test_other_host_does_not_trip(monkeypatch):
    _waf_call(monkeypatch, akc._TENCENT_KLINE_URL,
              requests.exceptions.ConnectionError("RemoteDisconnected"))
    assert akc._DOWN_ENDPOINTS == {"kline": False, "fflow": False, "clist": False}


def test_breaker_makes_get_kline_skip_primary(monkeypatch):
    akc._DOWN_ENDPOINTS["kline"] = True
    monkeypatch.setattr(akc.ak, "stock_zh_a_hist", _forbid("熔断后不应再请求东财"))
    _install(monkeypatch, {"sh600519": _rows(30)})
    df = akc.get_kline("600519", days=365)
    assert len(df) == 30
    assert "腾讯备源" in akc.take_backup_hits()[0]


def test_retry_abort_skips_backoff(defused):
    """熔断谓词为真时: 只付一次失败请求, 不退避等待, 不跑满 5 次."""
    calls = []

    def flaky():
        calls.append(1)
        akc._DOWN_ENDPOINTS["fflow"] = True      # 模拟首次失败即被识别为端点拦截
        raise requests.exceptions.ConnectionError("RemoteDisconnected")

    with pytest.raises(akc.AkshareError) as ei:
        akc._retry(flaky, abort=akc._fflow_endpoint_down)
    assert len(calls) == 1
    assert defused.calls == 0                    # time.sleep 未被调用
    assert "跳过剩余重试" in str(ei.value)


def test_fund_flow_fast_fails_without_backup(monkeypatch):
    """资金流无等价备源: 端点熔断后直接失败, 由 collector 降级 None."""
    akc._DOWN_ENDPOINTS["fflow"] = True
    monkeypatch.setattr(akc.ak, "stock_individual_fund_flow", _forbid("不应请求东财"))
    with pytest.raises(akc.AkshareError):
        akc.get_fund_flow("600519")


def test_industry_hist_aborts_on_kline_breaker(monkeypatch):
    """板块K线与个股同端点: 熔断后不再重试(无备源, 降级 None)."""
    akc._DOWN_ENDPOINTS["kline"] = True
    monkeypatch.setattr(akc.ak, "stock_board_industry_hist_em", _forbid("不应请求东财"))
    with pytest.raises(akc.AkshareError):
        akc.get_industry_hist("白酒Ⅱ")


def test_clist_disconnect_trips_only_clist(monkeypatch):
    """板块映射端点被掐断只熔断 clist, 不牵连 K线/资金流(三者独立)."""
    err = requests.exceptions.ConnectionError(
        "('Connection aborted.', RemoteDisconnected('Remote end closed connection'))")
    _waf_call(monkeypatch, "https://17.push2.eastmoney.com/api/qt/clist/get", err)
    assert akc._DOWN_ENDPOINTS == {"kline": False, "fflow": False, "clist": True}


def test_industry_hist_fast_fails_on_clist_breaker(defused, monkeypatch):
    """映射端点被拦 → 板块行情只付 1 次请求且不退避(省下 5 次退避 ≈30s)."""
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        akc._DOWN_ENDPOINTS["clist"] = True
        raise requests.exceptions.ConnectionError("RemoteDisconnected")

    monkeypatch.setattr(akc.ak, "stock_board_industry_hist_em", flaky)
    with pytest.raises(akc.AkshareError):
        akc.get_industry_hist("元件")
    assert len(calls) == 1
    assert defused.calls == 0


def test_industry_hist_short_circuits_without_request(monkeypatch):
    """已确认被拦时连第一次请求都不发(akshare 该函数内部还会自行重试 3 次, 约 6s)."""
    akc._DOWN_ENDPOINTS["clist"] = True
    monkeypatch.setattr(akc.ak, "stock_board_industry_hist_em", _forbid("不应请求东财"))
    with pytest.raises(akc.AkshareError) as ei:
        akc.get_industry_hist("元件")
    assert "跳过请求" in str(ei.value)


# ---------- 采集层披露 ----------

def test_collector_reports_backup_hits(monkeypatch, capsys):
    """数据层只记录, 终端披露由 collector 打印(黄色告警, 与既有降级告警同风格)."""
    monkeypatch.setattr(akc, "take_backup_hits",
                        lambda: ["K线 600519 已降级腾讯备源(东财端点被 WAF 拦截): 243 行"])
    collector._report_backups()
    assert "腾讯备源" in capsys.readouterr().out


def test_fetch_kline_uses_cache_without_backup(monkeypatch):
    """缓存新鲜时不触网(也就不会产生备源披露); 主源恢复后下次过期自动回到东财口径."""
    cached = pd.DataFrame({"date": pd.to_datetime(["2026-11-10"]), "close": [1439.0]})
    monkeypatch.setattr(collector.cache, "is_fresh", lambda key, today=None: True)
    monkeypatch.setattr(collector.cache, "load", lambda key: cached)
    monkeypatch.setattr(akc, "get_kline", _forbid("缓存新鲜时不应触网"))
    assert collector.fetch_kline("600519") is cached
