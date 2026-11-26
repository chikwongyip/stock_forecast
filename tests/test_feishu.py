"""飞书推送(output/feishu.py)离线单测: 卡片结构/配色、签名、五条降级路径全部不触网.

网络出口只有一个 `_post`, 测试里一律 monkeypatch 替换:
- 未配置 webhook → 静默跳过且**绝不触网**(fake_post 直接 fail);
- 成功 / HTTP 非 200 / 飞书 code != 0 / 网络异常 → 返回中文提示, 不抛异常;
- 卡片只从 `render.build_report_dict` 的 report dict 渲染(不变量 8),
  合规拦截与执行失败走中性卡片(不含方向/置信度, 不变量 6)。
"""

import io
import json
import subprocess
import sys
import urllib.error

from rich.console import Console

from stock_forecast import cli
from stock_forecast.config import DISCLAIMER, Settings, get_settings
from stock_forecast.fusion import combine
from stock_forecast.output import feishu, render
from stock_forecast.output.rhythm import SLOT_TIMES
from stock_forecast.risk import compliance

S = get_settings()

HOOK = "https://open.feishu.cn/open-apis/bot/v2/hook/fake-token"
OK_BODY = '{"code":0,"msg":"success","data":{}}'


def _settings(**over) -> Settings:
    base = {"feishu_webhook_url": "", "feishu_webhook_secret": "", "feishu_timeout": 5.0}
    base.update(over)
    return Settings(**base)


def _report(probs=None, fuse_kw=None, **report_kw) -> dict:
    """离线构造 report(走真实 build_report_dict, 与 CLI --json/Web 同一数据源).

    fuse_kw 透传 combine.fuse(regime/risk_status 等); report_kw 透传 build_report_dict
    (scenarios/rhythm 等)。
    """
    fused = combine.fuse(probs or {"p_up": 0.6, "p_flat": 0.25, "p_down": 0.15},
                         {"available": False}, settings=S, **(fuse_kw or {}))
    return render.build_report_dict(
        "600519", "2026-11-07", fused, {"available": False},
        "综合研判: 技术面偏多, 舆情面不可用。",
        regime_info={"available": True, "regime": "震荡", "as_of": "2026-11-07",
                     "reason": "MA20 上穿 MA60"},
        track_summary={"as_of": "2026-11-07",
                       "pool": {"n_settled": 40, "rolling20_direction_accuracy": 0.58,
                                "rolling60_direction_accuracy": 0.55},
                       "symbol": {"n": 8, "hit_rate": 0.5, "direction_accuracy": 0.62,
                                  "recent20_hit_rate": 0.5}},
        **report_kw,
    )


def _text(card: dict) -> str:
    return json.dumps(card, ensure_ascii=False)


def _capture(monkeypatch, response=(200, OK_BODY)):
    """替换网络出口, 记录调用; 返回 calls 列表(每项含 url/payload/timeout)."""
    calls = []

    def fake_post(url, payload, timeout):
        calls.append({"url": url, "payload": payload, "timeout": timeout})
        return response

    monkeypatch.setattr(feishu, "_post", fake_post)
    return calls


# ---------- 卡片构造 ----------

def test_card_header_color_follows_direction():
    cases = [
        ({"p_up": 0.60, "p_flat": 0.25, "p_down": 0.15}, "偏涨", "green"),
        ({"p_up": 0.10, "p_flat": 0.20, "p_down": 0.70}, "偏跌", "red"),
        ({"p_up": 0.34, "p_flat": 0.32, "p_down": 0.34}, "震荡/观望", "orange"),
    ]
    for probs, direction, template in cases:
        report = _report(probs)
        assert report["direction"] == direction, report["direction"]
        card = feishu.build_card(report)
        assert card["msg_type"] == "interactive"
        assert card["card"]["header"]["template"] == template
        # 标题恒含"走势预测": 机器人开启自定义关键词时可用"预测"命中
        title = card["card"]["header"]["title"]["content"]
        assert "走势预测" in title and "600519" in title and direction in title


def test_card_content_comes_from_report_dict():
    report = _report()
    text = _text(feishu.build_card(report))
    assert report["direction"] in text
    assert report["confidence"] in text
    assert f"{report['probs']['p_up']:.1%}" in text
    assert report["date"] in text
    assert report["regime"]["regime"] in text
    assert "历史实盘准确率" in text
    assert "预测分布区间" not in text  # scenarios 为 null 时该段隐藏(与终端同口径)


def test_card_includes_scenarios_and_keeps_caliber_note():
    report = _report(scenarios={"q25": -0.01, "q25_scenario": "悲观", "q50": 0.0,
                                "q50_scenario": "中性", "q75": 0.012, "q75_scenario": "乐观",
                                "scenarios": [{"name": "悲观", "prob": 0.25, "typical_move": -0.01}],
                                "lookback_days": 120, "note": "三点混合的情景示意, 非收益分布预测"})
    text = _text(feishu.build_card(report))
    assert "预测分布区间" in text and "情景示意" in text
    assert "三点混合的情景示意" in text  # 口径说明随卡片透传


# 日内节奏(Phase 8 转向方案 b)的合成载荷: 8 个 slot, 字段名与 rhythm.rhythm_stats 一致。
# 占比逐 slot 取不同值, 才能断言"行与 slot 一一对应"而不是碰巧全等。
RHYTHM = {
    "as_of": "2026-11-10",
    "lookback_days": 250,
    "slots": [
        {"slot": i, "time": t, "n_days": 250,
         "abs_p25": 0.0006 + i * 0.0001, "abs_p50": 0.0014 + i * 0.0001,
         "abs_p75": 0.0025 + i * 0.0002,
         "up_share": round(0.20 + i * 0.02, 3), "flat_share": 0.30,
         "down_share": round(0.50 - i * 0.02, 3)}
        for i, t in enumerate(SLOT_TIMES, start=1)
    ],
    "profiles": None,
    "note": "历史统计仅作节奏参考, 不构成预测",
}


def _rhythm_element(card: dict) -> str:
    for el in card["card"]["elements"]:
        if el["tag"] == "div" and "日内节奏参考" in el["text"]["content"]:
            return el["text"]["content"]
    raise AssertionError("卡片里没有日内节奏段")


def test_card_lists_every_slot_band_and_shares():
    """每个时段都要逐条列出: 波幅带(P25~P75 + 中位) 与 历史 涨/平/跌 占比."""
    card = feishu.build_card(_report(rhythm=RHYTHM))
    lines = _rhythm_element(card).split("\n")
    assert "各时段波幅与历史涨/平/跌占比" in lines[0] and "近 250 个交易日" in lines[0]
    assert "P25~P75" in lines[1] and "涨/平/跌" in lines[1]  # 列含义统一在段首说明
    rows = lines[2:]
    assert len(rows) == len(RHYTHM["slots"]) == 8
    for slot, line in zip(RHYTHM["slots"], rows):
        assert line.startswith(f"{slot['slot']} {slot['time']}"), line
        assert f"{slot['abs_p25']:.2%}~{slot['abs_p75']:.2%}" in line, line
        assert f"({slot['abs_p50']:.2%})" in line, line
        shares = (f"{slot['up_share']:.0%}/{slot['flat_share']:.0%}"
                  f"/{slot['down_share']:.0%}")
        assert line.endswith(f"| {shares}"), line
    assert RHYTHM["note"] in _text(card)   # 口径说明(非预测宣称)随卡片透传


def test_card_hides_rhythm_when_absent():
    assert "日内节奏参考" not in _text(feishu.build_card(_report()))
    assert "日内节奏参考" not in _text(feishu.build_card(_report(rhythm=None)))
    assert "日内节奏参考" not in _text(feishu.build_card(_report(rhythm={"slots": []})))


def test_card_always_carries_disclaimer_and_no_forbidden_words():
    for card in (feishu.build_card(_report()),
                 feishu.build_blocked_card({"symbol": "600519", "date": "2026-11-07"}),
                 feishu.build_error_card("600519", "K线数据不可用")):
        text = _text(card)
        assert "不构成任何投资建议" in text
        assert not [w for w in compliance.FORBIDDEN_WORDS if w in text]


def test_card_clips_long_narrative():
    report = _report()
    report["narrative"] = "研判" * 5000
    text = _text(feishu.build_card(report))
    assert "…" in text
    assert len(text.encode("utf-8")) < 20000  # 卡片体积有界, 不会撑爆飞书消息限制


def test_card_marks_unavailable_stock():
    report = _report(fuse_kw={"risk_status": {
        "applicable": False, "reference_only": False, "label": "停牌",
        "statuses": ["停牌"], "reason": "", "warnings": ["当前停牌"]}})
    card = feishu.build_card(report)
    assert report["applicability"] == "不适用"
    assert card["card"]["header"]["template"] == "grey"
    assert "不适用" in card["card"]["header"]["title"]["content"]
    assert "交易状态降级" in _text(card)


def test_blocked_card_has_no_direction_or_confidence():
    payload = compliance.blocked_payload("600519", "2026-11-07", ["出现买卖/诱导措辞: 买入"])
    text = _text(feishu.build_blocked_card(payload))
    assert "已拦截" in text and "compliance_log.jsonl" in text
    for leaked in ("偏涨", "偏跌", "置信度", "综合研判", "p_up"):
        assert leaked not in text


# ---------- 传输层 ----------

def test_sign_matches_feishu_algorithm(monkeypatch):
    import base64
    import hashlib
    import hmac

    calls = _capture(monkeypatch)
    msg = feishu.send(feishu.build_card(_report()), _settings(feishu_webhook_url=HOOK,
                                                             feishu_webhook_secret="sec"))
    assert msg is None
    payload = calls[0]["payload"]
    ts = int(payload["timestamp"])
    expected = base64.b64encode(
        hmac.new(f"{ts}\nsec".encode("utf-8"), digestmod=hashlib.sha256).digest()
    ).decode()
    assert payload["sign"] == expected


def test_no_sign_without_secret(monkeypatch):
    calls = _capture(monkeypatch)
    assert feishu.send(feishu.build_card(_report()), _settings(feishu_webhook_url=HOOK)) is None
    payload = calls[0]["payload"]
    assert "sign" not in payload and "timestamp" not in payload
    assert calls[0]["url"] == HOOK and calls[0]["timeout"] == 5.0


def test_unconfigured_webhook_skips_without_network(monkeypatch):
    def fake_post(url, payload, timeout):
        raise AssertionError("未配置 webhook 时不得触网")

    monkeypatch.setattr(feishu, "_post", fake_post)
    assert feishu.configured(_settings()) is False
    result = {"ok": True, "blocked": False, "violations": [], "report": _report()}
    msg = feishu.push_prediction(result, symbol="600519", settings=_settings())
    assert msg and "FEISHU_WEBHOOK_URL" in msg


def test_http_error_returns_message(monkeypatch):
    _capture(monkeypatch, response=(500, "internal error"))
    msg = feishu.send(feishu.build_card(_report()), _settings(feishu_webhook_url=HOOK))
    assert msg and "HTTP 500" in msg


def test_feishu_error_code_returns_hint(monkeypatch):
    _capture(monkeypatch, response=(200, '{"code":19024,"msg":"Key Words Not Found"}'))
    msg = feishu.send(feishu.build_card(_report()), _settings(feishu_webhook_url=HOOK))
    assert msg and "19024" in msg and "关键词" in msg


def test_legacy_status_code_shape(monkeypatch):
    _capture(monkeypatch, response=(200, '{"StatusCode":0,"StatusMessage":"success"}'))
    assert feishu.send(feishu.build_card(_report()), _settings(feishu_webhook_url=HOOK)) is None


def test_network_exception_is_degraded(monkeypatch):
    def fake_post(url, payload, timeout):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(feishu, "_post", fake_post)
    msg = feishu.send(feishu.build_card(_report()), _settings(feishu_webhook_url=HOOK))
    assert msg and "飞书推送失败" in msg  # 不抛异常(不变量 5)


def test_unparsable_response_body(monkeypatch):
    _capture(monkeypatch, response=(200, "<html>not json</html>"))
    msg = feishu.send(feishu.build_card(_report()), _settings(feishu_webhook_url=HOOK))
    assert msg and "code=-1" in msg


# ---------- push_prediction 分派 ----------

def test_push_success_returns_none(monkeypatch):
    _capture(monkeypatch)
    result = {"ok": True, "blocked": False, "violations": [], "report": _report(),
              "symbol": "600519", "date": "2026-11-07"}
    assert feishu.push_prediction(result, settings=_settings(feishu_webhook_url=HOOK)) is None


def test_push_failed_result_sends_error_card(monkeypatch):
    calls = _capture(monkeypatch)
    result = {"ok": False, "notices": ["扩展源特征缺失"],
              "error": "未找到已训练模型. 请先运行 backtest --pool"}
    assert feishu.push_prediction(result, symbol="600519",
                                  settings=_settings(feishu_webhook_url=HOOK)) is None
    text = _text(calls[0]["payload"])
    assert "执行失败" in text and "未找到已训练模型" in text and "600519" in text


def test_push_blocked_result_sends_neutral_card(monkeypatch):
    calls = _capture(monkeypatch)
    result = {"ok": True, "blocked": True, "symbol": "600519", "date": "2026-11-07",
              "violations": ["出现买卖/诱导措辞: 买入"],
              "blocked_payload": compliance.blocked_payload("600519", "2026-11-07",
                                                            ["出现买卖/诱导措辞: 买入"])}
    assert feishu.push_prediction(result, settings=_settings(feishu_webhook_url=HOOK)) is None
    text = _text(calls[0]["payload"])
    assert "已拦截" in text and "偏涨" not in text


def test_push_violations_without_block_stays_neutral(monkeypatch):
    """compliance_block=False(应急开关): 终端仍渲染, 外部通道只推中性提示."""
    calls = _capture(monkeypatch)
    result = {"ok": True, "blocked": False, "symbol": "600519", "date": "2026-11-07",
              "violations": ["免责声明缺失或不完整"], "report": _report()}
    assert feishu.push_prediction(result, settings=_settings(feishu_webhook_url=HOOK)) is None
    text = _text(calls[0]["payload"])
    assert "已拦截" in text and "偏涨" not in text and "综合研判" not in text


def test_cli_notify_helper_prints_and_never_raises(monkeypatch):
    """CLI 薄封装: 未配置时只打印提示(不触网、不抛异常, 退出码仍由 predict 决定)."""
    monkeypatch.setattr(feishu, "get_settings", lambda: _settings())

    def fake_post(url, payload, timeout):
        raise AssertionError("未配置 webhook 时不得触网")

    monkeypatch.setattr(feishu, "_post", fake_post)
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    result = {"ok": True, "blocked": False, "violations": [], "report": _report()}
    cli._notify_feishu(result, "600519", console)
    assert "FEISHU_WEBHOOK_URL" in buf.getvalue()


def test_predict_help_registers_notify_flag():
    result = subprocess.run([sys.executable, "-m", "stock_forecast", "predict", "--help"],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "--notify" in result.stdout


def test_settings_expose_feishu_fields():
    s = get_settings()
    assert isinstance(s.feishu_webhook_url, str)
    assert isinstance(s.feishu_webhook_secret, str)
    assert s.feishu_timeout > 0
    assert DISCLAIMER  # 卡片兜底免责声明来自 config 单一来源
