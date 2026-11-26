"""飞书自定义机器人推送 (L7 输出通道): `predict --notify` 把预测卡片推到群.

设计约束(对齐项目不变量):
- **报告单一数据源(不变量 8)**: `build_card(report)` 只消费 `pipeline.predict_once`
  返回的 result["report"](= `render.build_report_dict` 的产物), 卡片是该 dict 的
  又一种渲染, 与 rich 终端报告 / `--json` / Web 并列, 不另建第二份报告结构。
- **合规同口径且更保守(不变量 6)**: 每张卡片都带免责声明; 合规阻断、或
  `compliance_block=False`(应急开关)下仍有违规时, 外部通道只推**中性拦截提示**
  (不含方向/置信度/研判) —— 群消息可能被转发, 口径比终端更收紧。
- **优雅降级不 crash(不变量 5)**: webhook 未配置 → 静默跳过; 网络失败/超时/
  HTTP 非 200/飞书 code != 0 → 返回中文原因由 CLI 黄色打印, **不改变 predict 退出码**。
- 只用标准库(urllib/hmac/hashlib/base64), 不新增依赖; 超时 `settings.feishu_timeout`。

机器人侧配置: 群设置 → 添加机器人 → 自定义机器人 → Webhook 地址填 .env 的
FEISHU_WEBHOOK_URL; 开启"签名校验"再填 FEISHU_WEBHOOK_SECRET(缺密钥报 code=19022);
开启"自定义关键词"时关键词须能命中标题(标题恒含"走势预测", 填"预测"即可)。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import urllib.request

from stock_forecast.config import DISCLAIMER, get_settings
from stock_forecast.fusion.combine import DIRECTION_DOWN, DIRECTION_UP
from stock_forecast.output.scenarios import format_scenario_lines

# 卡片标题栏配色(飞书 header template): 按方向着色, 停牌/拦截为灰
_HEADER_TEMPLATE = {DIRECTION_UP: "green", DIRECTION_DOWN: "red"}
_NEUTRAL_TEMPLATE = "orange"   # 震荡/观望等未知方向
_BLOCKED_TEMPLATE = "grey"     # 合规拦截 / 执行失败 / 不适用(停牌)

_MAX_NARRATIVE = 1200          # 研判文本上限(超出截断, 避免卡片过长被飞书拒收)
_MAX_ITEMS = 3                 # 有利/不利因素条数上限(sentiment 侧本就限 3 条)


# ---------- 卡片构造(纯函数, 可离线单测) ----------

def _md(content: str) -> dict:
    return {"tag": "div", "text": {"tag": "lark_md", "content": content}}


def _note(content: str) -> dict:
    return {"tag": "note", "elements": [{"tag": "plain_text", "content": content}]}


def _hr() -> dict:
    return {"tag": "hr"}


def _clip(text: str, limit: int = _MAX_NARRATIVE) -> str:
    text = str(text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _pct(v, nd: int = 1) -> str:
    try:
        return f"{float(v):.{nd}%}"
    except (TypeError, ValueError):
        return "-"


def _signed(v) -> str:
    try:
        return f"{float(v):+.3f}"
    except (TypeError, ValueError):
        return "-"


def _card(title: str, template: str, elements: list[dict]) -> dict:
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {"template": template, "title": {"tag": "plain_text", "content": title}},
            "elements": elements,
        },
    }


def build_card(report: dict) -> dict:
    """report dict → 飞书交互卡片(预测成功路径)."""
    report = report or {}
    symbol = str(report.get("symbol", "-"))
    direction = str(report.get("direction", "-"))
    confidence = str(report.get("confidence", "-"))
    applicability = str(report.get("applicability", "适用"))

    if applicability == "不适用":
        template = _BLOCKED_TEMPLATE
    else:
        template = _HEADER_TEMPLATE.get(direction, _NEUTRAL_TEMPLATE)
    title = f"{symbol} 走势预测 · {direction}(置信度 {confidence})"
    if applicability != "适用":
        title += f" [{applicability}]"

    return _card(title, template, _elements(report))


def _elements(report: dict) -> list[dict]:
    p = report.get("probs") or {}
    sig = report.get("signals") or {}
    out = [
        _md(f"**数据截至** {report.get('date', '-')} 收盘 · "
            f"**预测目标** {report.get('target', '下一交易日')}"),
    ]

    line = (f"**涨/平/跌概率** {_pct(p.get('p_up'))} / {_pct(p.get('p_flat'))} / "
            f"{_pct(p.get('p_down'))}\n**融合信号** {_signed(sig.get('final'))}")
    if report.get("llm_available"):
        line += f" (技术面 {_signed(sig.get('ml'))} · 舆情面 {_signed(sig.get('llm'))})"
    else:
        line += " (舆情面不可用, 权重已归技术面)"
    out.append(_md(line))

    regime = report.get("regime")
    if regime:
        state = regime.get("regime") if regime.get("available") else "未识别"
        out.append(_md(f"**市场状态(T-1口径)** {state} @ {regime.get('as_of') or '-'}"
                       f" — {regime.get('reason', '')}"))

    if str(report.get("applicability", "适用")) != "适用":
        out.append(_md(f"**⚠ 交易状态降级** {report.get('applicability', '-')}"
                       f" — 交易状态: {report.get('trading_status', '-')}"))

    scenarios = report.get("scenarios")
    if scenarios:
        lines = format_scenario_lines(scenarios)
        if lines:
            body = "\n".join(x for x in lines[:2] if x)
            note = lines[2] if len(lines) > 2 else ""
            out.append(_md(f"**预测分布区间**(情景示意, 回看 "
                           f"{scenarios.get('lookback_days', '-')} 日)\n{body}"))
            if note:
                out.append(_note(str(note)))

    # 日内节奏参考(Phase 8 转向方案 b): 逐 slot 历史波幅带 + 涨/平/跌占比,
    # 纯描述统计非预测。与终端报告同口径(rhythm 为 None/无 slots 时整段隐藏);
    # note 是口径说明, 已在 pipeline 侧随 compliance.validate 扫过措辞黑名单。
    # 每行"波幅 | 占比"两段, 列含义在段首统一说明 —— 手机窄屏下逐行重复列名会折行。
    rhythm = report.get("rhythm")
    if rhythm and rhythm.get("slots"):
        rows = [
            f"{s.get('slot', '-')} {s.get('time', '')}  "
            f"{_pct(s.get('abs_p25'), 2)}~{_pct(s.get('abs_p75'), 2)}"
            f"({_pct(s.get('abs_p50'), 2)}) | "
            f"{_pct(s.get('up_share'), 0)}/{_pct(s.get('flat_share'), 0)}"
            f"/{_pct(s.get('down_share'), 0)}"
            for s in rhythm["slots"]
        ]
        out.append(_md(
            f"**日内节奏参考 · 各时段波幅与历史涨/平/跌占比**"
            f"(近 {rhythm.get('lookback_days', '-')} 个交易日统计)\n"
            f"波幅 = P25~P75(中位); 占比 = 该时段历史 涨/平/跌\n"
            + "\n".join(rows)))
        if rhythm.get("note"):
            out.append(_note(str(rhythm["note"])))

    if report.get("llm_available"):
        for key, label in (("key_positive", "有利因素"), ("key_negative", "不利因素")):
            items = [str(x) for x in (report.get(key) or [])][:_MAX_ITEMS]
            if items:
                out.append(_md(f"**{label}**\n" + "\n".join(f"- {x}" for x in items)))
        scored_at = (report.get("llm_scores") or {}).get("scored_at")
        if scored_at:
            out.append(_note(f"舆情打分时点: {scored_at}"))

    narrative = _clip(report.get("narrative", ""))
    if narrative:
        out.append(_md(f"**综合研判**\n{narrative}"))

    summary = report.get("track_summary")
    if summary:
        sym = summary.get("symbol") or {}
        pool = summary.get("pool") or {}
        parts = []
        if sym:
            parts.append(f"该股方向准确率 {_pct(sym.get('direction_accuracy'))}"
                         f"(样本 {sym.get('n', 0)})")
        if pool:
            parts.append(f"全票池滚动20日 {_pct(pool.get('rolling20_direction_accuracy'))}")
        if parts:
            out.append(_md(f"**历史实盘准确率**(截至 {summary.get('as_of') or '-'}) "
                           + " · ".join(parts)))

    warnings = [str(w) for w in (report.get("warnings") or [])]
    if warnings:
        out.append(_md("\n".join(f"⚠ {w}" for w in warnings)))

    out.append(_hr())
    out.append(_note(str(report.get("disclaimer") or DISCLAIMER)))
    return out


def build_blocked_card(payload: dict) -> dict:
    """合规拦截时的中性卡片: 不含方向/置信度/研判(外部通道口径)."""
    payload = payload or {}
    symbol = str(payload.get("symbol", "-"))
    reason = str(payload.get("reason", "合规校验未通过, 已阻断本次输出"))
    elements = [_md(f"**{reason}**\n数据截至 {payload.get('date', '-')} 收盘。"
                    f"本次不输出任何方向研判, 违规详情见 data/compliance_log.jsonl。")]
    elements.append(_hr())
    elements.append(_note(str(payload.get("disclaimer") or DISCLAIMER)))
    return _card(f"{symbol} 走势预测 · 已拦截", _BLOCKED_TEMPLATE, elements)


def build_error_card(symbol: str, error: str, notices: list[str] | None = None) -> dict:
    """predict 执行失败时的中性卡片(cron 无人值守也能看到失败原因)."""
    elements = [_md(f"**执行失败** {_clip(str(error), 500)}")]
    if notices:
        elements.append(_note("\n".join(str(n) for n in notices[:5])))
    elements.append(_hr())
    elements.append(_note(DISCLAIMER))
    return _card(f"{symbol} 走势预测 · 执行失败", _BLOCKED_TEMPLATE, elements)


# ---------- 传输层(网络出口, 单测中 monkeypatch `_post`) ----------

def _sign(secret: str, timestamp: int) -> str:
    """飞书签名校验: HMAC-SHA256(key=f"{ts}\\n{secret}", msg=空) → base64."""
    digest = hmac.new(f"{timestamp}\n{secret}".encode("utf-8"),
                      digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def _post(url: str, payload: dict, timeout: float) -> tuple[int, str]:
    """POST JSON, 返回 (HTTP 状态码, 响应体文本). 异常交由 send 统一降级."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json; charset=utf-8",
                 "User-Agent": "stock-forecast/0.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


def _feishu_code(text: str) -> tuple[int, str]:
    """解析飞书响应码: 新版 {"code":0,"msg":"success"} / 旧版 {"StatusCode":0,...}."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return -1, ""
    if not isinstance(obj, dict):
        return -1, ""
    code = obj.get("code", obj.get("StatusCode", 0))
    msg = str(obj.get("msg") or obj.get("StatusMessage") or "")
    try:
        return int(code), msg
    except (TypeError, ValueError):
        return -1, msg


def configured(settings=None) -> bool:
    """是否已配置飞书 webhook(未配置 = 功能关闭, 静默跳过)."""
    settings = settings or get_settings()
    return bool((settings.feishu_webhook_url or "").strip())


def send(card: dict, settings=None) -> str | None:
    """推送卡片; 成功返回 None, 未配置/失败返回中文原因(**永不抛异常**)."""
    settings = settings or get_settings()
    url = (settings.feishu_webhook_url or "").strip()
    if not url:
        return "未配置 FEISHU_WEBHOOK_URL, 已跳过飞书推送"

    payload = dict(card)
    secret = (settings.feishu_webhook_secret or "").strip()
    if secret:  # 机器人开启"签名校验"时必带 timestamp+sign
        ts = int(time.time())
        payload["timestamp"] = str(ts)
        payload["sign"] = _sign(secret, ts)

    try:
        status, text = _post(url, payload, float(settings.feishu_timeout))
    except Exception as e:  # 网络/DNS/超时/证书: 降级为提示, 不影响预测退出码
        return f"飞书推送失败({type(e).__name__}): {str(e)[:200]}"

    if status != 200:
        return f"飞书推送失败(HTTP {status}): {text[:200]}"
    code, msg = _feishu_code(text)
    if code != 0:
        hint = _CODE_HINTS.get(code)
        detail = f"{msg or text[:200]}"
        return f"飞书机器人拒绝(code={code}): {detail}" + (f" — {hint}" if hint else "")
    return None


# 常见拒绝码的处置提示(排障用, 未收录的码只回传飞书 msg)
_CODE_HINTS = {
    19001: "webhook token 无效, 检查 FEISHU_WEBHOOK_URL 是否完整复制",
    19021: "请求体非法, 检查卡片 JSON",
    19022: "签名校验失败, 请填 FEISHU_WEBHOOK_SECRET",
    19023: "签名校验失败, 请填 FEISHU_WEBHOOK_SECRET",
    19024: "自定义关键词未命中, 机器人关键词需能命中卡片标题(如'预测')",
    19025: "IP 白名单拦截, 请把运行机出口 IP 加入机器人白名单",
    19026: "机器人已被移除或禁用",
    11232: "触发限频(5 条/秒、100 条/分钟), 稍后重试",
}


def push_prediction(result: dict, symbol: str = "", settings=None) -> str | None:
    """把 `pipeline.predict_once` 的结果推到飞书群; 成功返回 None, 否则返回中文提示.

    result 契约见 pipeline 模块文档。分派:
    - ok=False(无模型/K线不可用/特征缺失) → 执行失败卡片(cron 无人值守可见原因);
    - blocked=True, 或 compliance_block=False 但仍有违规 → 中性拦截卡片, 不推研判;
    - 正常 → 研判卡片(消费 result["report"], 与终端/JSON 同一数据源)。
    """
    settings = settings or get_settings()
    if not configured(settings):
        return "未配置 FEISHU_WEBHOOK_URL, 已跳过飞书推送"

    sym = symbol or str(result.get("symbol") or "-")
    if not result.get("ok"):
        card = build_error_card(sym, str(result.get("error") or "预测失败"),
                                result.get("notices") or [])
    elif result.get("blocked"):
        card = build_blocked_card(result.get("blocked_payload") or {"symbol": sym})
    elif result.get("violations"):
        # compliance_block=False(应急开关): 终端仍渲染, 外部通道只推中性提示
        card = build_blocked_card({
            "symbol": sym, "date": result.get("date", "-"),
            "reason": "合规校验发现问题(compliance_block=False 未阻断), 已跳过研判推送",
            "disclaimer": DISCLAIMER,
        })
    else:
        card = build_card(result.get("report") or {"symbol": sym})
    return send(card, settings)
