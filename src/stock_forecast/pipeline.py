"""端到端预测编排 (Phase 6 / 6.3): CLI 与 Web 共用的唯一预测入口.

设计: 原 `cli.run_predict` 的编排逻辑抽到 `predict_once`(纯编排, 不做终端渲染),
CLI 与 Streamlit Web 消费**同一个** result["report"] dict —— "Web 与 CLI --json
输出一致"(6.3 验收)由构造保证, `tests/test_web_consistency.py` 做结构断言。

result 契约:
- {"ok": False, "error": 中文错误, "notices": [...]}      模型/K线/特征不可用;
- {"ok": True, "blocked": True, "violations", "blocked_payload"}  合规阻断(不写埋点);
- {"ok": True, "blocked": False, "report", "simple", "fused", "sentiment",
  "narrative", "regime_info", "scenarios", "track_summary", "record", ...}  正常
  (埋点已在 pipeline 内写入 data/predictions.csvl)。
notices = 过程中的降级提示(黄色), 展示端自行决定如何呈现。
"""

from __future__ import annotations

import json

# 扩展源特征组(前缀匹配), 用于"源缺失披露": 某组特征在预测信息时点全 NaN
# 时提示用户 ML 线对该维度不可见(资金流组不披露: T+1 覆盖波动属常态)。
_FEATURE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("板块动量", ("sec_", "excess_")),
    ("北向资金", ("north_",)),
    ("融资融券", ("margin_",)),
    ("龙虎榜", ("lhb_",)),
    ("股东增减持", ("holder_",)),
    ("解禁", ("unlock_",)),
    ("外盘", ("us_", "vix_")),
    ("宏观", ("macro_",)),
)


def _blind_feature_groups(X_latest, feats: list[str]) -> list[str]:
    """信息时点行上全 NaN 的扩展源特征组名(ML 线盲区)."""
    row = X_latest.iloc[0]
    out: list[str] = []
    for name, prefixes in _FEATURE_GROUPS:
        group = [c for c in feats if c.startswith(prefixes)]
        if group and bool(row.reindex(group).isna().all()):
            out.append(name)
    return out


def predict_once(
    symbol: str,
    use_llm: bool = True,
    settings=None,
    llm_skip_reason: str = "--no-llm: 已跳过 LLM 舆情线",
) -> dict:
    """fetch -> features -> ML 推理 -> LLM 舆情 -> 风控 -> 融合 -> 合规 -> report+埋点."""
    from datetime import datetime

    from stock_forecast.config import DATA_DIR, PREDICTIONS_LOG, get_settings
    from stock_forecast.data import collector
    from stock_forecast.features import build as fb
    from stock_forecast.features import regime
    from stock_forecast.fusion import combine
    from stock_forecast.llm import report as rpt
    from stock_forecast.llm.sentiment import analyze_sentiment
    from stock_forecast.model import registry
    from stock_forecast.monitor import track as track_mod
    from stock_forecast.output import render
    from stock_forecast.output import rhythm as rhythm_mod
    from stock_forecast.output import scenarios as scen
    from stock_forecast.output import simple as simple_mod
    from stock_forecast.risk import compliance
    from stock_forecast.risk import status as risk_status

    settings = settings or get_settings()
    notices: list[str] = []

    loaded = registry.load_predictor()
    if loaded is None:
        return {"ok": False, "notices": notices,
                "error": "未找到已训练模型. 请先运行: docker compose run --rm sf backtest --pool"}
    predictor, model_meta = loaded
    if model_meta.get("skipped_members"):
        notices.append(
            f"集成成员不可用, 已退化为 {predictor.name}: {model_meta['skipped_members']}"
        )

    data = collector.fetch_all(symbol)
    kline = data.get("kline")
    if kline is None or kline.empty:
        return {"ok": False, "notices": notices, "error": f"{symbol} K线数据不可用"}

    # 预测时点行 = 截至 K线最后行 D 收盘的特征(未 shift), 预测目标 = D 的下一交易日。
    # 旧版取 shift 后 X 的最后一行(= 截至 D-1 收盘), 收盘后运行等于"预测"D 日
    # 已实现的涨跌, 与用户"预测明天"的预期错位一天 —— 2026-10-29 修正(埋点 v5)。
    X_latest = fb.latest_feature_row(
        kline, data["index"], data["fund_flow"], extras=fb.make_extras(data),
    )
    feats = predictor.feature_names()
    missing = [c for c in feats if c not in X_latest.columns]
    if missing:
        return {"ok": False, "notices": notices, "error": f"特征缺失(缓存过旧?): {missing[:5]} ..."}
    blind = _blind_feature_groups(X_latest, feats)
    if blind:
        notices.append("扩展源特征缺失(该组全 NaN, ML 线对其不可见): " + "、".join(blind))
    probs = predictor.predict_proba(X_latest[feats]).iloc[0].to_dict()
    # 集成分歧度(4.5): 成员概率 TV 距离; 单模型运行时为 None(融合层不降档)
    disagreement = None
    if isinstance(predictor, registry.EnsembleModel):
        disagreement = float(predictor.disagreement(X_latest[feats]).iloc[0])

    sentiment = (
        {"available": False, "reasoning": llm_skip_reason}
        if not use_llm
        else analyze_sentiment(symbol)
    )

    # 市场状态(L4): 指数最后已收盘行 D = 目标日的 T-1, 与特征信息时点严格对齐
    regime_info = regime.regime_for_prediction(data.get("index"), settings)
    # 交易状态(L6 / 5.1): 停牌/涨跌停/ST; 简称缺失时 ST 检查自动跳过
    stock_name = collector.fetch_stock_name(symbol)
    trading_status = risk_status.assess_trading_status(
        symbol, kline, data.get("index"), stock_name, settings
    )

    # kline_tail 需覆盖最长极端场景窗口(量能分位 60 日 -> 取 70 行留余量)
    fused = combine.fuse(
        probs, sentiment, kline_tail=kline.tail(70), settings=settings,
        regime=regime_info["regime"] if regime_info["available"] else None,
        disagreement=disagreement,
        risk_status=trading_status,
    )

    # top5 特征归因: 口径 = LightGBM 成员 gain(集成的可解释性锚点; 缺失则留空)
    lgbm = (
        predictor if isinstance(predictor, registry.LGBMModel)
        else next((m for m in predictor.members if isinstance(m, registry.LGBMModel)), None)
    )
    if lgbm is not None:
        gains = lgbm.booster.feature_importance(importance_type="gain")
        top_names = [n for n, _ in sorted(zip(lgbm.feature_names(), gains),
                                          key=lambda t: -t[1])[:5]]
    else:
        top_names = []

    # date = 信息时点日 D(数据截至 D 收盘); 预测目标 = D 的下一交易日,
    # track(v5)按"D 之后第一根K线行"结算
    date_str = str(X_latest.index[-1].date())
    narrative = rpt.build_narrative(
        fused["direction"], fused["confidence"],
        rpt.ml_narrative(probs["p_up"], probs["p_flat"], probs["p_down"], top_names),
        rpt.llm_narrative(sentiment),
        fused["warnings"],
    )

    # L7 (6.1): 预测分布区间(情景示意) + track 历史实盘准确率摘要(均可 None 降级)
    scenarios = scen.scenario_quantiles(
        fused["probs"], kline, settings.label_threshold, settings.scenario_lookback
    )
    track_summary = track_mod.summary_view(symbol)

    # 日内节奏参考(Phase 8 转向方案 b): 分 slot 历史统计, 纯描述非预测;
    # 分钟缓存缺失/样本不足 -> None, 展示端自动隐藏
    rhythm = rhythm_mod.rhythm_stats(
        data.get("kline30m"), as_of=date_str,
        path_threshold=settings.path_label_threshold,
        day_threshold=settings.label_threshold,
        lookback=settings.rhythm_lookback,
    )

    # 合规校验(L6 / 5.2): render 之前的最后闸门
    llm_texts: list[str] = []
    if fused["llm_available"]:
        llm_texts = list(sentiment.get("key_positive", [])) + list(sentiment.get("key_negative", []))
        if sentiment.get("reasoning"):
            llm_texts.append(str(sentiment["reasoning"]))
    if rhythm:
        llm_texts.append(rhythm["note"])  # 节奏段口径说明同受措辞黑名单扫描
    violations = compliance.validate(fused, narrative=narrative, extra_texts=llm_texts)
    if violations:
        compliance.log_violations(symbol, date_str, violations)
        if settings.compliance_block:
            return {"ok": True, "blocked": True, "notices": notices, "violations": violations,
                    "symbol": symbol, "date": date_str,
                    "blocked_payload": compliance.blocked_payload(symbol, date_str, violations)}
        notices.append("合规校验发现问题(compliance_block=False, 未阻断): "
                       + "; ".join(violations))

    report = render.build_report_dict(
        symbol, date_str, fused, sentiment, narrative,
        regime_info=regime_info, scenarios=scenarios, track_summary=track_summary,
        rhythm=rhythm,
    )
    simple_payload = simple_mod.build_simple_payload(fused, symbol, date_str)

    # L8 埋点: 预测落盘, 供后续准确率追踪
    record = {
        "schema_version": track_mod.SCHEMA_VERSION,
        "ts": datetime.now().isoformat(timespec="seconds"),
        "symbol": symbol, "date": date_str,  # v5 起 = 信息时点日(目标日的前一交易日)
        "direction": fused["direction"], "confidence": fused["confidence"],
        **{k: v for k, v in fused["probs"].items()},
        "s_ml": fused["s_ml"], "s_llm": fused["s_llm"], "s_final": fused["s_final"],
        "llm_available": fused["llm_available"],
        # v2: 预测信息时点(T-1)的市场状态, 供 track 分状态结算
        "regime": regime_info["regime"] if regime_info["available"] else "未识别",
        "regime_as_of": regime_info["as_of"],
        # v3: 集成成员名与分歧度(单模型 disagreement=null)
        "model": predictor.name,
        "disagreement": fused["disagreement"],
        # v4: 交易状态与适用性(Phase 5)
        "trading_status": fused["trading_status"],
        "applicability": fused["applicability"],
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PREDICTIONS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"ok": True, "blocked": False, "notices": notices, "violations": [],
            "symbol": symbol, "date": date_str, "report": report,
            "simple": simple_payload, "fused": fused, "sentiment": sentiment,
            "narrative": narrative, "regime_info": regime_info, "scenarios": scenarios,
            "track_summary": track_summary, "rhythm": rhythm, "record": record,
            "predictor_name": predictor.name}


def report_json_text(result: dict) -> str:
    """CLI --json 的输出文本; Web 直接展示 result["report"] —— 同一 dict, 构造一致."""
    return json.dumps(result["report"], ensure_ascii=False, indent=2)
