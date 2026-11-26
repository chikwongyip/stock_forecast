"""日内节奏参考 (Phase 8 转向方案 b): 分 slot 历史条件统计, 纯描述性零预测宣称.

8.3 实证判决(docs/experiments.md): 30 分钟 slot 方向相对已知信息**条件独立**
(持续率 0.501±0.01, 14.5 万样本, 7 年逐年稳定) —— 方向预测 No-Go。本模块据此
只输出历史统计, 不做任何方向预测:
- 每 slot |收益| 分位带(P25/P50/P75): 波动存在聚集, 幅度有节奏参考价值;
- 每 slot 历史 涨/平/跌 占比: 边际分布披露(附样本数), 展示端必须带
  "历史统计 ≠ 预测"口径说明;
- 条件节奏轮廓: 按日频方向(涨/平/跌日)分组的日内平均累计路径
  (与 scenarios.py 同一哲学: 历史条件均值, 示意而非承诺)。

防前视/保守口径(与 scenarios.py 同契约): 只用交易日 **< as_of(信息时点日 D)**
的分钟 bar(D 当日整段剔除, 盘中运行时该日未收盘、收盘后运行保持历史口径一致);
`test_rhythm.py` 有硬断言: 追加 D 及之后的未来行, 输出必须一字不变。
数据不足(< min_days 个交易日)返回 None, 展示端降级隐藏。
"""

from __future__ import annotations

import pandas as pd

# slot 收益的帧内闭环锚定口径收敛在 path_build.slot_returns 一处, 不另做第二份实现
from stock_forecast.features import path_build
from stock_forecast.features.labeling import pct_to_label

MIN_DAYS = 60  # 低于该交易日数统计不稳, 返回 None

SLOT_TIMES = ("09:30-10:00", "10:00-10:30", "10:30-11:00", "11:00-11:30",
              "13:00-13:30", "13:30-14:00", "14:00-14:30", "14:30-15:00")

NOTE = ("历史统计仅作节奏参考, 不构成预测: slot 方向已实证条件独立(抛硬币水平, "
        "详见 docs/experiments.md Phase 8.3); 占比差异属边际分布与样本窗口现象, "
        "请勿解读为操作依据")


def rhythm_stats(
    m30: pd.DataFrame | None,
    as_of: str | None = None,
    path_threshold: float = 0.0015,
    day_threshold: float = 0.005,
    lookback: int = 250,
    min_days: int = MIN_DAYS,
) -> dict | None:
    """30分钟缓存帧 -> 节奏统计 dict; 源缺失/样本不足返回 None(展示端隐藏).

    as_of = 信息时点日 D(只用 < D 的交易日); path_threshold 定 slot 涨/平/跌,
    day_threshold 定条件轮廓的涨/平/跌日分组。
    """
    if m30 is None or len(m30) == 0 or "date" not in m30.columns:
        return None
    hist = m30
    if as_of is not None:
        hist = hist[pd.to_datetime(hist["date"]) < pd.Timestamp(as_of)]
    days = pd.DatetimeIndex(sorted(pd.to_datetime(hist["date"]).unique()))
    if len(days) < min_days:
        return None
    # 多取 1 天供首行 slot1 锚定(帧内闭环), 统计窗仍为最近 lookback 天
    win_days = days[-(lookback + 1):]
    hist = hist[hist["date"].isin(set(win_days))]
    ret = path_build.slot_returns(hist)
    stat_days = set(win_days[-lookback:])
    ret = ret.loc[ret.index.isin(stat_days)]
    if len(ret) < min_days:
        return None

    slots = []
    for k in path_build.SLOTS:
        r = ret[k].dropna()
        if len(r) == 0:
            continue
        a = r.abs()
        labs = r.apply(lambda x: pct_to_label(x, path_threshold))
        slots.append({
            "slot": k, "time": SLOT_TIMES[k - 1], "n_days": int(len(r)),
            "abs_p25": round(float(a.quantile(0.25)), 4),
            "abs_p50": round(float(a.quantile(0.50)), 4),
            "abs_p75": round(float(a.quantile(0.75)), 4),
            "up_share": round(float((labs == 1).mean()), 3),
            "flat_share": round(float((labs == 0).mean()), 3),
            "down_share": round(float((labs == -1).mean()), 3),
        })

    # 条件节奏轮廓: 日内累计路径(相对昨收)按当日日频方向分组取均值。
    # 含 NaN 的行(如首日 slot1 无锚)整行剔除后再 cumprod —— pandas cumprod
    # 默认 skipna 会把缺锚行"跳过续乘", 产生失真的当日路径混入分组。
    ret_valid = ret[ret.notna().all(axis=1)]
    cum = (1 + ret_valid).cumprod(axis=1) - 1
    day_ret = cum[path_build.SLOTS[-1]]
    day_cls = day_ret.apply(
        lambda x: pct_to_label(x, day_threshold) if pd.notna(x) else float("nan"))
    profiles: dict[str, dict] = {}
    for lab, name in ((1, "up_day"), (0, "flat_day"), (-1, "down_day")):
        sub = cum[day_cls == lab]
        if len(sub) >= 5:  # 组内样本过少不展示(统计无意义)
            profiles[name] = {
                "n_days": int(len(sub)),
                "avg_path": [round(float(v), 4) for v in sub.mean()],
            }

    return {
        "as_of": as_of,
        "lookback_days": int(len(ret)),
        "slots": slots,
        "profiles": profiles or None,
        "note": NOTE,
    }
