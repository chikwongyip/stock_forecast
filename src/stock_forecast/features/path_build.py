"""日内路径数据集构建 (Phase 8.2): 长表样本 = (票, 目标日 D, slot k), k ∈ 1..8.

时点契约(与日频不变量 9 同构, 见 docs/intraday_design.md §1.2/§七):
- 对目标日 D 的预测在盘前发出, 信息时点 = D−1(前一交易日);
- 日频上下文(A 组) = `build._aligned_features` **未 shift** 帧的 D−1 行
  (latest_feature_row 同语义)。该行天然含"盘前可得"的隔夜外盘信息:
  sources.global_features 行 T 语义 = 美股 T 场次收盘(北京 T+1 凌晨),
  故 D−1 行恰为 D 日盘前 08:00 可得的全部日频信息, 无需另建平前组;
- 日内形态(B 组) = 分钟帧 ≤ D−1 bar 计算的形态(行 D−1), 源缺失 -> 全 NaN 列;
- 特征**不在本模块内做任何 shift**: 时点语义由"选取 info 日(D−1)行"实现,
  与日频线"build 统一 shift(1) 一次"是同一机制的两种写法(硬断言覆盖);
- 标签 y[(D,k)] = slot 收益 close_k/close_{k−1} − 1 的三分类方向, 其中
  close_0 = **同一分钟帧**前一交易日 slot8 收盘(帧内闭环锚定; 8.1 实测跨供应商
  qfq 偏差最大 0.56%, 相对 path_label_threshold 不可接受, 严禁用日频缓存做锚)。

LLM 盘前舆情分不进特征矩阵(历史无打分可回填, 训练/预测口径会撕裂),
与日频线一致走融合层(s_llm)。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from stock_forecast.config import get_settings
from stock_forecast.data import collector
from stock_forecast.features import build, labeling

console = Console()

SLOTS = tuple(range(1, 9))  # A股 8 根 30 分钟 bar

# B 组(日内形态)固定列集合: 分钟源缺失时全 NaN 输出, 保证票池 concat 稳定。
# ip_ret1 = 昨日开盘跳空(含隔夜), ip_ret8 = 昨日尾盘段; 二者兼任 8.3 基线 B1
# (昨日同 slot 方向重复)的数据来源, 不另立 ip_gap1/ip_tail 重复列。
B_COLS = (
    [f"ip_ret{k}" for k in SLOTS]
    + ["ip_morning", "ip_afternoon", "ip_ivol", "ip_range_pos", "ip_tail_vol"]
    + [f"s5_ret{k}" for k in SLOTS]
    + ["s5_ivol"]
)


def slot_returns(m30: pd.DataFrame) -> pd.DataFrame:
    """分钟帧 -> 日 × slot 收益帧(行 d, 列 k = 当日第 k 段收益).

    ret1 锚定**同帧**前一交易日 slot8 收盘(帧内闭环, 含隔夜跳空);
    ret2..8 = 当日相邻 bar close 环比。某日 bar 不全 -> 对应值 NaN。
    """
    closes = (m30.pivot(index="date", columns="slot", values="close")
              .reindex(columns=list(SLOTS)).sort_index())
    # 不用 pct_change(axis=1)(pandas 轴参数弃用中): 逐 slot 显式取前收
    ret = pd.DataFrame(index=closes.index, columns=list(SLOTS), dtype="float64")
    for i, k in enumerate(SLOTS):
        prev = closes[8].shift(1) if i == 0 else closes[k - 1]
        ret[k] = closes[k] / prev - 1
    return ret


def _intraday_shape(m30: pd.DataFrame | None) -> pd.DataFrame:
    """分钟帧 -> 日 × B_COLS 形态帧(行 d 的值只用 ≤ d 的 bar).

    消费侧按"info 日行"选取(目标日 D 取行 D−1), 本函数不做任何时间平移。
    """
    if m30 is None or len(m30) == 0:
        return pd.DataFrame(columns=list(B_COLS))
    ret = slot_returns(m30)
    closes = (m30.pivot(index="date", columns="slot", values="close")
              .reindex(columns=list(SLOTS)).sort_index())
    vols = (m30.pivot(index="date", columns="slot", values="volume")
            .reindex(columns=list(SLOTS)).sort_index())
    highs = m30.groupby("date")["high"].max()
    lows = m30.groupby("date")["low"].min()

    f = pd.DataFrame(index=ret.index)
    for k in SLOTS:
        f[f"ip_ret{k}"] = ret[k]                            # 昨日逐 slot 收益
    f["ip_morning"] = (1 + ret[[1, 2, 3, 4]]).prod(axis=1) - 1    # 昨日上午段累计
    f["ip_afternoon"] = (1 + ret[[5, 6, 7, 8]]).prod(axis=1) - 1  # 昨日下午段累计
    f["ip_ivol"] = ret.std(axis=1)                          # 昨日日内已实现波动
    rng = (highs - lows).replace(0, np.nan)
    f["ip_range_pos"] = (closes[8] - lows) / rng            # 昨收在日内区间位置
    vol_total = vols.sum(axis=1).replace(0, np.nan)
    f["ip_tail_vol"] = vols[8] / vol_total                  # 昨日尾盘量占比
    for k in SLOTS:
        f[f"s5_ret{k}"] = ret[k].rolling(5).mean()          # 近5日同 slot 均值(时段季节性)
    f["s5_ivol"] = f["ip_ivol"].rolling(5).mean()
    return f[list(B_COLS)]


def build_path_frame(
    kline: pd.DataFrame,
    index: pd.DataFrame,
    fund_flow: pd.DataFrame | None,
    extras: dict[str, pd.DataFrame | None] | None,
    m30: pd.DataFrame | None,
    threshold: float,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """纯函数: 原始帧 -> 长表 (X, y, optional_cols).

    X.index = 目标日 D(每日 8 行重复), 列 = A 组(日频未 shift 帧 D−1 行)
    + B 组(日内形态 D−1 行) + slot + dow; y = 各 slot 方向标签(帧内闭环锚定)。
    optional_cols = 日频 optional(资金流+扩展源) + B 组全部(暖机期 NaN 保留)。
    """
    kline = kline.reset_index(drop=True)
    f, opt_daily = build._aligned_features(kline, index, fund_flow, extras)
    f.index = pd.to_datetime(kline["date"]).values

    def _empty() -> tuple[pd.DataFrame, pd.Series, list[str]]:
        cols = list(f.columns) + list(B_COLS) + ["slot", "dow", "target_ret"]
        return (pd.DataFrame(columns=cols), pd.Series(dtype=float),
                list(opt_daily) + list(B_COLS) + ["target_ret"])

    if m30 is None or len(m30) == 0:
        return _empty()
    ret = slot_returns(m30)
    shape = _intraday_shape(m30)
    days = ret.index  # 分钟帧交易日网格
    if len(days) < 2:
        return _empty()

    tgt = pd.DatetimeIndex(days[1:])   # 目标日 D(首日无锚, 不作目标)
    info = pd.DatetimeIndex(days[:-1])  # 信息时点日 D−1
    a_rows = f.reindex(info)
    a_rows.index = tgt
    b_rows = shape.reindex(info)
    b_rows.index = tgt

    n = len(tgt)
    idx_long = pd.DatetimeIndex(np.repeat(np.asarray(tgt), 8))
    X = pd.concat([
        a_rows.reindex(idx_long),
        b_rows.reindex(idx_long),
    ], axis=1)
    X["slot"] = np.tile(np.arange(1, 9), n)
    X["dow"] = np.repeat(tgt.day_of_week.values, 8)

    ret_vals = ret.loc[tgt].to_numpy().ravel()  # 日主序 × slot 升序, 与 idx_long 对齐
    # 目标日原始 slot 收益(标签原料): **不是特征**, 训练侧必须从 feats 排除
    # (与 symbol 同口径); 8.3 转向方案 a 的波动幅度标签由此列构造。
    X["target_ret"] = ret_vals
    y = pd.Series(
        [labeling.pct_to_label(r, threshold) if pd.notna(r) else np.nan for r in ret_vals],
        index=idx_long, dtype=float,
    )
    return X, y, list(opt_daily) + list(B_COLS) + ["target_ret"]


def make_path_dataset(symbol: str, refresh: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """拉取(或读缓存)数据并构建该股路径长表 (X, y), 已 dropna 暖机期.

    核心列(日频非 optional)NaN 或标签 NaN 的行丢弃; B 组/扩展源 NaN 保留
    (LightGBM 原生处理)。30 分钟数据不可用视为致命(日内线无标签可依)。
    """
    settings = get_settings()
    data = collector.fetch_all(symbol, refresh=refresh)
    # A 组日频特征须覆盖分钟历史全程(~6.8 年): 用长历史缓存(klineL_/indexL_),
    # 日频线仍用其原有 365/730 天窗缓存, 两线互不影响
    kline = collector.fetch_kline_long(symbol, refresh=refresh)
    index = collector.fetch_index_long(refresh=refresh)
    ff = data["fund_flow"]
    m30 = data.get("kline30m")
    if kline is None or kline.empty:
        raise RuntimeError(f"{symbol} K线数据不可用, 请先 fetch")
    if m30 is None or len(m30) == 0:
        raise RuntimeError(f"{symbol} 30分钟数据不可用, 请先 fetch(日内线依赖)")
    X, y, optional = build_path_frame(
        kline, index, ff, build.make_extras(data), m30, settings.path_label_threshold
    )
    core_cols = [c for c in X.columns if c not in optional]
    mask = X[core_cols].notna().all(axis=1) & y.notna()
    return X[mask], y[mask]


def cmd_path_features(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        X, y = make_path_dataset(args.symbol)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        return 1
    if len(X) == 0:
        console.print("[red]路径数据集为空(分钟历史不足?)​[/red]")
        return 1

    table = Table(title=f"path-features {args.symbol} (阈值 ±{settings.path_label_threshold:.2%})")
    table.add_column("指标")
    table.add_column("值")
    n_days = X.index.nunique()
    table.add_row("长表 shape", f"{X.shape[0]} 行 × {X.shape[1]} 列 ({n_days} 个目标日 × 8 slot)")
    dist = y.value_counts(normalize=True).sort_index()
    for lab, ratio in dist.items():
        table.add_row(f"标签 {labeling.LABEL_NAMES.get(int(lab), lab)}", f"{ratio:.1%}")
    table.add_row("特征列数(A+B+slot/dow)", str(len(X.columns)))
    console.print(table)

    # 分 slot 标签分布(阈值标定的主要观察面: "平"占比目标 25%~35%)
    slot_tab = Table(title="分 slot 标签分布")
    slot_tab.add_column("slot")
    slot_tab.add_column("涨")
    slot_tab.add_column("平")
    slot_tab.add_column("跌")
    ct = pd.crosstab(X["slot"], y)
    for k in SLOTS:
        if k not in ct.index:
            continue
        row = ct.loc[k]
        total = row.sum()
        slot_tab.add_row(
            str(k),
            f"{row.get(1, 0) / total:.1%}",
            f"{row.get(0, 0) / total:.1%}",
            f"{row.get(-1, 0) / total:.1%}",
        )
    console.print(slot_tab)
    return 0
