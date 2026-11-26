#!/usr/bin/env python
"""Phase 8.3 诊断: 路径模型采纳闸门失败(主指标 24.7% << 最强基线 52.7%)的根因分析.

三组诊断(一次性工具, 结果人工整理进 docs/experiments.md):
  A. 逐年基线持续率: b1(昨日同slot方向)/b2(昨日日频方向)在**非平样本**上的
     命中率按年分桶 —— <50% = 反转市, >50% = 动量市; 若训练期(2020-2023)与
     测试期(2024-2026)符号翻转, 即"制度性反转"根因; 同时跑两个阈值
     (0.0015/0.0025)区分"微观结构噪声"与"真实反转"。
  B. 抽样 fold 重训: 每 fold 的测试准确率 + 预测分布(退化检查: 模型是否
     恒定输出某一类) + 训练窗内 in-sample 准确率(配对健全性: in-sample 也
     低 => 特征标签近乎无关联, 排除机械错位)。
  C. 分 slot 持续率: 反转强度是否随 slot 递增(对应准确率随 slot 递减)。

用法: python /app/scripts/diag_path.py
"""

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/app/src")

from stock_forecast.config import get_settings  # noqa: E402
from stock_forecast.model import metrics, train  # noqa: E402
from stock_forecast.model.backtest import walk_forward_folds  # noqa: E402
from stock_forecast.model.path_backtest import build_path_pool_dataset  # noqa: E402


def _emit(**kw) -> None:
    print(json.dumps(kw, ensure_ascii=False, default=str), flush=True)


def _labels(ret: np.ndarray, thr: float) -> np.ndarray:
    out = np.where(ret > thr, 1.0, np.where(ret < -thr, -1.0, 0.0))
    return np.where(np.isnan(ret), np.nan, out)


def diag_baselines_by_year(X: pd.DataFrame, y: pd.Series) -> None:
    """A+C: 逐年/分slot 的昨日方向持续率(非平样本命中率)."""
    settings = get_settings()
    ip_cols = np.column_stack([X[f"ip_ret{k}"].to_numpy() for k in range(1, 9)])
    prev_slot_ret = ip_cols[np.arange(len(X)), X["slot"].to_numpy() - 1]
    prev_day_ret = X["ret1"].to_numpy()
    year = pd.DatetimeIndex(X.index).year
    slot = X["slot"].to_numpy()

    for thr_tag, thr in (("path_thr", settings.path_label_threshold), ("wide_thr", 0.0025)):
        b1 = _labels(prev_slot_ret, thr)
        b2 = _labels(prev_day_ret, thr)
        yt = y.to_numpy()
        for name, b in (("b1", b1), ("b2", b2)):
            mask = (yt != 0) & ~np.isnan(b)
            df = pd.DataFrame({"year": year[mask], "hit": (b[mask] == yt[mask]).astype(float),
                               "slot": slot[mask]})
            by_year = df.groupby("year")["hit"].mean().round(3).to_dict()
            row = {"diag": "A_persistence", "thr": thr_tag, "baseline": name,
                   "by_year": by_year}
            if name == "b1":
                by_slot = df.groupby("slot")["hit"].mean().round(3).to_dict()
                row["by_slot_all_years"] = {str(k): v for k, v in by_slot.items()}
                # 训练期 vs 测试期(首 fold 边界 2023-11 前后近似按年切)
                row["train_years_2020_2023"] = round(
                    float(df[df["year"] <= 2023]["hit"].mean()), 3)
                row["test_years_2024_2026"] = round(
                    float(df[df["year"] >= 2024]["hit"].mean()), 3)
            _emit(**row)


def diag_sample_folds(X: pd.DataFrame, y: pd.Series) -> None:
    """B: 抽样 fold 重训(首/中/尾), 输出 acc + 预测分布 + in-sample acc."""
    settings = get_settings()
    dates = pd.DatetimeIndex(X.index)
    folds = walk_forward_folds(dates, settings.train_ratio, settings.test_window)
    feats = [c for c in X.columns if c != "symbol"]
    picks = sorted({0, len(folds) // 2, len(folds) - 1})
    for fi in picks:
        tr_d, te_d = folds[fi]
        tr = dates.isin(tr_d)
        te = dates.isin(te_d)
        model = train.train_model(X[tr][feats], y[tr])
        probs = train.predict_proba_df(model.booster_, X[te][feats])
        pred = np.array([train.INV_LABEL_MAP[v] for v in probs.values.argmax(axis=1)])
        yt = y.to_numpy()[te]
        acc = metrics.direction_accuracy(pd.Series(yt), pd.Series(pred))
        # in-sample(训练窗尾部 2 万个样本, 配对健全性检查)
        tr_idx = np.where(tr)[0][-20000:]
        probs_in = train.predict_proba_df(model.booster_, X.iloc[tr_idx][feats])
        pred_in = np.array([train.INV_LABEL_MAP[v] for v in probs_in.values.argmax(axis=1)])
        acc_in = metrics.direction_accuracy(
            pd.Series(y.to_numpy()[tr_idx]), pd.Series(pred_in))
        vc = pd.Series(pred).value_counts(normalize=True).round(3).to_dict()
        vc_true = pd.Series(yt).value_counts(normalize=True).round(3).to_dict()
        _emit(diag="B_fold", fold=fi,
              test_range=[str(te_d.min().date()), str(te_d.max().date())],
              test_direction_acc=round(float(acc), 3),
              insample_direction_acc=round(float(acc_in), 3),
              pred_dist={"down": vc.get(-1.0, 0), "flat": vc.get(0.0, 0),
                         "up": vc.get(1.0, 0)},
              true_dist={"down": vc_true.get(-1.0, 0), "flat": vc_true.get(0.0, 0),
                         "up": vc_true.get(1.0, 0)})


def diag_conditional(X: pd.DataFrame, y: pd.Series) -> None:
    """D: 条件持续率 —— 剔除"昨日同为平"的自动 miss 行后重算.

    此前 b1=34.9% 的解读陷阱: 昨日标签为平(~30%)时, 在非平真值上恒为 miss,
    会把 50% 的随机水平拉低到 ~35%。本诊断只统计 昨日有方向 ∧ 今日非平 的行:
    若命中率 ≈ 50% => slot 方向逐日条件独立(无可学信号), 而非"强反转"。
    """
    settings = get_settings()
    ip_cols = np.column_stack([X[f"ip_ret{k}"].to_numpy() for k in range(1, 9)])
    prev_slot_ret = ip_cols[np.arange(len(X)), X["slot"].to_numpy() - 1]
    b1 = _labels(prev_slot_ret, settings.path_label_threshold)
    b2 = _labels(X["ret1"].to_numpy(), settings.label_threshold)
    yt = y.to_numpy()
    slot = X["slot"].to_numpy()
    year = pd.DatetimeIndex(X.index).year

    m = (yt != 0) & (b1 != 0) & ~np.isnan(b1)
    df = pd.DataFrame({"year": year[m], "slot": slot[m], "hit": (b1[m] == yt[m]).astype(float)})
    _emit(diag="D_cond_b1", n=int(m.sum()),
          overall=round(float(df["hit"].mean()), 3),
          by_year={str(k): round(v, 3) for k, v in df.groupby("year")["hit"].mean().items()},
          by_slot={str(k): round(v, 3) for k, v in df.groupby("slot")["hit"].mean().items()})

    m2 = (yt != 0) & (b2 != 0) & ~np.isnan(b2)
    df2 = pd.DataFrame({"year": year[m2], "hit": (b2[m2] == yt[m2]).astype(float)})
    _emit(diag="D_cond_b2", n=int(m2.sum()),
          overall=round(float(df2["hit"].mean()), 3),
          by_year={str(k): round(v, 3) for k, v in df2.groupby("year")["hit"].mean().items()})

    # 真值结构: 各 slot 非平样本中"跌"占比(基线 b3 类策略的天花板)
    mm = yt != 0
    dfr = pd.DataFrame({"slot": slot[mm], "down": (yt[mm] == -1).astype(float),
                        "year": year[mm]})
    _emit(diag="D_true_down_share",
          by_slot={str(k): round(v, 3) for k, v in dfr.groupby("slot")["down"].mean().items()},
          recent_2024_2026=round(float(dfr[dfr["year"] >= 2024]["down"].mean()), 3))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    settings = get_settings()
    X, y = build_path_pool_dataset(settings.stock_pool)
    _emit(diag="dataset", rows=int(len(X)), days=int(X.index.nunique()),
          range=[str(X.index.min().date()), str(X.index.max().date())])
    if mode == "cond":
        diag_conditional(X, y)
    else:
        diag_baselines_by_year(X, y)
        diag_sample_folds(X, y)
    _emit(diag="done")


if __name__ == "__main__":
    main()
