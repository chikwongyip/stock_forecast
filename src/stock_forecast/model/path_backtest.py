"""日内路径模型回测与落盘 (Phase 8.3): 单 LightGBM + slot 特征(长表).

与日频 backtest 对称但口径独立(两线互不依赖):
- 数据集 = path_build 长表(票 × 目标日 × slot), walk-forward 按**目标日**切 fold
  (同日 8 slot 恒在同一侧, 复用 backtest.walk_forward_folds, 严禁随机分割);
- 对照组(同 fold 同口径, 全部可由特征列直接构造):
  B1 昨日同 slot 方向重复 = label(ip_ret{slot}, path_label_threshold)
  B2 昨日日频方向全天平铺 = label(ret1, label_threshold)
  B3 训练窗多数类
  (设计文档基线②"全天沿用日频预测方向"在此落地为"昨日日频方向平铺"——
  避免在路径回测内嵌套训练日频模型, 口径差异记录于 experiments.md);
- **采纳闸门**(设计文档 §五 8.3): 主指标(全 slot 合并、剔除真实"平"的方向
  准确率) ≥ 最强基线 + GATE_MARGIN 才落盘为现役模型, 否则拒绝落盘(退出码 1,
  --force 可强制); QUALITY_FLOOR_WARNING / 泄露报警(>70%)沿用日频口径。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from stock_forecast.config import MODELS_DIR, get_settings
from stock_forecast.features.path_build import SLOTS, make_path_dataset
from stock_forecast.model import metrics, train
from stock_forecast.model.backtest import (
    QUALITY_FLOOR_WARNING,
    pack_summary,
    walk_forward_folds,
)

console = Console()

GATE_MARGIN = 0.02  # 采纳闸门: 主指标须 >= 最强基线 + 2pp
PATH_MODEL_FILE = MODELS_DIR / "pool_path_model.txt"
PATH_META_FILE = MODELS_DIR / "pool_path_meta.json"

# 非特征列: symbol 为分组标识; target_ret 是**标签原料**, 入特征即泄露
NON_FEATURE_COLS = ("symbol", "target_ret")


def _feature_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in NON_FEATURE_COLS]


def build_path_pool_dataset(
    pool: list[str], refresh: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    """汇总票池路径样本; 单只失败不阻塞整体(与 backtest.build_pool_dataset 同构)."""
    Xs, ys = [], []
    for sym in pool:
        try:
            X, y = make_path_dataset(sym, refresh=refresh)
        except Exception as e:  # noqa: BLE001 - 单票数据失败不阻塞整体回测
            console.print(f"[yellow]{sym} 路径数据不可用, 跳过: {e}[/yellow]")
            continue
        Xs.append(X.assign(symbol=sym))
        ys.append(y)
    if not Xs:
        raise RuntimeError("票池内没有任何可用的路径数据")
    return pd.concat(Xs).sort_index(), pd.concat(ys).sort_index()


def _labels_from_ret(ret: np.ndarray, threshold: float) -> np.ndarray:
    """向量化三分类: |ret|<=thr -> 0; NaN 保持 NaN."""
    out = np.where(ret > threshold, 1.0, np.where(ret < -threshold, -1.0, 0.0))
    return np.where(np.isnan(ret), np.nan, out)


def _heads8_fold_preds(
    X: pd.DataFrame, y: pd.Series, feats: list[str],
    tr: np.ndarray, te: np.ndarray, seed: int,
) -> np.ndarray:
    """对照②: 8 头独立模型(每 slot 一个), 返回 te 行的预测(内部标签)."""
    slots = X["slot"].to_numpy()
    te_pos = np.where(te)[0]
    out = np.full(len(te_pos), np.nan)
    for k in SLOTS:
        tr_k = tr & (slots == k)
        te_k_idx = np.where(te & (slots == k))[0]
        if tr_k.sum() < 50 or len(te_k_idx) == 0:
            continue
        m = train.train_model(X[tr_k][feats], y[tr_k], seed)
        # te_k_idx 为整数位置索引: 必须走 .iloc(DataFrame[整数list] 是列选择)
        probs = train.predict_proba_df(m.booster_, X.iloc[te_k_idx][feats])
        labs = np.array([train.INV_LABEL_MAP[v] for v in probs.values.argmax(axis=1)])
        out[np.searchsorted(te_pos, te_k_idx)] = labs
    return out


def run_path_backtest(
    X: pd.DataFrame, y: pd.Series, train_ratio: float, test_window: int,
    seed: int = 42, heads8: bool = False,
) -> pd.DataFrame:
    """walk-forward 回测(按目标日切 fold), 返回逐样本明细(含基线与可选 8 头预测)."""
    settings = get_settings()
    dates = pd.DatetimeIndex(X.index)
    folds = walk_forward_folds(dates, train_ratio, test_window)
    if not folds:
        raise RuntimeError("样本时间跨度不足以构建回测分割")
    feats = _feature_cols(X)

    # 基线原料(随 fold 明细携带, 评估期统一计算)
    ip_cols = np.column_stack([X[f"ip_ret{k}"].to_numpy() for k in SLOTS])
    prev_slot_ret = ip_cols[np.arange(len(X)), X["slot"].to_numpy() - 1]
    prev_day_ret = X["ret1"].to_numpy()

    records = []
    for i, (tr_d, te_d) in enumerate(folds):
        tr = dates.isin(tr_d)
        te = dates.isin(te_d)
        model = train.train_model(X[tr][feats], y[tr], seed=seed)
        probs = train.predict_proba_df(model.booster_, X[te][feats])
        preds = np.array([train.INV_LABEL_MAP[v] for v in probs.values.argmax(axis=1)])
        fold_df = pd.DataFrame({
            "date": X.index[te],
            "symbol": X["symbol"].to_numpy()[te],
            "slot": X["slot"].to_numpy()[te],
            "fold": i,
            "p_down": probs["p_down"].values,
            "p_flat": probs["p_flat"].values,
            "p_up": probs["p_up"].values,
            "y_true": y.to_numpy()[te],
            "y_pred": preds,
            "prev_slot_ret": prev_slot_ret[te],
            "prev_day_ret": prev_day_ret[te],
            "b3": float(pd.Series(y[tr]).mode().iloc[0]),
        })
        if heads8:
            fold_df["y_pred_h8"] = _heads8_fold_preds(X, y, feats, tr, te, seed)
        records.append(fold_df)
        console.print(f"  fold {i + 1}/{len(folds)} 完成 "
                      f"(train {tr.sum()} 行 / test {te.sum()} 行)")
    detail = pd.concat(records, ignore_index=True)
    detail["b1"] = _labels_from_ret(
        detail["prev_slot_ret"].to_numpy(), settings.path_label_threshold)
    detail["b2"] = _labels_from_ret(
        detail["prev_day_ret"].to_numpy(), settings.label_threshold)
    return detail


def evaluate(detail: pd.DataFrame) -> dict:
    """主指标 + 分 slot + 基线对照 + 采纳闸门 + 路径质量(≥5/8 段正确占比)."""
    summary = metrics.summarize(detail)  # 整体/逐轮std/泄露报警, 与日频同口径
    per_slot = {
        int(k): metrics.direction_accuracy(g["y_true"], g["y_pred"])
        for k, g in detail.groupby("slot")
    }
    baselines = {}
    for name, label in (("b1", "昨日同slot重复"), ("b2", "昨日日频平铺"), ("b3", "训练窗多数类")):
        sub = detail[detail[name].notna()]
        baselines[name] = {
            "label": label,
            "direction_accuracy": metrics.direction_accuracy(sub["y_true"], sub[name]),
        }
    out = {
        "summary": summary,
        "per_slot_direction_accuracy": per_slot,
        "baselines": baselines,
    }
    if "y_pred_h8" in detail.columns:
        sub = detail[detail["y_pred_h8"].notna()]
        out["heads8_direction_accuracy"] = metrics.direction_accuracy(
            sub["y_true"], sub["y_pred_h8"])
    hit = (detail["y_pred"] == detail["y_true"]).groupby(
        [detail["date"], detail["symbol"]]).sum()
    out["path_day_hit_rate"] = float((hit >= 5).mean())  # 当日 ≥5/8 段正确
    bl_accs = [b["direction_accuracy"] for b in baselines.values()
               if pd.notna(b["direction_accuracy"])]
    best_bl = max(bl_accs) if bl_accs else float("nan")
    out["best_baseline"] = best_bl
    out["gate_passed"] = bool(
        pd.notna(summary["direction_accuracy"]) and pd.notna(best_bl)
        and summary["direction_accuracy"] >= best_bl + GATE_MARGIN
    )
    return out


# ---------------------------------------------------------------------------
# 转向方案 a (2026-11-07 决策): slot 波动幅度预测 —— |target_ret| 低/中/高三分类。
# 8.3 判决: 方向条件独立(0.501)不可测; 波动存在聚集, 幅度或可测。
# 口径:
# - 带标签编码 {低波=-1, 中波=0, 高波=+1}, 复用 train.LABEL_MAP(train.py 零改动);
# - **带界 = 每 fold 训练窗内 |target_ret| 的三分位数**(标签定义不看未来);
# - 基线 b1v = 昨日同 slot 波幅带重复(波动持续性), b3v = 训练窗多数带;
# - 主指标 = 三分类 band 准确率(无"剔平"口径); 闸门同 GATE_MARGIN;
# - 验证阶段: 只出报告**不落盘工件**(过闸门后再谈产品化)。
# ---------------------------------------------------------------------------


def _to_band(abs_ret: np.ndarray, lo: float, hi: float) -> np.ndarray:
    out = np.where(abs_ret > hi, 1.0, np.where(abs_ret <= lo, -1.0, 0.0))
    return np.where(np.isnan(abs_ret), np.nan, out)


def run_path_vol_backtest(
    X: pd.DataFrame, train_ratio: float, test_window: int, seed: int = 42,
) -> pd.DataFrame:
    """波动幅度 walk-forward 回测; 返回逐样本明细(band 真值/预测/基线)."""
    dates = pd.DatetimeIndex(X.index)
    folds = walk_forward_folds(dates, train_ratio, test_window)
    if not folds:
        raise RuntimeError("样本时间跨度不足以构建回测分割")
    feats = _feature_cols(X)
    tgt = pd.to_numeric(X["target_ret"], errors="coerce").to_numpy()
    ip_cols = np.column_stack([X[f"ip_ret{k}"].to_numpy() for k in SLOTS])
    prev_abs = np.abs(ip_cols[np.arange(len(X)), X["slot"].to_numpy() - 1])

    records = []
    for i, (tr_d, te_d) in enumerate(folds):
        # 全程用位置索引(索引含重复日期, 标签级 isin 会错配)
        tr_pos = np.where(dates.isin(tr_d) & np.isfinite(tgt))[0]
        te_pos = np.where(dates.isin(te_d) & np.isfinite(tgt))[0]
        if len(tr_pos) < 1000 or len(te_pos) == 0:
            continue
        tr_abs = np.abs(tgt[tr_pos])
        lo, hi = float(np.quantile(tr_abs, 1 / 3)), float(np.quantile(tr_abs, 2 / 3))
        y_band_tr = pd.Series(_to_band(tr_abs, lo, hi))
        model = train.train_model(X.iloc[tr_pos][feats], y_band_tr, seed=seed)
        probs = train.predict_proba_df(model.booster_, X.iloc[te_pos][feats])
        pred = np.array([train.INV_LABEL_MAP[v] for v in probs.values.argmax(axis=1)])
        records.append(pd.DataFrame({
            "date": X.index[te_pos],
            "symbol": X["symbol"].to_numpy()[te_pos],
            "slot": X["slot"].to_numpy()[te_pos],
            "fold": i,
            "p_low": probs["p_down"].values,   # 编码复用: down类=低波, up类=高波
            "p_mid": probs["p_flat"].values,
            "p_high": probs["p_up"].values,
            "y_true": _to_band(np.abs(tgt[te_pos]), lo, hi),
            "y_pred": pred.astype(float),
            "b1v": _to_band(prev_abs[te_pos], lo, hi),
            "b3v": float(y_band_tr.mode().iloc[0]),
        }))
        console.print(f"  fold {i + 1}/{len(folds)} 完成 (band [{lo:.4f}, {hi:.4f}])")
    return pd.concat(records, ignore_index=True)


def evaluate_vol(detail: pd.DataFrame) -> dict:
    ok = detail["y_true"].notna()
    d = detail[ok]
    acc = float((d["y_pred"] == d["y_true"]).mean())
    per_slot = {int(k): float((g["y_pred"] == g["y_true"]).mean())
                for k, g in d.groupby("slot")}
    baselines = {}
    for name, label in (("b1v", "昨日同slot波幅带重复"), ("b3v", "训练窗多数带")):
        sub = d[d[name].notna()]
        baselines[name] = {"label": label,
                           "accuracy": float((sub[name] == sub["y_true"]).mean())}
    recall = {str(int(b)): float((d.loc[d["y_true"] == b, "y_pred"] == b).mean())
              for b in (-1.0, 0.0, 1.0) if (d["y_true"] == b).any()}
    best = max(v["accuracy"] for v in baselines.values())
    return {
        "accuracy": acc, "per_slot_accuracy": per_slot, "per_band_recall": recall,
        "baselines": baselines, "best_baseline": best,
        "gate_passed": bool(acc >= best + GATE_MARGIN),
        "n_samples": int(len(d)),
        "fold_std": float(d.groupby("fold").apply(
            lambda g: (g["y_pred"] == g["y_true"]).mean(), include_groups=False).std()),
    }


def _print_vol_report(ev: dict) -> None:
    table = Table(title="波动幅度回测 (主指标 = band 三分类准确率, 带界按 fold 训练窗三分位)")
    table.add_column("指标")
    table.add_column("值")
    table.add_row("测试样本数", str(ev["n_samples"]))
    table.add_row("[bold]主指标(波幅模型)[/bold]", f"{ev['accuracy']:.1%}")
    for name, b in ev["baselines"].items():
        table.add_row(f"基线 {name}({b['label']})", f"{b['accuracy']:.1%}")
    table.add_row("低/中/高波召回", " / ".join(
        f"{ev['per_band_recall'].get(str(k), float('nan')):.0%}" for k in (-1, 0, 1)))
    table.add_row("逐轮准确率std", f"{ev['fold_std']:.1%}")
    console.print(table)
    slot_tab = Table(title="分 slot band 准确率")
    slot_tab.add_column("slot")
    for k in SLOTS:
        slot_tab.add_column(str(k))
    slot_tab.add_row("acc", *[f"{ev['per_slot_accuracy'].get(k, float('nan')):.1%}"
                              for k in SLOTS])
    console.print(slot_tab)
    verdict = ("[green]采纳闸门通过(主指标 ≥ 最强基线 + 2pp)[/green]" if ev["gate_passed"]
               else f"[red]采纳闸门未通过: 主指标 {ev['accuracy']:.1%} < "
                    f"最强基线 {ev['best_baseline']:.1%} + {GATE_MARGIN:.0%}[/red]")
    console.print(verdict)
    console.print("[dim]验证阶段不落盘工件; 过闸门后再谈产品化(8.4~8.7 对应改造).[/dim]")


def persist_path_final(model, Xn: pd.DataFrame, ev: dict) -> None:
    """落盘路径模型工件 + meta(特征清单/阈值/回测块, 与日频 pool_meta 同构)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(PATH_MODEL_FILE))
    meta = {
        "model": "lgbm_path",
        "schema_version": 1,
        "feature_names": list(Xn.columns),
        "path_label_threshold": get_settings().path_label_threshold,
        "slots": list(SLOTS),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_range": [str(Xn.index.min().date()), str(Xn.index.max().date())],
        "n_samples": int(len(Xn)),
        "backtest": {
            **pack_summary(ev["summary"]),
            "per_slot_direction_accuracy": ev["per_slot_direction_accuracy"],
            "baselines": {k: v["direction_accuracy"] for k, v in ev["baselines"].items()},
            "path_day_hit_rate": ev["path_day_hit_rate"],
            "gate_passed": ev["gate_passed"],
        },
    }
    PATH_META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=2))


def _print_path_report(ev: dict) -> None:
    s = ev["summary"]
    table = Table(title="路径回测结果 (主指标 = 全 slot 合并方向准确率, 剔除真实'平')")
    table.add_column("指标")
    table.add_column("值")
    table.add_row("测试样本数", str(s["n_samples"]))
    table.add_row("[bold]主指标(路径模型)[/bold]", f"{s['direction_accuracy']:.1%}")
    table.add_row("整体三分类准确率", f"{s['overall_accuracy']:.1%}")
    table.add_row("当日≥5/8段正确占比", f"{ev['path_day_hit_rate']:.1%}")
    if "heads8_direction_accuracy" in ev:
        table.add_row("对照: 8头独立模型", f"{ev['heads8_direction_accuracy']:.1%}")
    for name, b in ev["baselines"].items():
        acc = b["direction_accuracy"]
        table.add_row(f"基线 {name}({b['label']})", f"{acc:.1%}" if pd.notna(acc) else "-")
    if "per_fold_direction_accuracy" in s:
        table.add_row("逐轮方向准确率",
                      " ".join(f"{a:.0%}" for a in s["per_fold_direction_accuracy"]))
    table.add_row("逐轮准确率std", f"{s['fold_accuracy_std']:.1%}")
    console.print(table)

    slot_tab = Table(title="分 slot 方向准确率")
    slot_tab.add_column("slot")
    for k in SLOTS:
        slot_tab.add_column(str(k))
    slot_tab.add_row("acc", *[
        f"{ev['per_slot_direction_accuracy'].get(k, float('nan')):.1%}" for k in SLOTS
    ])
    console.print(slot_tab)

    if s["possible_leakage"]:
        console.print(
            "[bold red]⚠ 方向准确率 > 70%, 30分钟级噪声下几乎必然是泄露, "
            "请排查特征/标签对齐后再采信![/bold red]"
        )
    elif pd.notna(s["direction_accuracy"]) and s["direction_accuracy"] < QUALITY_FLOOR_WARNING:
        console.print(
            f"[red bold]⚠ 主指标 {s['direction_accuracy']:.1%} 低于质量下限 "
            f"{QUALITY_FLOOR_WARNING:.0%}, 模型可能无有效信号(常见原因: 票池过小/"
            "样本饥饿/特征无信息量).[/red bold]"
        )
    else:
        console.print(
            "[dim]参考: 日内 30 分钟方向准确率 40%~50% 即具择时参考价值"
            "(设计文档 §八); 本线价值在节奏刻画与不确定性量化, 不追求高准确率.[/dim]"
        )
    verdict = ("[green]采纳闸门通过(主指标 ≥ 最强基线 + 2pp)[/green]" if ev["gate_passed"]
               else f"[red]采纳闸门未通过: 主指标 {s['direction_accuracy']:.1%} < "
                    f"最强基线 {ev['best_baseline']:.1%} + {GATE_MARGIN:.0%}[/red]")
    console.print(verdict)


def cmd_path_backtest(args: argparse.Namespace) -> int:
    settings = get_settings()
    pool = [args.symbol] if args.symbol else settings.stock_pool
    try:
        X, y = build_path_pool_dataset(pool)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        return 1

    console.print(f"路径样本: {X.shape[0]} 行 × {X.shape[1]} 列 "
                  f"({X.index.nunique()} 个目标日 × 8 slot), "
                  f"时间 {X.index.min().date()} ~ {X.index.max().date()}")
    if args.symbol:
        console.print("[yellow]单票视图样本少, 结果仅作管道验证参考(闸门不适用).[/yellow]")

    # 转向方案 a: 波动幅度验证(只出报告不落盘)
    if getattr(args, "target", "direction") == "vol":
        detail = run_path_vol_backtest(X, settings.train_ratio, settings.test_window)
        ev = evaluate_vol(detail)
        _print_vol_report(ev)
        return 0 if ev["gate_passed"] else 1

    detail = run_path_backtest(
        X, y, settings.train_ratio, settings.test_window, heads8=args.heads8)
    ev = evaluate(detail)
    _print_path_report(ev)

    if not ev["gate_passed"] and not args.force:
        console.print("[red]未达采纳闸门, 不落盘为现役模型(--force 可强制落盘).[/red]")
        return 1

    feats = _feature_cols(X)
    model = train.train_model(X[feats], y)  # 全量重训最终模型(早停尾部20%, 时间有序)
    persist_path_final(model, X[feats], ev)
    top = train.top_features(model, 10)
    console.print("Top10 特征(gain): " + ", ".join(f"{k}={v:.0f}" for k, v in top.items()))
    console.print(f"[green]路径模型已保存: {PATH_MODEL_FILE.name} + {PATH_META_FILE.name} "
                  f"位于 {MODELS_DIR}[/green]")
    return 0
