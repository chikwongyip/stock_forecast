# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

A股日频走势预测 CLI(MVP, 按 `sys_design.md` 8 层方案裁剪): 技术面 LightGBM 三分类线 + DeepSeek 舆情打分线并行, 加权融合(0.7/0.3)输出。代码注释、文档、终端输出均为中文, 新代码保持一致。Python 固定 3.12(镜像 python:3.12-slim, `requires-python >=3.12,<3.13`)。全项目**有意使用 naive 本地时间**(`datetime.now()`, 容器 `TZ=Asia/Shanghai` 与 A 股交易日历一致), 不要改成 timezone-aware; ruff 规则集在 pyproject 显式锁 E4/E7/E9/F(防新版默认 DTZ/BLE/SIM/RUF 等漂移), 不要放宽 `select`, 也不要按新规则"修复"现有代码。全文"Phase N"编号出自 `develop_plan.md` 的阶段划分; 每批特征/联调的回测对比记录在 `docs/experiments.md`。

## 命令

全部在 Docker 中运行, 本机无需 Python。首次: `cp .env.example .env`(DEEPSEEK_API_KEY 可选, 缺失时 LLM 线自动降级), `docker compose build`。

compose 把 `./src`、`./tests`、`./data` 热挂载进容器, **改代码无需 rebuild**。

```bash
docker compose run --rm sf fetch 600519          # 拉数据写 parquet 缓存; --refresh 忽略缓存强制重拉
docker compose run --rm sf fetch --check 600519  # 数据源健康检查(纯本地, 不触网)
docker compose run --rm sf features 600519       # 特征矩阵与标签分布
docker compose run --rm sf backtest --pool       # walk-forward 回测 + 训练最终模型落盘(predict 的前置)
docker compose run --rm sf news 600519           # LLM 舆情线单独调试
docker compose run --rm sf regime                # 市场状态识别(牛/熊/震荡, L4 规则引擎); --json 机器可读
docker compose run --rm sf predict 600519        # 端到端(预测目标=信息时点日的下一交易日); --no-llm 纯技术面; --json 机器可读; --mode simple 新手模式(零术语); --notify 推飞书卡片(需 FEISHU_WEBHOOK_URL)
docker compose run --rm sf track                 # 结算预测埋点, 输出实盘准确率(度量闭环), 并落摘要缓存供 predict/Web 展示; --refresh 强制重拉K线, --json 机器可读
docker compose run --rm sf drift                 # 特征漂移 PSI 检查(告警落 data/alerts.csvl; 退出码 2 = alert 级); 可带 symbols 只查指定票, --window 近端窗口, --json
docker compose run --rm sf retrain --dry-run     # 重训演练(只回测对比不写工件); 去掉 --dry-run 才真正替换+归档; --force 跳过"不劣于"对比强制替换(仍归档), --tolerance 方向准确率容差
docker compose run --rm sf rollback              # 回滚到最近归档的模型代际(含漂移基线); --list 只列归档
docker compose run --rm sf feedback 600519 --rating wrong --note "方向判反"   # 用户反馈; 无参数/--list = 复盘统计
docker compose run --rm --entrypoint bash sf /app/scripts/daily.sh     # 每日例行(收盘后批量预测+结算; v5 起当晚预测在下一交易日收盘后才结算, 当晚结算的是更早记录)
docker compose run --rm --entrypoint bash sf /app/scripts/maintain.sh  # 运维例行(漂移检查 + 告警/月度触发重训, 建议周频)
bash scripts/cron_predict.sh 600183              # 宿主机侧 cron 封装(注意: 在宿主跑, 不在容器内), 预测+飞书推送; 已处理 cron 精简 PATH / 无 TTY(-T) / Docker 未启动三种情况
docker compose up -d web                         # Web 界面 v1 (Streamlit, http://localhost:8501, 只读)
```

测试(离线, 不依赖网络/LLM)。注意镜像 entrypoint 是 `python -m stock_forecast`, 不接受 `pytest` 作为子命令(README 中 `sf pytest -q` 的写法实际会报 invalid choice), 须覆盖 entrypoint:

```bash
docker compose run --rm --entrypoint pytest sf -q                              # 全量
docker compose run --rm --entrypoint pytest sf tests/test_labeling.py -q       # 单文件
docker compose run --rm --entrypoint pytest sf tests/test_labeling.py::test_no_lookahead_in_features -q  # 单测试
docker compose run --rm --entrypoint ruff sf check src tests                   # lint (line-length 100)
```

## 架构

数据流(括号内为对应模块):

```
akshare(data/akshare_client) → parquet 缓存(data/cache) → 采集编排(data/collector)
  → 特征工程(features/: indicators 技术指标 + sources 扩展源特征 → build 多表对齐+shift → labeling 三分类标签)
  → 技术面线(model/: train LightGBM + registry 注册表[LGBM+XGB 等权集成] + backtest walk-forward 多模型对比) ←─┐
  → 舆情线(llm/: news 采集清洗 + sentiment DeepSeek 结构化打分)  ←─┤ 两线并行
  → 市场状态(features/regime: 上证 MA 排列+波动率分位 → 牛/熊/震荡, L4) ─┤
  → 风控合规(risk/: status 交易状态[停牌/涨跌停/ST] + extreme 极端场景 + compliance 输出前校验, L6) ─┤
  → 融合+风控(fusion/combine, 含集成分歧度降档 + 交易状态降级) → 输出(output/: render 报告 + scenarios 情景区间 + simple 新手模式 + feishu 卡片推送[--notify], llm/report) → data/predictions.csvl 埋点
  → 度量闭环(monitor/track: 埋点结算 → 实盘准确率报表 + track_summary.json 摘要缓存)
  → 运维自动化(monitor/drift: 特征 PSI 漂移 → alerts.csvl; model/retrain: 不劣于现役才替换+代际归档/回滚; monitor/feedback: 用户反馈 → feedback.csvl)

predict 总编排在 `pipeline.py`(predict_once), CLI(cli.run_predict 只做渲染)与
Web(web/app.py, Streamlit, compose `web` 服务)共用同一入口与同一 report dict。
```

扩展数据源(Phase 2, 全部 optional): 行业板块、北向资金、市场级两融、龙虎榜、
股东增减持、解禁日历、外盘(纳指/标普/VIX)、宏观(PMI/CPI/M2, 公布滞后建模)。
采集在 `collector.py`(缓存策略分 is_fresh/saved_within 两类), 特征在 `features/sources.py`。

- `cli.py`: argparse 子命令, handler 延迟 import(避免启动加载重依赖); `run_predict` 只做渲染/退出码, 编排在 `pipeline.predict_once`。
- `pipeline.py`: predict 端到端编排(fetch → 预测时点行[`build.latest_feature_row`, 截至信息时点日收盘, 目标=下一交易日, 不变量 9] → 推理 → 舆情 → 风控 → 融合 → 合规 → report+埋点), 返回结构化 result(ok/error/notices/blocked/report/simple/...), CLI 与 Web 共用; 埋点在 pipeline 内写入(合规阻断时不写); notices 含扩展源缺失披露(某组特征全 NaN → ML 线对其不可见, 如板块动量/北向/宏观)。
- `web/app.py`: Streamlit Web v1(只读, 无账户体系); 纯函数(report_for_display/accuracy_curve/settle_all)与 UI 分离, `main()` 有 `__main__` 守卫(import 无副作用, 可离线单测); compose `web` 服务用 `entrypoint` 整体覆盖镜像的 CLI ENTRYPOINT, 端口 8501; 预测结果进 session_state(反馈按钮 rerun 不丢报告), 反馈区与 CLI 共用 `monitor.feedback.append_feedback`。
- `output/feishu.py`: 飞书自定义机器人推送(L7 输出通道, `predict --notify`); `build_card(report)` 把 result["report"] 渲染成交互卡片(方向配色 + 概率/信号/市场状态/情景区间/**日内节奏逐 slot 波幅带 + 历史涨平跌占比**/有利不利因素/研判/历史准确率/警告 + 免责声明), 另有合规拦截与执行失败两张**中性卡片**; 网络出口单点 `_post`(stdlib urllib, 不新增依赖), 支持"签名校验"(HMAC-SHA256+base64); 未配置 webhook 静默跳过, 任何失败返回中文原因(附 code 处置提示)由 CLI 黄色打印, **不改 predict 退出码**; 推送点在 `cli.run_predict` 的分支之前(失败/拦截/simple 三条路径都能收到对应卡片), Web 不推送。
- `monitor/drift.py`: 特征漂移 PSI(Phase 7.1); 基线 `drift_baseline.json` 由 backtest/retrain 落盘(`backtest.persist_final` 统一出口), **与模型代际同归档**; PSI 只算非 NaN 样本 + 缺失率单边上升检查 + 空箱半样本平滑 + 基线版本闸门; 告警落 `alerts.csvl`; 退出码 2 = alert 级(maintain.sh 的触发契约)。
- `model/retrain.py`: 自动重训(Phase 7.2); 替换判定 = 新回测方向准确率 ≥ 旧 `pool_meta.json` 的 backtest 块 − `retrain_tolerance`; 归档清单收敛在 `ARTIFACT_NAMES`(工件+meta+基线整代搬移), `data/models/archive/{ts}/`; rollback 非破坏式(归档保留, 幂等); 采纳/拒绝/回滚全落 alerts.csvl 审计。
- `monitor/feedback.py`: 反馈收集(Phase 7.4); CLI `feedback` 与 Web 按钮共用 `append_feedback`, 落 `feedback.csvl`(schema v1, rating 枚举 helpful/wrong/other); `--list` 输出月度复盘统计。
- `config.py`: pydantic-settings 的 `Settings`(环境变量覆盖; `stock_pool` 等 list 字段的环境变量须为 JSON 数组格式), 含 DATA_DIR/CACHE_DIR/MODELS_DIR 路径、默认票池、融合权重与各类阈值。默认票池 22 只(20 只跨行业代表股 + 600183/688235); **不要为调试缩减票池后重训** —— 单票训练产出低于随机基线的无效模型(2026-10 实测方向准确率 34.8% 曾无声落盘为现役), `backtest` 落盘前有质量下限警告(`QUALITY_FLOOR_WARNING=0.45`, 仅警告不阻断不改阈值, 与泄露高线报警对称)。运行时产物(缓存、模型、埋点、track 摘要)都在 gitignore 的 `data/` 下。

## 核心不变量(改动前必读)

1. **防前视契约**: 指标在 `indicators.py`/`features/sources.py`/`features/regime.py` 中按"第 T 行 = 截至 T 日收盘(含)的信息"计算, **一律不在特征层做时间平移**; `build.build_feature_matrix` 对全部特征列统一 `shift(1)` 一次, 使 X[T] 只含 ≤T-1 收盘后数据; 标签 y[T] = 第 T 日 close-to-close 方向(±`label_threshold` 内记"平")。`tests/test_labeling.py::test_no_lookahead_in_features` 有硬断言(篡改 T 日及之后原始数据——含全部扩展源, X[:T+1] 必须一字不变), 任何特征改动必须保持其通过。新增特征若自带 shift, 会造成双重平移。sources.py 中"公布时点晚于数据时点"的源必须显式建模滞后: 事件类只后顾聚合(date ≤ T), 宏观月频自 M+1 月 15 日生效, 日历 ffill 只向后; 新增源必须保持"原始帧 date > T 的行绝不影响第 T 行特征"这一机械可判定性(解禁前瞻日历因此被明确排除)。**市场状态同受此契约约束且更隐蔽**: regime 第 T 行含 T 日收盘信息, 对齐分两个消费口径——回测/评估(X[T]→y[T] 逐行配对)用 `shifted_regimes` 按日期映射 **T-1 行**状态; predict(目标 = 信息时点日 D 的下一交易日, 见不变量 9)中 D 本身就是 T-1, 所以 `regime.regime_for_prediction` 取指数**最后已收盘行**——取更早的行会让状态滞后特征口径一天。硬断言: `test_regime.py::test_prediction_uses_previous_close`。
2. **只允许时间有序分割**: 训练内早停验证集取训练窗尾部 20%(`train._time_ordered_val_split`), 回测用 expanding-window walk-forward(`backtest.walk_forward_folds`)。严禁随机分割。
3. **泄露报警不可放松**: 方向准确率(剔除真实"平")> 70% 直接打印泄露警告(`metrics.LEAK_WARNING_THRESHOLD`); 项目预期 55%~62% 已属优秀。不要通过调高阈值等方式"优化"准确率。
4. **akshare 收敛点**: 所有外部数据请求只在 `data/akshare_client.py`(重试 + 中文列名归一化为英文 snake_case)。akshare 接口变动只改这一处, 不要在别处直接调 `ak.*`。**腾讯K线备源(2026-11)同样只在该文件内**(非 akshare, 但属同一"日频行情请求出口"口径); 分钟线是唯一独立出口(`data/intraday_client.py`, baostock 主 + 新浪备, Phase 8)。
5. **全链路优雅降级, 不 crash**: fund_flow 与全部 Phase 2 扩展源允许为 None(其列作为 optional_cols 保留 NaN, dropna 只看核心列, LightGBM 原生处理 NaN); sources.py 特征函数**恒输出固定列集合**(源缺失 → 全 NaN 列), 保证票池 concat 与模型特征清单跨股票稳定; **资金流特征同受此契约约束**(`build.FUND_FLOW_COLUMNS`, 2026-11 修复: 此前 fund_flow=None 时那 5 列整列消失 → X schema 漂移 → predict 硬报"特征缺失(缓存过旧?)"退出 1, 断言 `test_labeling.py::test_fund_flow_schema_stable_without_source`); 事件源语义区分 None(源不可用→NaN)与空帧(无事件→0, 本身是信号); LLM 任何失败(无 key/网络/JSON 非法)→ `available=False`, 融合层权重自动归 1/0; 票池单只股票数据失败不阻塞整体回测; **模型注册表(Phase 4)同口径**: xgboost 缺库时自动移出注册表, 回测/落盘中单成员训练失败即剔除该成员(集成退化为剩余成员), predict 加载 meta 成员失败退化并告警 —— 任何情况下 LightGBM 基线可用即主链路可用。**风控层(Phase 5)同口径**: `risk/*` 三模块均纯函数、任何数据缺失都降级为"正常/适用"不 crash; 股票简称(`fetch_stock_name`)仅用于 ST 识别, 缺失/失败 → 跳过 ST 检查(其余状态照常); index 不可用 → 不判停牌; 极端场景数据不足窗口 → 静默跳过(不误报)。**数据源同口径**: 东财 K线端点被拦时自动降级腾讯备源(见"已知边界"), 主源与备源都失败才抛 AkshareError 交上层降级 None。
6. **融合规则**(`fusion/combine.py`): s_ml = p_up − p_down; s_llm = 三个 −5..+5 打分之和 /15; |s_final| 与方向阈值(±0.15)定方向; 两线反向且 |s_ml|<0.2 强制降级"震荡/观望+低置信"; 极端行情追加警告并把高置信降为中; 输出必须携带 DISCLAIMER。**市场状态调整(Phase 3/L4)**: `fuse(regime=...)` 中震荡市方向阈值 ×`regime_range_threshold_mult`(默认 1.5, 收紧→更多观望), 熊市"偏涨"置信度降一档+警告(牛市不调整); regime=None(未识别)完全向后兼容; 参数全在 config `regime_*`。**风控降级(Phase 5/L6)**: `fuse(risk_status=...)`(来自 `risk.status.assess_trading_status`)—— 当前停牌 applicable=False → 强制"震荡/观望+低置信"(不适用); 涨跌停/ST/近期停牌 reference_only=True → 置信度封顶"低"(仅供参考); risk_status=None 完全向后兼容; 极端场景在 `detect_extreme`(近5日涨跌/单日一字板)外追加 `risk.extreme.detect_extreme_scenarios`(连续一字板/近20日振幅/量能枯竭), 任一命中高置信封顶为中。**完整顺序 = 定方向 → 冲突降级(硬规则, 优先) → 熊市降档 → 分歧度降档 → 极端封顶(高→中) → 交易状态降级(最强, 可强制观望/低)**。**合规闸门(5.2)不在 fuse 内**: `risk.compliance.validate` 由 `cli.run_predict` 在 render 前调用(扫方向/警告/研判/LLM摘要: 免责声明存在+无买卖措辞+置信度与警告一致), 违规 → 落 `compliance_log.jsonl` + 阻断输出(`compliance_block` 可关为只告警); 正常 fuse 输出恒通过(全部警告来源都伴随降级)。
7. **标签编码**: 内部标签 {−1 跌, 0 平, 1 涨} 经 `train.LABEL_MAP` 映射为 LightGBM 类别 {0,1,2}; `predict_proba_df` 输出列固定为 p_down/p_flat/p_up 顺序。**注册表契约(Phase 4)**: 所有 `BaseModel` 成员的 `predict_proba` 必须输出同样的固定列序(XGBModel 用原生 Booster + 显式 `num_class=3` 保证训练窗缺类时仍恒为 3 列; xgboost 3.x 的 sklearn 包装器要求标签连续从 0 起, 缺类会 ValueError, 不要用); XGB 参数口径注意 `min_child_weight` 是 hessian 和(≈ LGBM `min_child_samples`×0.2), 不是样本数。
8. **报告单一数据源(Phase 6)**: `render.build_report_dict` 是报告数据的唯一构造点; CLI `--json`(`pipeline.report_json_text`)与 Web(`web.app.report_for_display`)必须消费 `predict_once` 返回的 result["report"] **同一个 dict**, 禁止在任何一端另建第二份报告结构(一致性验收由构造保证, 结构断言 `test_web_consistency.py`)。飞书推送(`output/feishu.build_card`, `predict --notify`)同口径: 卡片也只是该 dict 的一种渲染, 不得在推送侧另拼数据(结构断言 `test_feishu.py`)。新手模式(`--mode simple`)文案必须过 `simple.SIMPLE_FORBIDDEN` 黑名单: 已知警告白话映射 + 未知警告统一兜底**不透传原文**(机制保证零术语, 断言 `test_simple.py`)。情景区间(`output/scenarios.py`)的条件幅度必须保持**剔除最后一行收益**(该收益 = 本次预测的标签, 展示口径与模型信息时点一致), 硬断言 `test_scenarios.py::test_no_lookahead_last_row`。
9. **predict 时点对齐(埋点 v5, 2026-10-29 修正)**: `predict_once` 用 `build.latest_feature_row`(**未 shift** 的最后一行 = 截至信息时点日 D 收盘的特征)对 D 的**下一交易日**作前瞻预测; 埋点/报告的 `date` 字段 = D。旧版取 shift 后 X 的最后一行(= 截至 D-1 收盘), 收盘后运行等于"预测"当日**已实现**的涨跌, 与用户"预测明天"的预期错位一天(600183 实盘 miss 实证, 见 experiments.md)。结算端 `track.settle_records` 按 schema_version 分支: v≤4 date=目标日按当日结算(历史兼容), v5 按 date 后**第一交易日**结算(`next_trade_label_on`, 指数交易日历精确定位, 停牌/行情未到 → pending; applicability=不适用 不结算); 同 (symbol,date) 多条去重取 ts 最新。硬断言: `test_labeling.py::test_latest_feature_row_matches_next_day_X`(预测时点行 = 训练矩阵次日行, 且辅助帧未来行不影响)、`test_track.py` v5 用例组。
10. **运维自动化契约(Phase 7)**: ① **CLI 退出码必须透传**: `__main__.py` 用 `sys.exit(main())` —— 历史上曾丢弃返回值, 一切非零退出被吞成 0(daily.sh/maintain.sh 的失败分支全部失效), 回归测试 `test_cli.py::test_module_exit_code_propagation`; `drift` 退出码 **2 = alert 级漂移**(非错误, 是 maintain.sh 触发重训的信号, 不要"修复"成 0/1)。② **漂移基线与模型代际同进退**: retrain 替换前整代归档(`retrain.ARTIFACT_NAMES` 清单: 工件+meta+基线), rollback 整代恢复; 禁止跨代际混用基线。③ **重训"不劣于才替换"**: 新回测方向准确率 ≥ 旧 meta.backtest − `retrain_tolerance` 才采纳; 归档非破坏式、回滚幂等; 采纳/拒绝/回滚全落 `alerts.csvl` 审计。④ **PSI 口径三件事不可放松**: NaN 不进分箱(缺失率只做单边上升检查, 覆盖改善不告警)、空箱半样本平滑(0.5/n 为底)、基线版本闸门(旧格式整体拒绝 —— "全部特征评估失败"绝不允许报"分布稳定")。

## 已知边界

- 盘中运行时 akshare 日K含当日未收盘行, 最后一行特征含义有偏差; 系统假定收盘后或开盘前运行(埋点 v5 语义: 收盘后运行 = 预测**下一交易日**; 开盘前运行 = 预测当日, 信息时点 = 前一交易日; 盘中运行则信息时点行含未收盘数据, 偏差同前)。
- 舆情线当日缓存(成本控制)存在"盘后新鲜度"问题: 收盘前打分描述的是**昨日**行情, 盘后运行直接复用会新鲜度失配(2026-10-28 晚实测: 22:27 的预测复用了 07:49 的打分)。`sentiment._stale_after_close` 按 `scored_at` 判定, 收盘(15:00)后复用盘前打分时自动重拉新闻并重打(多一次 LLM 调用); 报告 `llm_scores.scored_at` 为审计时点。
- 资金流数据仅覆盖近 ~120 交易日, 更早样本该组特征为 NaN。**2026-11 起该源恒不可用**(东财 fflow 端点被拦且无备源): 现役模型是带这 5 个特征训练的, NaN 走 LightGBM 缺失分支不崩但决策口径与训练期不同; `drift` 的缺失率单边上升检查预计报 alert → `maintain.sh` 触发重训(重训产物等价于不含这两组特征的模型, 是否替换仍由"不劣于"闸门决定)。板块动量组同理。
- 北向资金逐日披露已被交易所自 2024-08 起停止, `stock_hsgt_north_net_flow_in_em` 接口在 akshare 1.18.97 已被移除: `get_northbound` 显式降级告警, 该组特征全 NaN。
- Phase 2 扩展源的 akshare 字段映射为多候选防御式编写; 首次真实联调已完成(2026-10-15): lhb 已修复(真实列名 `上榜日`), north 已随 akshare 移除, industry/holder/unlock/macro/.VIX 仍有 schema 漂移待修(全部 optional 源, NaN 降级不阻塞), 详见 `docs/experiments.md` 联调结果表。
- **东财 WAF 定向拦截(2026-10 实测)**: 拦截"akshare 硬编码指纹 ∧ 批量历史"组合 —— K线接口 `ut=7eea…` ∧ `fields2 含 f116` ∧ 长范围; fflow 接口 `ut=b2884…` ∧ `lmt=0`; 命中掐断连接(RemoteDisconnected)且招致 IP 级次生惩罚(实测 ~7.5h, 按边缘节点异步解除 → 故障间歇性; UA 非判别因子)。`stock/get`(industry/股票简称)则是 akshare 不带 ut → 恒 502, 且该端点另有无规律 502 抖动。对策全部收敛在 `akshare_client.py`: 规则化传输层重写 `_request_with_waf_rewrite`(被拦 ut 集合→fa5fd, 若日后吊销需再换; fflow lmt=0→有界; stock/get 补 ut) + `get_index_kline` 直连(akshare 指数接口依赖被拦的全市场映射表 `index_code_id_map_em` 且恒下载全史) + 5 次抖动退避重试 + 浏览器 UA 卫生。K线备源(新浪/腾讯)当时为候选加固未实施, **2026-11-10 已实施腾讯备源**(见下条)。
- **东财 WAF 升级为端点级拦截(2026-11-10 实测)**: `push2his` 的 `kline/get` 与 `fflow/daykline/get` **一律 0.1s 掐断** —— 带不带 ut、范围长短、个股/指数/板块(secid=90.BKxxxx)全部同样失败, 而 `www.eastmoney.com`(200)与 push2his 根路径(404)可达 → **非 IP 惩罚、非指纹组合, 换 token 已失效**(旧重写规则保留以防回退); `push2` 域的 `stock/get`、`ulist.np/get` 正常。对策(仍全部收敛在 `akshare_client.py`): ① **腾讯K线备源** `_tencent_backup`(个股 qfq / 指数不复权; 口径实测对齐 —— 重叠 243 交易日 close 相对差 ≤3.8e-5, **volume 比值恒 1.0000 无需归一**(与新浪分钟线"股 vs 手"的情况不同); 按主源同 start 裁剪防回测窗口变长; 个股深度上限 800 根 ≈3.3 年 → `klineL`(2555 天)会被截断并显式披露, 指数可取 2000 根); ② **端点熔断** `_DOWN_ENDPOINTS`(三键 kline/fflow/clist; 传输层捕获 RemoteDisconnected/ConnectionReset 即标记, `_retry(abort=…)` 首次失败立刻放弃且**跳过退避等待**, 否则 daily.sh 22 票 × 多源要为确定性失败各付 ~30s; DNS/超时等暂态故障不熔断); ③ 资金流与板块**无等价备源**(腾讯/新浪无"主力净流入"口径, 腾讯无板块行情)→ 维持降级 None。**板块源另有一坑(2026-11-12)**: akshare `stock_board_industry_hist_em` 的前置"板块名→代码"映射走 `17.push2.eastmoney.com/api/qt/clist/get`(**数字子域**, 不在 push2his 上), 单变量实验证明换 ut/精简 fields/改 fs 分隔符/改 pz 均无效(无可重写分量), 且放行状态随边缘节点漂移(同参数 10 分钟内先 OK 后 FAIL, 而同期 stock/get、ulist、首页、腾讯备源均正常 → 非全局 IP 惩罚); 该函数内部还自行重试 3 次(~6s), 故 `get_industry_hist` 除 abort 外还要在**入口按 `_board_endpoint_down()` 提前短路**才能压到 0(8:00 缓存过期时 kline 必先触网置位熔断, 短路生效); ④ 备源使用记 `_BACKUP_HITS`, 由 `collector._report_backups()` 黄色披露(数据层不做终端 IO)。新浪日K接口(`CN_MarketDataService.getKLineData`)可用但返回**不复权**价, 与主源 qfq 口径不一致, 故作三级备源需换带 qfq 的接口。全部实测数据见 `docs/experiments.md` 2026-11-10 节。
- `predict` 依赖 `backtest --pool` 落盘的注册表工件: `data/models/pool_meta.json`(元数据: 成员/特征列清单/训练时间范围) + `pool_model.txt`(LightGBM) + `pool_xgb.json`(XGBoost); 无 meta 的旧版 `pool_model.txt` 自动回退单 LightGBM 路径。特征一致性检查以注册表特征清单为准, 不一致报"特征缺失(缓存过旧?)"。新增特征列后旧模型仍可 predict(多余列被忽略), 但要让新特征生效必须重跑 backtest。
- 多模型回测(Phase 4)训练时长 ≈ 成员数 × 单模型(`backtest --pool` 每 fold 训练 lgbm+xgb 两个模型); 回测主表仍为 LightGBM 基线口径(跨 Phase 可比), 多模型对比与 p_up 相关矩阵另表输出。
- 埋点 schema v5: `date` = **信息时点日 D**(预测目标 = D 的下一交易日, 按 D 后第一交易日行情结算); v4 = +`trading_status`/`applicability`(交易状态与适用性, Phase 5); v3 = +`model`/`disagreement`; `track` 读取端对 v0~v5 全兼容(v≤4 旧记录 date=目标日仍按当日结算; 缺字段回填"未标注"/忽略)。停牌股 v5 记录 applicability=不适用 → 不结算; 目标日行情未到 → pending; 同 (symbol,date) 多条埋点去重取 ts 最新(重复预测同一目标不重复计分)。
- 缓存新鲜度两类: 当日即有数据的源按最新数据日期(`is_fresh`); T+1 公布/全市场共享/月频源按文件写入时间(`saved_within`), 避免永远"不新鲜"反复拉网。
- 每批次特征增删须在 `docs/experiments.md` 记录票池回测对比(方向准确率+逐轮std), 无提升即回退。
- 市场状态识别为**规则引擎 v1**(纯 pandas, 不进模型特征矩阵, X schema 不变); HMM v2(计划 3.3 可选项)明确缓行, 准入条件见 `docs/experiments.md`。`fetch_index` 拉 2 年历史供 MA60+250 日波动率分位暖机; 旧 365 天缓存仍可用(分位样本不足自动不触发高波动覆盖), 过期后自愈。
- 埋点 schema v2 起含 `regime`/`regime_as_of`(预测信息时点 T-1 的状态); `track` 对 v0/v1/v2 兼容(旧记录回填"未标注"), 状态分桶只对 v2 起的记录有意义。
- 涨跌停判定(Phase 5/5.1)用"当日收益 vs 板别限幅+容差"近似, **非精确涨停价匹配**: 缓存为前复权价, 复权因子破坏交易所 round(前收×(1±限幅),2) 的分位舍入; 漏判不会有, 误判最多多一条"仅供参考"。ST 判定依赖股票简称(`fetch_stock_name`, 缓存30天, 需联网), 缺失时跳过 ST。真实停牌股 `fetch_kline` 因 is_fresh=False 每次触网重拉(akshare 返回同样陈旧K线, 无害); 沙箱无网时该场景走不通, 已在单测+直接集成校验覆盖。
- 合规违规拦截记录落 `data/compliance_log.jsonl`(gitignore); 正常输出恒通过校验。**LLM 自由文本在 sentiment 源头经 `compliance.sanitize_text` 中性化**(新闻转述的"买入/卖出评级"→"看好/看淡"等 16 组映射 + 无映射词打码; 2026-11 修复: 600183 因 LLM 转述龙虎榜评级用语被连拦 3 次), 新打分落缓存前净化、旧缓存读取时净化, 数值打分不动; validate 阻断机制保留为核心模板文本的最后保险丝。`compliance_block=False` 为应急开关(只告警+记日志不阻断)。
- Web 界面(Phase 6)依赖 streamlit(镜像内置, 新增依赖后需 `docker compose build`); compose `web` 服务必须用 `entrypoint` 整体覆盖(镜像 ENTRYPOINT 是 CLI 模块, 用 `command:` 会被当成子命令参数报 invalid choice)。健康检查: `curl localhost:8501/_stcore/health`。
- 飞书推送(`predict --notify`)的配置都在机器人侧: Webhook 地址 → `FEISHU_WEBHOOK_URL`, 开启"签名校验"才需 `FEISHU_WEBHOOK_SECRET`(缺密钥 code=19022), 开启"自定义关键词"时关键词须能命中标题(标题恒含"走势预测", 填"预测"即可, 否则 code=19024)。自定义机器人限频 5 条/秒、100 条/分钟, `daily.sh` 票池批量**有意未接**推送(22 条会刷屏), 单票 cron 是预期用法。推送失败一律降级为中文提示(网络/HTTP/飞书 code, 附 `_CODE_HINTS` 处置建议), 不影响预测结果与退出码; 合规阻断、或 `compliance_block=False` 但仍有违规时, 外部通道只推**中性拦截卡片**(不含方向/置信度/研判, 比终端更收紧)。卡片正文有界(研判超 1200 字截断, 有利/不利因素各限 3 条); 日内节奏段逐 slot 一行列出「P25~P75 波幅带(中位) | 历史涨/平/跌占比」(恒 8 行, 列含义在段首统一说明以免窄屏折行), 分钟缓存缺失/样本不足时 `rhythm=None` → 整段隐藏(与终端报告同口径), 其口径说明 note 原样透传; 终端表格里的"涨/平/跌日平均日内路径"(profiles)未进卡片(手机窄屏过长)。
- 宿主机 cron(macOS)三个坑, 都已在 `scripts/cron_predict.sh` 内处理: ① cron 的 PATH 只有 `/usr/bin:/bin`, 而 `docker` 在 macOS 上常只是交互 shell 的 alias(cron 不加载 rc 文件) → 脚本内显式补 Docker Desktop 绝对路径; ② cron 无 TTY, `docker compose run` 必须加 `-T`, 否则整条命令报 "the input device is not a TTY" 而失败; ③ macOS 的 cron **不补跑**睡眠期间错过的任务(要补跑须改 launchd 的 `StartCalendarInterval`), 且要求 Docker Desktop 已在运行(脚本用 `docker info` 预检并输出中文提示)。日志追加到 `data/cron_predict.log`(gitignore, 不自动轮转)。定时任务的失败只会体现在该日志与退出码里, 不会自动通知。
- predict/Web 展示的"历史实盘准确率"来自 `track` 落盘的摘要缓存 `data/track_summary.json`(展示带"截至"时间); 缓存由每次 track 运行刷新(daily.sh 已含), 无缓存/未结算时该段自动隐藏(JSON 为 null), predict 不会因此触网重结算。
- 预测分布区间是**三点混合的情景示意**(悲观/中性/乐观原子 = 回看窗内历史条件均值), 不是收益分布预测; 分位数可能落在同一原子, 输出恒带口径说明。
- PSI 漂移检查的**有效样本量 ≈ 票数而非行数**(平滑特征近端窗口内每票是一段近邻值): 只查 1~2 只票时 alert 多为小样本噪声, 默认阈值(0.10/0.25)按全票池(~400 行)口径, 真实数据校准是遗留观察项(experiments.md Phase 7 观察项①); 2026-10 票池一度缩减至 1~2 只(该窗口内 drift 结论均为小样本噪声, 已恢复 22 只)。Phase 7 之前训练的模型无漂移基线/meta.backtest 块: drift 提示重建(降级返回 0), retrain 对比时默认采纳 —— 首次应重跑 `backtest --pool`。
- retrain 新旧回测的数据窗口不同(重训时历史更长), "不劣于"判定为近似参考而非严格同分割对比。`maintain.sh` 月度节奏靠标记文件 `data/.last_retrain_month`(重训成功——采纳或明确拒绝——才更新)。
- CI(`.github/workflows/ci.yml`)在沙箱无法执行验证, "绿灯"待首次 push 验收; 其命令与容器内口径完全一致(`ruff check src tests` / `pytest -q`), compose 挂载 `./.github` 供 test_ci 静态校验。
- `.gitignore` 曾有 `datas/` 笔误导致 data/ 实际未被忽略(此前 git status 干净只因 data/ 为空), Phase 7 已补 `data/`; alerts.csvl/feedback.csvl/archive 等运行时文件全部在其下。
