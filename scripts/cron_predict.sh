#!/usr/bin/env bash
# 宿主机(macOS)定时任务: 预测指定股票并把卡片推送到飞书群。默认 600183。
#
# 与 daily.sh / maintain.sh 的区别: 那两个脚本在**容器内**执行(compose 用
# --entrypoint bash 调起), 本脚本在**宿主机**执行、负责调起 docker compose,
# 因此必须自己处理 cron 的精简环境(见下方 PATH 与 -T 两处注释)。
#
# 安装(crontab -e, 每天早上 8:00; 开盘前运行 = 信息时点为前一交易日、预测当日):
#   0 8 * * * /bin/bash /Users/chikwongyip/Code/stock_forecast/scripts/cron_predict.sh 600183 >> /Users/chikwongyip/Code/stock_forecast/data/cron_predict.log 2>&1
#
# 手动执行(与 cron 触发等价):
#   bash scripts/cron_predict.sh 600183
#   bash scripts/cron_predict.sh 600183 600519     # 多只票, 逐只推送
set -uo pipefail

# 仓库根目录 = 本脚本所在目录的上一级(不写死绝对路径, 换机器/换目录也能用)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# cron 的 PATH 只有 /usr/bin:/bin, 而 macOS 上 `docker` 往往只是 shell alias
# (交互 zsh 的 .zshrc 里定义), cron 不加载 rc 文件 → 必须补绝对路径。
export PATH="/Applications/Docker.app/Contents/Resources/bin:/usr/local/bin:/opt/homebrew/bin:$PATH"

SYMBOLS=("$@")
if [ ${#SYMBOLS[@]} -eq 0 ]; then
  SYMBOLS=(600183)
fi

cd "$REPO" || { echo "[$(date '+%F %T')] 仓库目录不存在: $REPO"; exit 1; }

# Docker Desktop 没启动时 compose 会抛一串英文错误, 这里换成一眼能看懂的中文提示。
# 注意: macOS 上 cron **不会**补跑睡眠期间错过的任务(见 README 的 launchd 说明)。
if ! docker info >/dev/null 2>&1; then
  echo "[$(date '+%F %T')] Docker 未运行(Docker Desktop 没启动?), 本次跳过: ${SYMBOLS[*]}"
  exit 1
fi

rc=0
for sym in "${SYMBOLS[@]}"; do
  echo "=== $(date '+%F %T') predict ${sym} --notify ==="
  # -T: cron 无 TTY, 不加会报 "the input device is not a TTY" 而整条命令失败。
  # 单票失败不影响其余票(与 daily.sh 同口径); 推送失败本身不改 predict 退出码,
  # 只在日志里留一行黄色提示(见 output/feishu.py)。
  docker compose run --rm -T sf predict "$sym" --notify \
    || { echo "[$(date '+%F %T')] predict ${sym} 失败(退出码 $?)"; rc=1; }
done

echo "=== $(date '+%F %T') 结束 rc=${rc} ==="
exit $rc
