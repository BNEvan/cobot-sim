#!/usr/bin/env bash
# Keep the console in this terminal so one Ctrl+C runs its normal shutdown.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python=${ISAAC_PY:-"$PWD/.venv/bin/python"}
if [[ -z ${ISAAC_PY:-} && ! -x $python ]]; then
    python="$HOME/.local/share/g1/envs/isaacsim-6.2/bin/python"
fi
port=${COBOT_PORT:-8016}
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --no-browser ) ]]; then
    echo '用法  ./start.sh [--no-browser]' >&2
    exit 2
fi
if [[ ! -x "$python" ]]; then
    echo "找不到 Isaac Sim Python，请检查 ISAAC_PY。当前路径为 $python" >&2
    exit 1
fi
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo 'COBOT_PORT 需要是 1 到 65535 的端口号。' >&2
    exit 2
fi
url="http://127.0.0.1:$port/"

# The earlier systemd-run launcher may still own this login's console.
# Only attach to that specific unit, project directory and command line.
unit=cobot-console-session.service
service_pid() {
    systemctl --user show "$unit" -p MainPID --value 2>/dev/null || true
}
pid=$(service_pid)
same_console() {
    local -a args
    [[ $pid =~ ^[1-9][0-9]*$ && /proc/$pid/cwd -ef . ]] || return 1
    mapfile -d '' -t args < "/proc/$pid/cmdline" || return 1
    [[ ${#args[@]} == 5 && ${args[0]} -ef $python && ${args[1]} == -m &&
       ${args[2]} == cobot_sim.console && ${args[3]} == --port && ${args[4]} == "$port" ]]
}

open_page() {
    [[ ${1:-} != --no-browser ]] || return 0
    [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]] || return 0
    local owner=$BASHPID
    (
        for _ in {1..100}; do
            kill -0 "$owner" 2>/dev/null || exit 0
            if curl --noproxy '*' -fsS --max-time 1 "$url" -o /dev/null 2>/dev/null; then
                xdg-open "$url" >/dev/null 2>&1 || echo "请手动打开 $url"
                exit 0
            fi
            sleep 0.2
        done
        echo "网页还未就绪，请查看终端日志。"
    ) &
}

if same_console; then
    shutdown() {
        trap '' INT TERM
        if [[ $(service_pid) == "$pid" ]] && same_console; then
            echo '正在关闭控制台及其任务，请稍候…'
            # Let FastAPI stop the simulation and release USB before systemd cleans up.
            kill -TERM "$pid" 2>/dev/null || true
            while same_console; do sleep 0.2; done
        fi
        exit 0
    }
    trap shutdown INT TERM
    echo "已接入本项目正在运行的后台控制台 $url"
    echo '在此按 Ctrl+C 将同时关闭该控制台及其任务。'
    open_page "$@"
    while same_console; do sleep 1; done
    exit 0
fi

if curl --noproxy '*' -s --max-time 1 "$url" -o /dev/null; then
    echo "$url 已有服务在运行，请检查原启动终端。本次没有接管或关闭任何服务。" >&2
    exit 1
fi
echo "正在启动 Cobot 仿真工作站 $url"
echo '请保持终端打开。在网页选择任务，结束时回到本终端按一次 Ctrl+C。'
open_page "$@"
exec "$python" -m cobot_sim.console --port "$port"
