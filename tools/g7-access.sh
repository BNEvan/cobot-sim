#!/usr/bin/env bash
# Run as your desktop user. Only setfacl needs elevated access.
set -eu
if (( EUID == 0 )); then
    echo '请以当前桌面用户执行，不要给整个脚本加 sudo。' >&2
    exit 1
fi
pid=10a8
if [[ ${1:-} == --wired ]]; then
    pid=10a7
    shift
fi
if [[ $# -gt 1 || (${1:-} != '' && ${1:-} != --check) ]]; then
    echo '用法  bash tools/g7-access.sh [--wired] [--check]' >&2
    exit 2
fi
mapfile -t nodes < <(lsusb -d "3537:$pid" | awk '{sub(/:$/, "", $4); print $2 "/" $4}')
if [[ ${#nodes[@]} != 1 || ! ${nodes[0]:-} =~ ^[0-9]{3}/[0-9]{3}$ ]]; then
    echo "需要恰好一只 3537:$pid 设备。当前 GameSir 设备如下。" >&2
    lsusb -d 3537: || true
    exit 1
fi
node=${nodes[0]}
d=/dev/bus/usb/$node
identity=$(stat -Lc '%d:%i:%t:%T' "$d")
same_device() {
    [[ -c $d && $(stat -Lc '%d:%i:%t:%T' "$d") == "$identity" ]] &&
        lsusb -s "${node/\//:}" -d "3537:$pid" >/dev/null
}
same_device || exit 1
echo "G7 Pro 3537:$pid  $d"
if [[ ${1:-} == --check ]]; then
    getfacl -cp "$d"
    exit 0
fi
[[ -t 0 ]] || { echo '请在交互式终端中执行。' >&2; exit 1; }
acl=$(getfacl -cpn "$d")
if [[ -w $d && -r $d ]] || grep -q "^user:$UID:" <<<"$acl"; then
    echo '已有访问权限或独立 ACL，未作更改。'
    exit 0
fi
cleanup() {
    if same_device; then
        sudo setfacl -x "u:$UID" "$d" && echo '临时授权已撤销。'
    else
        echo '设备已断开或重新枚举，未操作新节点。'
    fi
}
sudo -v
same_device || exit 1
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
sudo setfacl -m "u:$UID:rw" "$d"
read -r -p '已临时授权。请先在控制台释放 G7 接口，再按 Enter 撤销。'
