#!/usr/bin/env bash
set -euo pipefail

app=$(cd -- "$(dirname -- "$0")" && pwd -P)
# A regular colcon install puts the modules beside this launcher.
src="$app/src"
[[ -d $src ]] || src="$app"
usage() {
    printf 'Использование: %s --probe | --live|--once [--manage-video] [параметры src/live_cup.py]\n' "$0"
}
fail() {
    printf 'G1 cup: %s\n' "$*" >&2
    printf '{"frame_id":"base_link","status":"error"}\n'
    exit 1
}

mode=${1-}
case "$mode" in
    --probe|--live|--once|--ros-worker) shift ;;
    -h|--help) usage; exit ;;
    *) usage >&2; exit 2 ;;
esac
manage_video=false
if [[ ${1-} == --manage-video ]]; then
    manage_video=true
    shift
fi

# Legacy setup files could contain a default calibration. Use only a caller's override.
calibration=${CUP_CALIBRATION:-}
if [[ -r $app/.cup_detector.env ]]; then
    source "$app/.cup_detector.env"
fi

python=${CUP_PYTHON:-$app/.venv/bin/python}
sdk=${UNITREE_SDK:-$HOME/unitree_sdk2_python}
urdf=${CUP_URDF:-$HOME/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf}
model=${CUP_MODEL:-}
ros_capture="$src/ros_rgbd_capture.py"
capture=${CUP_CAPTURE:-$ros_capture}
if [[ $mode == --probe ]]; then
    [[ $# == 0 && $manage_video == false ]] || fail '--probe запускается без аргументов'
    [[ -x $capture ]] || fail 'не найдена программа захвата'
    "$capture" 1 | /usr/bin/python3 -B "$src/rgbd.py"
    exit
fi
telemetry_python=${CUP_TELEMETRY_PYTHON:-/usr/bin/python3}
mscli=/unitree/sbin/mscli
video_service=video_hub_pc4
pose_pid=''
detector_pid=''
keepalive_pid=''
run=''
restore_video=false

cleanup() {
    local status=$?
    trap - EXIT INT TERM HUP
    if [[ -n $detector_pid ]]; then
        kill "$detector_pid" 2>/dev/null || true
        wait "$detector_pid" 2>/dev/null || true
    fi
    if [[ -n $keepalive_pid ]]; then
        kill "$keepalive_pid" 2>/dev/null || true
        wait "$keepalive_pid" 2>/dev/null || true
    fi
    if [[ -n $pose_pid ]]; then
        kill "$pose_pid" 2>/dev/null || true
        wait "$pose_pid" 2>/dev/null || true
    fi
    if $restore_video; then
        printf 'Восстанавливаем штатное видео G1.\n' >&2
        if ! sudo -n timeout --kill-after=2s 8s "$mscli" startservice "$video_service" >&2; then
            printf 'Восстановление штатного видеосервиса не подтверждено.\n' >&2
            status=1
        fi
    fi
    if [[ -n $run ]]; then
        rm -f -- "$run/waist.json" "$run/waist.tmp"
        rmdir -- "$run" || true
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

command -v "$python" >/dev/null || fail "не найден Python модели: $python"
[[ -x $telemetry_python && -d $sdk/unitree_sdk2py ]] || fail 'не найден Unitree SDK или его Python'
[[ ( $mode == --ros-worker || -x $capture ) && -r $urdf ]] ||
    fail 'нужны программа захвата и URDF. См. README.'

if $manage_video; then
    [[ ! $capture -ef $ros_capture ]] || fail '--manage-video применяется только с прямым USB-захватом через CUP_CAPTURE'
    [[ -t 0 && -x $mscli ]] || fail '--manage-video требует TTY и штатного менеджера сервисов G1'
    pgrep -x videohub_pc4 >/dev/null || fail 'штатный видеопроцесс G1 не обнаружен'
    read -r -p 'Штатное видео будет временно остановлено. Enter запускает детектор. ' || exit 1
    sudo -v || fail 'не удалось подтвердить sudo'
    (
        while sleep 20; do
            if ! sudo -n -v; then
                kill -TERM "$$"
                exit 1
            fi
        done
    ) &
    keepalive_pid=$!
fi

run=$(mktemp -d)
PYTHONPATH="$sdk" "$telemetry_python" -B "$src/waist_live.py" "$run/waist.json" >&2 &
pose_pid=$!
for (( attempt=0; attempt<25; attempt++ )); do
    [[ -s $run/waist.json ]] && break
    kill -0 "$pose_pid" 2>/dev/null || fail 'процесс чтения телеметрии завершился'
    sleep 0.2
done
[[ -s $run/waist.json ]] || fail 'не получена телеметрия пояса'

if $manage_video; then
    restore_video=true
    stop_status=0
    sudo -n timeout --kill-after=2s 8s "$mscli" stopservice "$video_service" >&2 || stop_status=$?
    (( stop_status <= 1 )) || fail "остановка видеосервиса не подтверждена ($stop_status)"
    for (( attempt=0; attempt<20; attempt++ )); do
        pgrep -x videohub_pc4 >/dev/null || break
        sleep 0.2
    done
    if pgrep -x videohub_pc4 >/dev/null; then
        fail 'штатный процесс всё ещё удерживает камеру'
    fi
fi

options=(--urdf "$urdf" --waist "$run/waist.json")
if [[ $mode == --ros-worker ]]; then
    # The ROS publisher owns the camera subscriptions and sends RGB-D via stdin.
    options+=(--ros-worker)
else
    options+=(--capture "$capture")
fi
if [[ -n $model ]]; then options+=(--model "$model"); fi
if [[ -n $calibration ]]; then options+=(--calibration "$calibration"); fi
if [[ $mode == --once ]]; then options+=(--once); fi
OMP_NUM_THREADS=${CUP_THREADS:-2} MKL_NUM_THREADS=${CUP_THREADS:-2} \
    OPENBLAS_NUM_THREADS=1 "$python" -B "$src/live_cup.py" "${options[@]}" "$@" <&0 &
detector_pid=$!
result=0
wait "$detector_pid" || result=$?
detector_pid=''
exit "$result"
