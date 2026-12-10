#!/usr/bin/env bash
set -euo pipefail

app=$(cd -- "$(dirname -- "$0")" && pwd -P)
workspace=$(dirname -- "$app")
config="$app/.cup_detector.env"

fail() {
    printf 'G1 cup setup: %s\n' "$*" >&2
    exit 1
}

configure_only=false
onnx=false
case ${1-} in
    '') ;;
    --configure-only) configure_only=true ;;
    --onnx) configure_only=true; onnx=true ;;
    -h|--help)
        printf 'Использование: bash setup.sh [--configure-only|--onnx]\n'
        printf 'Создаёт .venv, устанавливает CPU-зависимости, загружает веса и сохраняет локальные пути.\n'
        printf '%s\n' '--configure-only использует уже подготовленное окружение, например с CUDA.'
        printf '%s\n' '--onnx настраивает готовый Python с NumPy и OpenCV для ONNX Runtime в Docker.'
        printf 'Локальные пути можно переопределить через CUP_URDF, UNITREE_SDK и CUP_TELEMETRY_PYTHON.\n'
        exit 0 ;;
    *) fail "неизвестный аргумент: $1" ;;
esac
[[ $# -le 1 ]] || fail 'допустим только один аргумент. См. --help.'

resolve_python() {
    local candidate=$1
    if [[ $candidate != */* ]]; then
        candidate=$(command -v "$candidate") || return 1
    fi
    [[ -x $candidate && -f $candidate ]] || return 1
    # Keep the interpreter symlink so Python recognizes its virtual environment.
    realpath -s -- "$candidate"
}

model_ready() {
    "$1" -B -c '
from importlib.util import find_spec
import sys
raise SystemExit(not all(find_spec(name) for name in sys.argv[1:]))
' "${@:2}" >/dev/null 2>&1
}

telemetry_ready() {
    PYTHONPATH="$2" "$1" -B -c '
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
' >/dev/null 2>&1
}

venv="$app/.venv"
if ! $configure_only; then
    if [[ -n ${CUP_PYTHON:-} ]]; then
        override=$(resolve_python "$CUP_PYTHON") || fail 'Python из CUP_PYTHON не найден.'
        [[ $(dirname -- "$override") -ef $venv/bin ]] ||
            fail 'Для внешнего CUP_PYTHON используйте --configure-only.'
    fi
    if [[ ! -x $venv/bin/python || ! -r $venv/bin/activate ]]; then
        printf 'Создаю %s для CPU.\n' "$venv"
        /usr/bin/python3 -m venv "$venv" ||
            fail 'Не удалось создать .venv. В Ubuntu 22.04 проверьте пакет python3.10-venv.'
    fi
    source "$venv/bin/activate"
    "$venv/bin/python" -m pip --version >/dev/null ||
        fail 'В .venv отсутствует pip. Установите python3.10-venv и выполните /usr/bin/python3 -m venv .venv повторно.'
    if "$venv/bin/python" -c 'import torch; raise SystemExit(torch.version.cuda is None)' 2>/dev/null; then
        fail 'В .venv уже есть PyTorch с CUDA. Используйте --configure-only.'
    fi
    "$venv/bin/python" -m pip install --disable-pip-version-check \
        -r "$app/requirements-cpu.txt" 'cyclonedds==0.10.2'
    if [[ -z ${CUP_MODEL:-} ]]; then
        "$venv/bin/python" "$app/download_model.py"
    fi
fi

default_python=$venv/bin/python
if $onnx && [[ ! -x $default_python ]]; then
    default_python=/usr/bin/python3
fi
model_python=$(resolve_python "${CUP_PYTHON:-$default_python}") ||
    fail 'не найден Python модели. Запустите setup.sh для CPU или укажите готовое окружение через CUP_PYTHON.'
if $onnx; then
    model_ready "$model_python" cv2 numpy ||
        fail 'Для ONNX на хосте нужны OpenCV и NumPy. Укажите готовое окружение через CUP_PYTHON.'
else
    model_ready "$model_python" torch ultralytics cv2 numpy ||
        fail 'В окружении модели отсутствует PyTorch, Ultralytics, OpenCV или NumPy.'
fi

urdf_name=g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf
urdf=${CUP_URDF:-}
if [[ -z $urdf ]]; then
    if [[ -r $HOME/$urdf_name ]]; then
        urdf="$HOME/$urdf_name"
    else
        mapfile -d '' -t urdfs < <(
            find "$workspace" -maxdepth 6 \
                \( -name .git -o -name build -o -name install -o -name tests -o -name fixtures -o -name .venv \) -prune \
                -o -type f -name "$urdf_name" -readable -print0 | sort -z
        )
        if (( ${#urdfs[@]} > 1 )); then
            printf '%s\n' "${urdfs[@]}" >&2
            fail 'найдено несколько URDF. Задайте CUP_URDF для вашего робота.'
        fi
        urdf=${urdfs[0]:-}
    fi
fi
[[ -r $urdf && -f $urdf ]] ||
    fail 'URDF не найден. Задайте CUP_URDF с путём к URDF вашего робота.'
urdf=$(realpath -e -- "$urdf")

sdk_candidates=("$HOME/unitree_sdk2_python" "$workspace/unitree_sdk2_python")
if [[ -n ${UNITREE_SDK:-} ]]; then
    sdk_candidates=("$UNITREE_SDK")
elif [[ ! -d $HOME/unitree_sdk2_python/unitree_sdk2py && ! -d $workspace/unitree_sdk2_python/unitree_sdk2py ]]; then
    for depth in 3 4; do
        while IFS= read -r -d '' package; do
            sdk_candidates+=("$(dirname -- "$package")")
        done < <(
            find "$workspace" -maxdepth "$depth" \
                \( -name .git -o -name build -o -name install -o -name .venv \) -prune \
                -o -type d -name unitree_sdk2py -print0 | sort -z
        )
    done
fi

telemetry_candidates=("${CUP_TELEMETRY_PYTHON:-$model_python}")
if [[ -z ${CUP_TELEMETRY_PYTHON:-} ]]; then
    telemetry_candidates+=(/usr/bin/python3)
fi
sdk=''
telemetry_python=''
for candidate_sdk in "${sdk_candidates[@]}"; do
    [[ -d $candidate_sdk/unitree_sdk2py ]] || continue
    for candidate in "${telemetry_candidates[@]}"; do
        if candidate=$(resolve_python "$candidate") && telemetry_ready "$candidate" "$candidate_sdk"; then
            sdk=$(realpath -e -- "$candidate_sdk")
            telemetry_python=$candidate
            break 2
        fi
    done
done
[[ -n $sdk ]] ||
    fail 'не удалось найти Unitree SDK и Python с Cyclone DDS. Проверьте UNITREE_SDK и CUP_TELEMETRY_PYTHON.'

tmp=$(mktemp "$app/.cup_detector.env.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
write_default() {
    printf 'if [[ -z ${%s:-} ]]; then export %s=%q; fi\n' "$1" "$1" "$2"
}
{
    printf '# Generated by setup.sh for this machine.\n'
    write_default CUP_PYTHON "$model_python"
    write_default CUP_URDF "$urdf"
    write_default UNITREE_SDK "$sdk"
    write_default CUP_TELEMETRY_PYTHON "$telemetry_python"
} > "$tmp"
bash -n "$tmp"
mv -f -- "$tmp" "$config"
printf 'Настройки сохранены в %s\n' "$config"
printf 'Модель: %s\nURDF: %s\nSDK: %s\nPython телеметрии: %s\n' \
    "$model_python" "$urdf" "$sdk" "$telemetry_python"
if ! $configure_only; then
    printf 'Активируйте окружение в своём терминале: source %q\n' "$venv/bin/activate"
fi
