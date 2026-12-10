# Детектор стаканов для Unitree G1

Детектор читает RGB-D из ROS 2, находит стакан с помощью YOLO11n-seg
и выдаёт его координаты в JSONL.
Для запуска нужны ROS 2 Humble, работающий драйвер RealSense на G1 и Unitree SDK2.
Команды выполняйте из корня проекта, если отдельно не указан другой каталог.

## 1. Создайте окружение

На Linux x86-64, включая WSL, для запуска на CPU:

```bash
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
```

В Ubuntu 22.04 для создания окружения нужен системный пакет `python3.10-venv`.
Если команда сообщает об отсутствии `ensurepip`, установите его через
`sudo apt install python3.10-venv` и повторите создание окружения.
Для Jetson с JetPack 5.1.1 используйте сворачиваемый раздел ниже.

## 2. Установите зависимости и скачайте веса

В активированном окружении на x86-64:

```bash
python -m pip install -r requirements-cpu.txt 'cyclonedds==0.10.2'
python download_model.py
```

<details>
<summary>Jetson Orin NX с JetPack 5.1.1 и CUDA 11.4</summary>

Для PyTorch NVIDIA на этой версии JetPack нужен отдельный Python 3.8.
На keks системный Python 3.10 используется для ROS и телеметрии.
Если `python3.8` ещё нет, его можно установить отдельно через
[uv](https://docs.astral.sh/uv/guides/install-python/), затем создать обычную
`.venv` командой `"$(uv python find 3.8.20)" -m venv .venv` после
`uv python install 3.8.20`.
Сборка Torchvision использует CUDA 11.4 и GCC 10, которые уже есть на keks.
[JetPack 5.1.1](https://developer.nvidia.com/embedded/jetpack-sdk-511) · [Сборки PyTorch и версии Torchvision](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048)

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install 'setuptools>=65,<70' wheel 'numpy==1.24.4'
torch_wheel='https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl'
python -m pip install "$torch_wheel"
CC=/usr/bin/gcc-10 CXX=/usr/bin/g++-10 CUDA_HOME=/usr/local/cuda-11.4 \
  FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.7 BUILD_VERSION=0.15.1 MAX_JOBS=2 \
  TORCHVISION_USE_FFMPEG=0 TORCHVISION_USE_VIDEO_CODEC=0 \
  python -m pip install --no-build-isolation --no-deps \
  https://github.com/pytorch/vision/archive/refs/tags/v0.15.1.tar.gz
python -m pip install 'numpy==1.24.4' 'opencv-python==4.10.0.84' 'ultralytics==8.3.40'
python -m pip check
python download_model.py
```

Проверьте CUDA и операцию NMS перед запуском с `--device 0`.

```bash
python - <<'PY'
import torch
import torchvision

assert torch.cuda.is_available(), 'CUDA недоступна'
boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], device='cuda')
scores = torch.tensor([0.9], device='cuda')
assert torchvision.ops.nms(boxes, scores, 0.5).tolist() == [0]
print(torch.cuda.get_device_name(0), '— CUDA и NMS работают')
PY
```

</details>

## 3. Выполните setup

```bash
bash setup.sh
```

Скрипт выбирает Python из `.venv`, находит URDF и Unitree SDK и сохраняет
абсолютные пути в `.cup_detector.env`. Для телеметрии он выбирает ту же
`.venv`, если в ней доступен Cyclone DDS, или системный Python.
Детектор читает этот файл автоматически. Если `setup.sh` не нашёл нужный
файл, передайте путь явно, например `CUP_URDF=../robot.urdf bash setup.sh`.

## 4. Проверьте привязку камеры

Штатный запуск использует геометрию `g1_palm_detector`.
Положение крепления `d435_link` берётся из URDF, углы пояса —
из телеметрии G1, а заводское преобразование между оптическими кадрами
глубины и RGB — из `/tf_static` драйвера RealSense. Для каждого
кадра эта цепочка переводит точку в `pelvis`. В JSON этот
режим помечен как `transform_source: urdf_nominal`.
Шахматная доска и JSON для этого режима не нужны. Точность привязки
зависит от совпадения реального крепления с URDF.

Для отдельного прогона с измеренным креплением можно явно передать
`--calibration calibration/keks.json`. Этот файл относится
к конкретной камере и креплению keks.

## 5. Запустите камеру и детектор

### На G1

Используйте установленный ROS-пакет `realsense2_camera`. На keks он уже
установлен. В SSH-терминале подключите ROS и запустите драйвер:

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_humble/ros2-linux/setup.bash
source ~/unitree_ros2/setup.sh
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0

ros2 launch realsense2_camera rs_launch.py \
  camera_namespace:=camera camera_name:=camera \
  enable_color:=true enable_depth:=true \
  enable_sync:=true align_depth.enable:=true publish_tf:=true
```

Два скрипта в `~` относятся к окружению keks. На другом G1 используйте
его ROS-окружение. Если драйвер уже запущен с этими настройками,
переходите к проверке потока.

### На машине с детектором

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0
bash collect_acceptance.sh --probe
bash collect_acceptance.sh --once
```

Используйте тот же `ROS_DOMAIN_ID`, что у драйвера. Детектор читает
`/camera/camera/color/image_raw`,
`/camera/camera/aligned_depth_to_color/image_raw`,
`/camera/camera/aligned_depth_to_color/camera_info` и оптический TF камеры.

`--probe` выдаёт число пикселей с валидной глубиной. `--once` обрабатывает
один кадр. Для непрерывного захвата запустите
`bash collect_acceptance.sh --live`. Остановка — `Ctrl+C`.
Для GPU добавьте `--device 0`.

При `status: detected` поле `xyz_m` содержит координаты видимой поверхности
стакана в метрах относительно `base_link` (`pelvis` в URDF). Как в palm,
рабочая зона по умолчанию `[0.29, -0.17, 0.11]` — `[0.47, 0.18, 0.285]` м.
Для своей зоны передайте `--zone-min X Y Z --zone-max X Y Z`.
При нескольких подходящих стаканах приходит `multiple_cups` без координат.
`no_depth` означает, что глубина не прошла проверку. При `stale_frame`
проверьте часы G1 и машины детектора, а также задержку доставки кадров.

<details>
<summary>Прямой USB-захват</summary>

На Ubuntu 22.04 с ROS 2 Humble проверьте `dpkg-query -W ros-humble-librealsense2`.
Если пакета нет, установите его из APT-репозитория ROS 2:

```bash
sudo apt update
sudo apt install g++ pkg-config ros-humble-librealsense2
```

На Ubuntu 20.04 с ROS Noetic используется `ros-noetic-librealsense2`.
[Инструкция RealSense по пакетам ROS](https://github.com/realsenseai/realsense-ros#installation-on-ubuntu)

```bash
bash build-g1-capture.sh
./capture_diagnostics --list
CUP_CAPTURE="$PWD/capture_diagnostics" bash collect_acceptance.sh --live
```

Для прямого захвата нужна свободная камера. Когда её держит штатный видеосервис
G1, доступен `--manage-video` с интерактивным SSH и `sudo`.

</details>
