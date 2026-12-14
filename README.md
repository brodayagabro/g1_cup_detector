# Детектор стаканов для Unitree G1

Детектор читает RGB-D из ROS 2 и выдаёт координаты стакана в JSONL.
По умолчанию используется YOLO11n-seg. Для рюмок и кружек доступна
[YOLOE-11s-seg с шестью классами на GPU робота](#yoloe-11s-seg-на-gpu-робота).
Для запуска нужны ROS 2 Humble, работающий драйвер RealSense на G1 и Unitree SDK2.
Команды выполняйте из корня проекта, если отдельно не указан другой каталог.

## 1. Настройте проект

Для CPU на WSL x86-64 и G1 ARM64 выполните:

```bash
bash setup.sh
```

Скрипт создаёт `.venv`, устанавливает PyTorch, зависимости модели и
Cyclone DDS, скачивает веса и сохраняет пути к Python, URDF и SDK в
`.cup_detector.env`. Если URDF или SDK находится в другом каталоге,
укажите `CUP_URDF` или `UNITREE_SDK` перед командой.

На Ubuntu 22.04 при ошибке `ensurepip` установите системный пакет
`sudo apt install python3.10-venv` и повторите `bash setup.sh`.
Для GPU в Docker перейдите сразу к разделу «GPU keks через ONNX Runtime».

<details>
<summary>Нативный PyTorch на Jetson Orin NX с JetPack 5.1.1 и CUDA 11.4</summary>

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
bash setup.sh --configure-only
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

## 2. Активируйте окружение

```bash
source .venv/bin/activate
```

Настройка выполняется один раз. В новом терминале достаточно активировать
окружение. Детектор подхватывает локальные пути из `.cup_detector.env`.

## 3. Проверьте привязку камеры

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

## 4. Запустите камеру и детектор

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
  enable_sync:=true align_depth.enable:=true publish_tf:=true \
  rgb_camera.color_profile:=640x480x15 depth_module.depth_profile:=640x480x15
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

`--probe` выдаёт число пикселей с валидной глубиной. `--once` выдаёт
одну строку JSON. Для непрерывного захвата запустите
`bash collect_acceptance.sh --live`. Остановка — `Ctrl+C`.
Для CUDA в PyTorch добавьте `--device 0`. Для ONNX на keks используйте
секцию ниже. На ARM64 с CPU модель по умолчанию
обрабатывает вход размером 256 пикселей. `--image-size` меняет размер
входа YOLO. Исходные кадры RGB-D сохраняют разрешение камеры.

При `status: detected` поле `xyz_m` содержит координаты видимой поверхности
стакана в метрах относительно `base_link` (`pelvis` в URDF). Рабочая зона по умолчанию `[0.29, -0.17, 0.11]` — `[0.47, 0.18, 0.285]` м.
Для своей зоны передайте `--zone-min X Y Z --zone-max X Y Z`:
```bash
./collect_acceptance.sh --live \
  --zone-min 0.29 -0.17 0 --zone-max 0.47 0.18 0.285
```
При нескольких подходящих стаканах приходит `multiple_cups` без координат.
Глубина берётся из нижних 15% рамки YOLO по всей её ширине.
Внутри этой полосы используются только пиксели маски объекта.
`no_depth` означает, что глубина не прошла проверку. При `stale_frame`
проверьте часы G1 и машины детектора, а также задержку доставки кадров.
Детектор выбирает ближайший по времени образец из истории телеметрии
пояса и допускает расхождение с кадром до 1 секунды. Для самого кадра
действует лимит в 1 секунду от съёмки до результата.

Если в `--live` пропадают синхронные кадры RGB-D, детектор выдаёт
`camera_unavailable` без координат и повторно запускает захват.
Проверьте настройки RealSense:

```bash
ros2 param get /camera/camera enable_sync
ros2 param get /camera/camera align_depth.enable
```

Для диагностики начните с RGB и глубины 640×480 при 15 кадрах/с,
как в команде запуска выше. Смена профиля требует перезапуска детектора.

### GPU keks через ONNX Runtime

Backend `onnx` запускает готовый образ `dustynv/onnxruntime:r35.3.1`
через NVIDIA Container Runtime. Контейнер получает RGB и возвращает рамки
и маски. Захват ROS, телеметрия и расчёт XYZ выполняются на хосте.
На keks уже есть этот образ, NVIDIA Container Runtime, OpenCV и NumPy.
Права на запуск `docker` нужны пользователю детектора.

Если ONNX-файла ещё нет, на машине с рабочим окружением PyTorch экспортируйте
веса один раз и скопируйте `models/yolo11n-seg-640.onnx` в каталог `models/`
копии проекта на G1:

```bash
source .venv/bin/activate
python download_model.py
python -m pip install onnx==1.16.2
python export_onnx.py
```

При первом развёртывании на G1 подключите ROS-окружение, как описано выше,
и выполните:

```bash
docker image inspect dustynv/onnxruntime:r35.3.1 --format '{{.Id}}'
bash setup.sh --onnx
```

`setup.sh --onnx` сохраняет пути к Python, SDK и URDF. Для этого можно
использовать системный Python keks. PyTorch нужен на машине экспорта.
Если проект на keks уже настроен, используйте существующую конфигурацию.

С работающим драйвером RealSense запустите:

```bash
./collect_acceptance.sh --probe
./collect_acceptance.sh --once --backend onnx
./collect_acceptance.sh --live --backend onnx
```

При запуске сообщение `ONNX Runtime: CUDAExecutionProvider` в stderr
подтверждает CUDA. Результаты JSONL выводятся в stdout.

При необходимости добавьте те же `--zone-min` и `--zone-max`, что для CPU.
Файл ONNX задаёт вход 640×640. Для другого размера передайте `--image-size`
скрипту экспорта, а путь к полученному файлу — через `--model` при запуске.

### YOLOE-11s-seg на GPU робота

Используйте `models/yoloe-11s-seg-six.onnx` с входом 640×640. В модель
при экспорте встроены шесть текстовых подсказок — `cup`, `coffee mug`,
`shot glass`, `transparent shot glass`, `plastic shot glass`, `drinking glass`.
На G1 достаточно того же Docker-образа и ROS-топиков, что для YOLO11n.
PyTorch, Ultralytics и MobileCLIP нужны только для экспорта на компьютере.

**1. Подготовьте файл на компьютере.** Если файл уже есть в `models/`,
сразу переходите к шагу 2. Git не хранит веса, а `setup.sh --onnx`
только настраивает пути.

<details>
<summary>Экспорт с нуля на Ubuntu 22.04 или WSL, x86-64</summary>

Запускайте из корня проекта в отдельном окружении Python 3.10.
Версия Ultralytics из штатного CPU-окружения проекта не поддерживает YOLOE.
Первый экспорт скачает веса YOLOE и текстовый энкодер MobileCLIP
в каталог `models/` (всего около 630 МБ).

```bash
python3.10 -m venv "$HOME/.venvs/g1-yoloe-export"
source "$HOME/.venvs/g1-yoloe-export/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.5.1+cpu torchvision==0.20.1+cpu
python -m pip install numpy==1.26.4 opencv-python==4.10.0.84 \
  ultralytics==8.3.200 onnx==1.17.0 \
  'https://github.com/ultralytics/CLIP/archive/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40.zip'
(cd models && python ../export_onnx.py --yoloe)
deactivate
```

Список подсказок задаёт `YOLOE_PROMPTS` в [onnx_detector.py](onnx_detector.py).
После его изменения повторите экспорт и перенесите обновлённый файл и декодер.

</details>

**2. Перенесите модель с компьютера.** В примере `keks` — SSH-алиас G1,
а `cv_cup_detector/g1_cup_detector` — каталог проекта относительно домашней
директории пользователя на роботе. Выполняйте команды в Bash из корня проекта
на компьютере.

На G1 нужна версия [onnx_detector.py](onnx_detector.py) с поддержкой
`YOLOE_PROMPTS`. Если код уже обновлён, перенесите только веса.

```bash
robot=keks
project=cv_cup_detector/g1_cup_detector
model=models/yoloe-11s-seg-six.onnx
ssh "$robot" "cd '$project' && mkdir -p models"
scp "$model" "$robot:$project/models/"
sha256sum "$model" | ssh "$robot" "cd '$project' && sha256sum -c -"
```

Дождитесь `OK` при проверке контрольной суммы.

<details>
<summary>Если код есть только на компьютере — пробный запуск без изменения Git-копии на G1</summary>

Вместо команд шага 2 скопируйте код и модель в отдельный каталог на G1.
Команды предполагают, что основной проект на роботе уже настроен.
Настройки Python, SDK и URDF берутся из его локального файла.

```bash
ssh keks 'mkdir -p ~/g1-yoloe-test/models'
scp -p ./*.py collect_acceptance.sh setup.sh keks:g1-yoloe-test/
scp models/yoloe-11s-seg-six.onnx keks:g1-yoloe-test/models/
sha256sum models/yoloe-11s-seg-six.onnx | ssh keks 'cd ~/g1-yoloe-test && sha256sum -c -'
```

В шаге 3 после подключения к роботу замените команду `cd` на эти две строки.

```bash
source ~/cv_cup_detector/g1_cup_detector/.cup_detector.env
cd ~/g1-yoloe-test
```

</details>

**3. Проверьте запуск на G1.** Оставьте драйвер RealSense из раздела 4
запущенным. Во втором терминале подключитесь к роботу и выполните команды
ниже. Для первой проверки поставьте в рабочую зону один стакан. Границы
в примере заданы в метрах относительно `pelvis`. Подберите их под свой стол.

```bash
ssh keks
```

```bash
cd ~/cv_cup_detector/g1_cup_detector
source /opt/ros/humble/setup.bash
source ~/ros2_humble/ros2-linux/setup.bash
source ~/unitree_ros2/setup.sh
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0
docker image inspect dustynv/onnxruntime:r35.3.1 --format '{{.Id}}'
if [ ! -s .cup_detector.env ]; then bash setup.sh --onnx; fi

./collect_acceptance.sh --probe
./collect_acceptance.sh --once --backend onnx \
  --model models/yoloe-11s-seg-six.onnx --confidence 0.40 \
  --zone-min 0.20 -0.50 -0.50 --zone-max 0.47 0.50 0.285
```

Проверьте строку `ONNX Runtime: CUDAExecutionProvider` в stderr.
После `labels=` должны быть перечислены все шесть классов. Если видны только
`cup` и `wine glass`, проверьте путь к модели. Если список отсутствует,
обновите `onnx_detector.py` на G1.

**4. Запустите непрерывную детекцию** в том же терминале на G1.

```bash
./collect_acceptance.sh --live --backend onnx \
  --model models/yoloe-11s-seg-six.onnx --confidence 0.40 \
  --zone-min 0.20 -0.50 -0.50 --zone-max 0.47 0.50 0.285
```

При `detected` смотрите поля `label`, `confidence` и `xyz_m`. Если несколько
подсказок описывают один предмет и рамки перекрываются с IoU выше 0,70,
остаётся рамка с наибольшей уверенностью и её маска. Рюмка может получить
метку `cup`. Два разных стакана с подходящей глубиной внутри зоны дают
`multiple_cups` без `xyz_m`. Поле `detected_2d` показывает число рамок
после удаления дублей, до проверки глубины и зоны. При `outside_zone`
проверьте границы зоны, при `no_depth` — поле `depth_rejections`.
У прозрачной посуды камера иногда измеряет расстояние до стола сквозь стекло.

Для остановки нажмите `Ctrl+C`. Чтобы вернуться к YOLO11n-seg, укажите
`--model models/yolo11n-seg-640.onnx` в той же команде. В основной копии
проекта этот файл должен быть подготовлен по инструкции выше.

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

## Ограничение метода

Метод рассчитан на стаканы, стоящие вертикально на столе. Для распознавания
камере должен быть виден верхний край стакана (горлышко).

## Для разработчиков

### Ветки

| Ветка | Содержимое |
| --- | --- |
| `main` | Ветка по умолчанию на GitHub. В ней лежит начальный README. |
| `codex/g1-cup-detector` | Рабочая ветка с детектором, инструкциями и тестами. Используйте её для разработки и запуска на G1. |

После нового клонирования переключитесь на рабочую ветку этой командой.

```bash
git switch --track origin/codex/g1-cup-detector
```

Держите рабочую копию на G1 на той же ветке. Опубликованные изменения
забирайте командой `git pull --ff-only`.

### Как проходит кадр

Драйвер RealSense публикует RGB, выровненную глубину и `CameraInfo`.
Захват передаёт синхронные кадры Python-процессу. Для YOLO11n-seg декодер
оставляет классы `cup` и `wine glass`. Для YOLOE-11s-seg он использует все
шесть встроенных подсказок и удаляет дубли между классами.
По пикселям маски в нижних 15% рамки детектор выбирает глубину
и вычисляет 3D-точку. Затем применяет
преобразование камеры, кинематику из URDF и позу пояса на момент кадра.
Результат выходит в stdout в формате JSONL. При `detected` поле `xyz_m`
содержит точку поверхности стакана в метрах относительно `base_link`
(`pelvis` в URDF).

### Карта файлов

| Файл | Назначение |
| --- | --- |
| [`setup.sh`](setup.sh) | Настраивает окружение и записывает локальные пути к Python, Unitree SDK2 и URDF в `.cup_detector.env`. |
| [`collect_acceptance.sh`](collect_acceptance.sh) | Точка запуска. `--probe` проверяет RGB-D, `--once` выдаёт один результат, `--live` запускает непрерывный детектор. |
| [`ros_rgbd_capture.py`](ros_rgbd_capture.py) | Подписывается на три ROS-топика камеры, синхронизирует кадры и берёт заводское преобразование между оптическими кадрами из TF. |
| [`capture.cpp`](capture.cpp), [`build-g1-capture.sh`](build-g1-capture.sh) | Альтернативный захват RealSense напрямую по USB и сборка программы `capture_diagnostics`. Выбирается через `CUP_CAPTURE`. |
| [`rgbd.py`](rgbd.py) | Читает бинарные форматы захвата `G1RGBD02` (выровненная глубина из ROS) и `G1RGBD01` (облако точек из USB-захвата). При непрерывной обработке хранит последний непрочитанный кадр. |
| [`detector.py`](detector.py) | Запускает YOLO через PyTorch и возвращает класс, уверенность, рамку и маску в общем для двух режимов формате. |
| [`onnx_detector.py`](onnx_detector.py) | Запускает ONNX Runtime с CUDA в Docker. Меняет размер RGB на входе модели и возвращает рамки и маски в координатах исходного кадра. |
| [`live_cup.py`](live_cup.py) | Ведёт цикл детекции, проверяет свежесть кадра и позы, переподключает захват при обрыве и печатает JSONL. |
| [`depth.py`](depth.py) | Выбирает пиксель и медианную глубину по маске стакана, отбрасывает измерения с недостатком данных или большим разбросом. |
| [`localize.py`](localize.py) | Переводит пиксель с глубиной в 3D-точку, применяет преобразование до базы робота и проверяет рабочую зону. |
| [`g1_geometry.py`](g1_geometry.py) | Вычисляет преобразования по URDF и углам суставов пояса G1. |
| [`waist_live.py`](waist_live.py) | Читает `rt/lf/lowstate` через Unitree SDK2 и сохраняет короткую историю позы пояса. |
| [`download_model.py`](download_model.py), [`models/yolo11n-seg.metadata.json`](models/yolo11n-seg.metadata.json) | Скачивают веса `.pt` и задают источник и контрольную сумму для их проверки. |
| [`export_onnx.py`](export_onnx.py) | Экспортирует YOLO11n-seg в ONNX. С `--yoloe` встраивает шесть подсказок в YOLOE-11s-seg. |
| [`calibration/keks.json`](calibration/keks.json) | Измеренное преобразование для крепления камеры keks. Подключается явно через `--calibration`. |
| [`tests/test_service.py`](tests/test_service.py), [`tests/test_onnx_detector.py`](tests/test_onnx_detector.py) | Проверяют работу с RGB-D, выбор глубины и позы, пересчёт координат и декодирование рамок и масок ONNX. |
| [`NOTICE.md`](NOTICE.md), [`LICENSE`](LICENSE) | Описывают происхождение компонентов и применимые условия лицензирования. |

### Зависимости и проверка

| Режим | Что требуется |
| --- | --- |
| ROS-захват | ROS 2 Humble, системный Python с NumPy, `rclpy`, `message_filters`, `sensor_msgs` и `tf2_ros`, запущенный `realsense2_camera`. |
| Координаты в системе G1 | Unitree SDK2 Python, Cyclone DDS и URDF конкретной комплектации робота. Эти пути задаются при настройке проекта. |
| PyTorch на CPU | [`requirements.txt`](requirements.txt) задаёт NumPy, OpenCV и Ultralytics. [`requirements-cpu.txt`](requirements-cpu.txt) добавляет совместимые сборки PyTorch и Torchvision для x86-64 и ARM64. `bash setup.sh` создаёт `.venv` и устанавливает зависимости CPU-режима. |
| ONNX на GPU keks | NumPy и OpenCV на хосте, Docker с NVIDIA Container Runtime и локальный образ `dustynv/onnxruntime:r35.3.1`. Для настройки путей используйте `bash setup.sh --onnx`. |
| Экспорт ONNX | PyTorch, Ultralytics, пакет `onnx` и исходные веса `.pt` на машине экспорта. Для YOLOE дополнительно нужны CLIP и MobileCLIP. См. [экспорт YOLOE](#yoloe-11s-seg-на-gpu-робота). |
| Прямой USB-захват | `g++`, заголовки и библиотека `librealsense2`. |

`.venv/`, `.cup_detector.env` и файлы `models/*.pt`, `models/*.ts`, `models/*.onnx`
хранятся локально. Требования и скрипты воспроизводят окружение, а веса
скачиваются или экспортируются отдельно.

В подготовленном окружении запустите модульные тесты.

```bash
python -m unittest discover -s tests -v
```

Модульные тесты запускаются без камеры и робота. При проверке на keks
`./collect_acceptance.sh --probe` проверяет источник RGB-D, а
`./collect_acceptance.sh --once --backend onnx` проверяет полный проход
от камеры до JSONL.
