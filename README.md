# Детектор стаканов для Unitree G1

## Запуск ноды

Для уже настроенного и собранного проекта на **keks** откройте два терминала
на роботе без активной Conda или `.venv`. При первом развёртывании начните
с [настройки и проверки](#1-запустите-камеру).

### Запуск ноды камеры

**Терминал 1.** Запустите RealSense и оставьте терминал открытым.
Если камера уже публикует RGB и выровненную глубину, переходите к терминалу 2.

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

### Запуск ноды детекции рюмки

**Терминал 2.** Запустите YOLOE на GPU Jetson через ONNX Runtime.

```bash
cd ~/cv_cup_detector/g1_cup_detector
source /opt/ros/humble/setup.bash
source ~/ros2_humble/ros2-linux/setup.bash
source ~/unitree_ros2/setup.sh
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0
source install/local_setup.bash

ros2 launch g1_cup_detector cup.launch.py backend:=onnx
```

Поставьте одну рюмку в рабочую зону. Чтобы посмотреть координаты в метрах
относительно `base_link`, выполните `ros2 topic echo /cv/cup_pose` в третьем
терминале с тем же окружением ROS 2. Для остановки детектора нажмите
`Ctrl+C` в терминале 2. Камера продолжит работать.

## Подготовка к первому запуску

Детектор получает цветное изображение и глубину RealSense через ROS 2.
Нода публикует координаты одного стакана в `/cv/cup_pose` в метрах относительно
`base_link` (`pelvis` в URDF). Для отладки есть отдельный режим с выводом JSON.

Все команды выполняйте на роботе. [Сборка пакета](#3-запустите-ноду-ros-2)
описана в шаге 3.

| Режим | Модель | Что распознаёт |
| --- | --- | --- |
| [CPU · PyTorch](#cpu) | YOLO11n-seg | Стаканы и бокалы, классы `cup` и `wine glass` |
| [GPU · ONNX Runtime](#gpu) | YOLOE-11s-seg | Стаканы, кружки и рюмки по шести текстовым подсказкам |

**Для Jetson готовая модель YOLOE входит в репозиторий.** Файл
[`models/yoloe-11s-seg-six.onnx`](models/yoloe-11s-seg-six.onnx) занимает
около 39 МиБ. Модель загружается вместе с рабочей веткой через Git.
Скачивать MobileCLIP, устанавливать PyTorch и экспортировать модель на роботе
не требуется.

## 1. Запустите камеру

Выполните [команды для терминала 1](#запуск-ноды-камеры) и оставьте камеру
включённой. Скрипты в `~` относятся к конфигурации keks. На другом G1
используйте его окружение ROS 2 Humble.

## 2. Проверьте поток камеры

**Терминал 2.** Откройте корень проекта. Если путь отличается, измените
первую строку. Здесь же собирайте пакет и запускайте детектор.

```bash
cd ~/cv_cup_detector/g1_cup_detector
source /opt/ros/humble/setup.bash
source ~/ros2_humble/ros2-linux/setup.bash
source ~/unitree_ros2/setup.sh
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0

./collect_acceptance.sh --probe
```

Проверьте, что в JSON есть `"frames": 1` и положительное число в
`valid_depth_points`. Для этой проверки модель не нужна. Если кадра нет,
проверьте терминал 1 и `ROS_DOMAIN_ID` в обоих терминалах.

## 3. Запустите ноду ROS 2

**На Jetson с GPU** по умолчанию запускается YOLOE-11s-seg на шесть классов.
Камера из шага 1 должна работать. Нужны ROS 2 Humble, `colcon`,
`ament_cmake`, Python 3.10, Unitree SDK2 Python, URDF робота, NumPy и OpenCV.
Для GPU также нужны Docker с NVIDIA Container Runtime и готовый образ
`dustynv/onnxruntime:r35.3.1`.

**Первая настройка и сборка.** В терминале 2 из корня проекта, без активной
Conda или `.venv`, выполните команды ниже. Скрипт найдёт Python, SDK и URDF
и запишет пути в `.cup_detector.env`. Для CPU замените `bash setup.sh --onnx`
на `bash setup.sh` до сборки. Скрипт для CPU создаст `.venv` и скачает веса.

```bash
bash setup.sh --onnx
colcon build --symlink-install --packages-select g1_cup_detector
```

**Обновление с версии до переноса кода в `src/`.** Остановите ноду и один раз
повторите команду `colcon build` из блока выше, чтобы обновить путь к
`src/cup_node.py`. Если окружение уже настроено, повторять `setup.sh` не нужно.

**Запуск на GPU.** Если пакет уже собран, в новом терминале подключите
окружение ROS из шага 2, затем выполните эти две команды из корня проекта.

```bash
source install/local_setup.bash
ros2 launch g1_cup_detector cup.launch.py
```

**Запуск на CPU** с YOLO11n-seg после настройки для CPU выполняется так.

```bash
source install/local_setup.bash
ros2 launch g1_cup_detector cup.launch.py backend:=pytorch
```

Нода `/cup_detector` сама подключается к трём топикам RealSense, читает
углы пояса и запускает модель. Отдельно запускать `collect_acceptance.sh --live`
не требуется. Ctrl+C останавливает детектор и чтение пояса. Драйвер камеры
остаётся запущенным.

**Проверка результата.** В третьем терминале с тем же окружением ROS и
`ROS_DOMAIN_ID` выполните команды ниже. Поставьте один стакан в рабочую зону.

```bash
ros2 topic info /cv/cup_pose
ros2 topic echo /cv/cup_pose --once
```

Топик `/cv/cup_pose` имеет тип `geometry_msgs/msg/PointStamped`.
В полях `point.x`, `point.y`, `point.z` приходят координаты точки видимой
поверхности стакана в метрах относительно `base_link` (`pelvis` в URDF).
Поле `header.stamp` содержит время съёмки RGB-кадра. Ориентация не передаётся.

Если у вас уже есть подписчик для предыдущей версии, смените тип сообщения
на `PointStamped` и читайте координаты из `msg.point`. Имя топика сохранилось.

Нода публикует только свежие результаты со статусом `detected`, когда в зоне
ровно один подходящий стакан. При потере объекта, неоднозначности или
плохой глубине новые сообщения не выходят. Предыдущая точка не повторяется.
В этом случае `echo --once` продолжит ждать. Причины описаны ниже в разделах
об ошибках и статусах ноды.
Для непрерывного просмотра координат уберите `--once`.

**Параметры запуска.** Пример с порогом уверенности и границами рабочей
зоны по умолчанию в метрах. Задавайте границы тройками дробных чисел.

```bash
ros2 launch g1_cup_detector cup.launch.py confidence:=0.40 \
  zone_min:="[0.20, -0.50, -0.50]" zone_max:="[0.47, 0.50, 0.285]"
```

По умолчанию крепление камеры берётся из URDF. Для измеренного крепления keks
можно добавить `calibration:=calibration/keks.json`. Для других весов укажите
`model:=/полный/путь/к/модели.onnx`. Список аргументов доступен через
`ros2 launch g1_cup_detector cup.launch.py --show-args`.

### Ошибки в `/cv/error`

Если `/cv/cup_pose` молчит, откройте в отдельном терминале с тем же
окружением ROS 2 поток ошибок всех нод компьютерного зрения.

```bash
ros2 topic echo /cv/error
```

Детектор стаканов публикует сообщения типа `std_msgs/msg/String` с префиксом
`cup_detector: ` в поле `data`. Например, `cup_detector: stale_frame`.
В терминале ноды эти же ошибки видны с уровнем `ERROR`.
В таблице приведён текст после префикса.

| Сообщение | Что произошло |
| --- | --- |
| `stale_frame` | RGB-кадр старше 1 с или его метка времени в будущем. Проверьте задержку инференса и синхронизацию часов. |
| `stale_pose` | Последняя телеметрия пояса расходится с текущим временем более чем на 1 с или нет замера в пределах 1 с от кадра. Проверьте поток `rt/lf/lowstate`. |
| `invalid_pose` | В последнем замере или замере для кадра режим G1 отличается от ожидаемого (`mode_machine = 5`, `mode_pr = 0`). |
| `Missing depth-to-color TF` | После готовности модели прошло более 5 с. Для первого кадра не удалось получить преобразование из оптической системы глубины в RGB. Проверьте `/tf_static` и `publish_tf:=true`. |
| `No synchronized RGB, aligned depth and CameraInfo` | Более 5 с нет нового синхронизированного набора RGB, выровненной глубины и `CameraInfo`. Проверьте три топика камеры и выравнивание глубины. |
| `Invalid cup coordinates in base_link` | Система координат отличается от `base_link`, число координат отличается от трёх или среди них есть `NaN` или бесконечность. |
| `error` | Процесс детекции сообщил о сбое. Подробности смотрите в терминале запуска. |
| `Cup detector exited with code <код>` | Процесс детекции завершился. Проверьте предшествующие строки в терминале, устраните причину и перезапустите ноду. |

При других сбоях нода может передать текст исключения, например при смене
профиля камеры. Если одна и та же причина повторяется подряд, нода выводит
её не чаще одного раза в 5 с. Это ограничение действует и для статусов ниже.

### Статусы только в терминале ноды

Эти сообщения выводятся с уровнем `INFO`. Они не попадают в `/cv/error`
и не вызывают публикацию координат в `/cv/cup_pose`.

| Сообщение | Что означает |
| --- | --- |
| `Detector ready, waiting for RGB-D` | Модель готова принимать кадры. Так отображается внутренний статус `ready`. |
| `no_cup` | В кадре нет объекта подходящего класса с достаточной уверенностью. |
| `no_depth` | Модель нашла объект, но не удалось получить надёжную глубину. Причину можно уточнить по полю `depth_rejections` в режиме JSON. |
| `outside_zone` | Измеренная точка вне рабочей зоны. Проверьте параметры `zone_min` и `zone_max`. |
| `multiple_cups` | В рабочей зоне несколько подходящих предметов. Оставьте один. |
| `waist_moving` | Скорость хотя бы одного сустава пояса по модулю превышает 0,08 рад/с. Дождитесь остановки корпуса. |

При `detected` нода публикует проверенные координаты в `/cv/cup_pose`.
Отдельной строки `detected` в терминале ноды нет. Статус `camera_unavailable`
относится к запуску через `collect_acceptance.sh --live` из шага 4.

## 4. Диагностика через командную строку

Этот режим нужен, если хотите видеть JSON для каждого кадра, включая причины
отклонения. Сначала остановите ноду. Если окружение уже подготовлено на шаге 3,
пропустите повторную настройку и начните с проверки одного кадра.

Для обоих режимов нужны Python 3.10, Unitree SDK2 Python и URDF вашего G1.
Поставьте в рабочую зону один стакан.
Для остановки непрерывного запуска нажмите `Ctrl+C`.

<a id="cpu"></a>
### CPU

**Первая настройка.** Нужен интернет. Скрипт создаёт `.venv`, устанавливает зависимости
PyTorch и Cyclone DDS, скачивает `models/yolo11n-seg.pt` и записывает пути
к Python, SDK и URDF в `.cup_detector.env`.

```bash
bash setup.sh
source .venv/bin/activate
```

**Проверьте один кадр.**

```bash
./collect_acceptance.sh --once --backend pytorch --device cpu \
  --confidence 0.40 --zone-min 0.20 -0.50 -0.50 --zone-max 0.47 0.50 0.285
```

**Запустите непрерывную детекцию.**

```bash
./collect_acceptance.sh --live --backend pytorch --device cpu \
  --confidence 0.40 --zone-min 0.20 -0.50 -0.50 --zone-max 0.47 0.50 0.285
```

На ARM64 модель по умолчанию получает вход размером 256 пикселей.
Для проверки мелких предметов можно добавить `--image-size 640`.
Обработка на CPU может замедлиться. При повторном запуске достаточно
активировать `.venv` после шага 2 и выполнить команду с `--live`.

<a id="gpu"></a>
### GPU через ONNX Runtime

**Получите готовую модель.** Если проект уже установлен, обновите текущую
ветку из корня проекта. Сразу после клонирования достаточно проверить
наличие файла командой `ls`.

```bash
git pull --ff-only
ls -lh models/yoloe-11s-seg-six.onnx
```

**Первая настройка.** Для GPU нужны NumPy и OpenCV на хосте, Docker,
NVIDIA Container Runtime, права на запуск контейнеров и образ
`dustynv/onnxruntime:r35.3.1`. На keks они уже есть. Проверьте образ и
настройте пути к Python, SDK и URDF.

```bash
docker image inspect dustynv/onnxruntime:r35.3.1 --format '{{.Id}}'
bash setup.sh --onnx
```

После получения кода, модели и Docker-образа детектор работает без интернета.

**Проверьте один кадр.**

```bash
./collect_acceptance.sh --once --backend onnx \
  --model models/yoloe-11s-seg-six.onnx --confidence 0.40 \
  --zone-min 0.20 -0.50 -0.50 --zone-max 0.47 0.50 0.285
```

В строке запуска должны быть `CUDAExecutionProvider`, `input=[640, 640]`
и шесть меток после `labels=` — `cup`, `coffee mug`, `shot glass`,
`transparent shot glass`, `plastic shot glass`, `drinking glass`.

**Запустите непрерывную детекцию.**

```bash
./collect_acceptance.sh --live --backend onnx \
  --model models/yoloe-11s-seg-six.onnx --confidence 0.40 \
  --zone-min 0.20 -0.50 -0.50 --zone-max 0.47 0.50 0.285
```

При повторном запуске после шага 2 достаточно команды с `--live`.
Сохраняйте параметр `--model`. Без него программа выберет YOLO11n-seg.
Размер входа задаётся при экспорте, поэтому `--image-size` в режиме ONNX
не используется.

## 5. Как читать результат и диагностировать ошибки

При `"status": "detected"` поле `label` содержит класс, `confidence` —
уверенность модели, `xyz_m` — координаты видимой поверхности стакана
в порядке X, Y, Z. Рюмка может получить метку `cup`.

Параметры `--zone-min` и `--zone-max` в примерах задают границы зоны
в метрах относительно `pelvis`. Подберите их под свой стол. Если убрать
оба параметра, используются границы от `[0.29, -0.17, 0.11]` до
`[0.47, 0.18, 0.285]` м.

| Сообщение | Что проверить |
| --- | --- |
| `ONNX model not found` | Проверьте `--model`, [ветку проекта](#ветки) и результат `git pull --ff-only`. Если модель удалена локально, восстановите отсутствующий файл командой `git restore -- models/yoloe-11s-seg-six.onnx`. |
| `ensurepip is not available` | Установите `sudo apt install python3.10-venv` и повторите команду, которая завершилась ошибкой. |
| `camera_unavailable` | Проверьте драйвер в терминале 1 и повторите `--probe`. В режиме `--live` захват переподключается автоматически. |
| `no_cup` | Ни один из разрешённых классов не прошёл порог. Проверьте видимость объекта и `--confidence`. |
| `no_depth` | Модель нашла объект, но глубина отклонена. Причину показывает `depth_rejections`. |
| `outside_zone` | Точка вне заданных границ. Проверьте `--zone-min` и `--zone-max`. |
| `multiple_cups` | В зоне несколько подходящих предметов. Оставьте один, чтобы получить `xyz_m`. |
| `stale_frame` или `stale_pose` | Проверьте задержку обработки кадра и доступность телеметрии пояса. Лимит возраста кадра и расхождения времени позы с кадром — 1 с. |

## Привязка камеры к роботу

По умолчанию детектор берёт положение `d435_link` из URDF, углы пояса —
из телеметрии G1, а преобразование между оптическими кадрами глубины и RGB —
из `/tf_static` драйвера RealSense. В JSON этот режим помечен как
`transform_source: urdf_nominal`. Шахматная доска для запуска не нужна.

Если пути к URDF и SDK не определились автоматически, задайте `CUP_URDF`
и `UNITREE_SDK` перед повторным запуском выбранного режима `setup.sh`.
Для измеренного крепления keks можно явно добавить
`--calibration calibration/keks.json` к команде детекции. Файл относится
к конкретной камере и её креплению.

## Ограничение метода

Метод рассчитан на стаканы, стоящие вертикально на столе. Для распознавания
камере должен быть виден верхний край стакана (горлышко). У прозрачной
посуды камера иногда измеряет расстояние до стола сквозь стекло.

## Для разработчиков

### Ветки

| Ветка | Содержимое |
| --- | --- |
| `main` | Основная ветка проекта для сборки и запуска на G1. |
| `codex/g1-cup-detector` | Ветка разработки и проверки изменений перед слиянием в `main`. |

Проверьте текущую ветку командой `git branch --show-current`. Для обновления
выбранной ветки на G1 выполните `git pull --ff-only` после публикации изменений.

### Экспорт YOLOE

Повторный экспорт нужен при замене весов или изменении списка подсказок
`YOLOE_PROMPTS` в [src/onnx_detector.py](src/onnx_detector.py). Команда ниже заменяет
отслеживаемый Git файл `models/yoloe-11s-seg-six.onnx`.

```bash
python3.10 download_model.py --yoloe --export
```

Загрузчик получает `yoloe-11s-seg.pt` и `mobileclip_blt.ts` из
[релиза Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
(около 630 МБ), проверяет SHA-256 и повторно использует проверенные файлы.
Для загрузки только исходных весов опустите `--export`. При необходимости
скрипт создаёт `.venv-yoloe` с Ultralytics 8.3.200. После проверки добавляйте
обновлённую модель в тот же коммит, что и изменения подсказок.

### Как проходит кадр

Детектор синхронизирует три топика RealSense и получает оптическое
преобразование камеры из TF.

- `/camera/camera/color/image_raw`
- `/camera/camera/aligned_depth_to_color/image_raw`
- `/camera/camera/aligned_depth_to_color/camera_info`

В режиме ONNX контейнер обрабатывает RGB и возвращает рамки и маски.
Захват ROS, телеметрия и расчёт XYZ выполняются на хосте. Для YOLO11n-seg декодер
оставляет классы `cup` и `wine glass`. Для YOLOE-11s-seg он использует все
шесть встроенных подсказок. При пересечении рамок с IoU выше 0,70
остаётся наиболее уверенная детекция с её маской. Поле `detected_2d`
содержит число рамок после удаления дублей и до фильтрации по глубине и зоне.
По пикселям маски в нижних 15% рамки детектор выбирает глубину
и вычисляет 3D-точку. Затем применяет
преобразование камеры, кинематику из URDF и позу пояса на момент кадра.
В режиме командной строки результат выходит в stdout в формате JSONL.
При `detected` поле `xyz_m`
содержит точку поверхности стакана в метрах относительно `base_link`
(`pelvis` в URDF).

### Карта файлов

Скрипты настройки и запуска выполняйте из корня проекта. Код ROS-ноды
находится в [src/cup_node.py](src/cup_node.py).

```text
g1_cup_detector/
├── src/                   # Нода, захват RGB-D, детекция и расчёт координат
├── launch/                # Запуск ROS 2 через cup.launch.py
├── models/                # Веса моделей и метаданные
├── calibration/           # Калибровка крепления камеры
├── requirements/          # Зависимости Python для CPU и экспорта ONNX
├── tests/                 # Тесты детектора и обмена сообщениями ROS 2
├── setup.sh               # Подготовка окружения
├── collect_acceptance.sh  # Проверка камеры и запуск детектора из терминала
├── download_model.py      # Загрузка весов и запуск экспорта
├── build-g1-capture.sh    # Сборка дополнительного захвата по USB
├── CMakeLists.txt         # Правила сборки и установки пакета
├── package.xml            # Описание пакета ROS 2 и его зависимостей
├── .gitignore
├── LICENSE
├── NOTICE.md
└── README.md
```

| Файл | Назначение |
| --- | --- |
| [`package.xml`](package.xml), [`CMakeLists.txt`](CMakeLists.txt) | Описывают зависимости и сборку пакета `g1_cup_detector` через colcon и ament_cmake. |
| [`launch/cup.launch.py`](launch/cup.launch.py) | Задаёт параметры запуска ноды, включая модель, порог, зону и калибровку. |
| [`src/cup_node.py`](src/cup_node.py) | Синхронизирует кадры через `RgbdCapture`, передаёт их детектору, сопоставляет XYZ с исходным временем RGB и публикует `/cv/cup_pose`. |
| [`tests/test_cup_node.py`](tests/test_cup_node.py) | Проверяет обмен сообщениями ROS 2 на отдельных тестовых топиках и фильтрацию результатов. |
| [`setup.sh`](setup.sh) | Настраивает окружение и записывает локальные пути к Python, Unitree SDK2 и URDF в `.cup_detector.env`. |
| [`collect_acceptance.sh`](collect_acceptance.sh) | Точка запуска. `--probe` проверяет RGB-D, `--once` выдаёт один результат, `--live` запускает непрерывный детектор. |
| [`src/runtime_paths.py`](src/runtime_paths.py) | Определяет расположение скрипта запуска, моделей и калибровки для исходников и установленного пакета. |
| [`src/ros_rgbd_capture.py`](src/ros_rgbd_capture.py) | Подписывается на три ROS-топика камеры, синхронизирует кадры и берёт заводское преобразование между оптическими кадрами из TF. |
| [`src/capture.cpp`](src/capture.cpp), [`build-g1-capture.sh`](build-g1-capture.sh) | Альтернативный захват RealSense напрямую по USB и сборка программы `capture_diagnostics`. Выбирается через `CUP_CAPTURE`. |
| [`src/rgbd.py`](src/rgbd.py) | Читает бинарные форматы захвата `G1RGBD02` (выровненная глубина из ROS) и `G1RGBD01` (облако точек из USB-захвата). При непрерывной обработке хранит последний непрочитанный кадр. |
| [`src/detector.py`](src/detector.py) | Запускает YOLO через PyTorch и возвращает класс, уверенность, рамку и маску в общем для двух режимов формате. |
| [`src/onnx_detector.py`](src/onnx_detector.py) | Запускает ONNX Runtime с CUDA в Docker. Меняет размер RGB на входе модели и возвращает рамки и маски в координатах исходного кадра. |
| [`src/live_cup.py`](src/live_cup.py) | Ведёт цикл детекции, проверяет свежесть кадра и позы, переподключает захват при обрыве и печатает JSONL. |
| [`src/depth.py`](src/depth.py) | Выбирает пиксель и медианную глубину по маске стакана, отбрасывает измерения с недостатком данных или большим разбросом. |
| [`src/localize.py`](src/localize.py) | Переводит пиксель с глубиной в 3D-точку, применяет преобразование до базы робота и проверяет рабочую зону. |
| [`src/g1_geometry.py`](src/g1_geometry.py) | Вычисляет преобразования по URDF и углам суставов пояса G1. |
| [`src/waist_live.py`](src/waist_live.py) | Читает `rt/lf/lowstate` через Unitree SDK2 и сохраняет короткую историю позы пояса. |
| [`download_model.py`](download_model.py), [`models/yolo11n-seg.metadata.json`](models/yolo11n-seg.metadata.json) | Без флагов загружается YOLO11n-seg. Флаг `--yoloe` выбирает YOLOE и MobileCLIP, `--export` добавляет сборку ONNX. Файл метаданных относится к YOLO11n-seg. |
| [`models/yoloe-11s-seg-six.onnx`](models/yoloe-11s-seg-six.onnx) | Готовая модель для Jetson. Вход 640×640, шесть классов, рамки и маски. Происхождение и лицензия указаны в [NOTICE.md](NOTICE.md). |
| [`src/export_onnx.py`](src/export_onnx.py) | Экспортирует YOLO11n-seg в ONNX. С `--yoloe` встраивает шесть подсказок в YOLOE-11s-seg. |
| [`calibration/keks.json`](calibration/keks.json) | Измеренное преобразование для крепления камеры keks. Подключается явно через `--calibration`. |
| [`tests/test_download_model.py`](tests/test_download_model.py) | Проверяет загрузку, докачку, сверку SHA-256 и вызов экспорта. |
| [`tests/test_service.py`](tests/test_service.py), [`tests/test_onnx_detector.py`](tests/test_onnx_detector.py) | Проверяют работу с RGB-D, выбор глубины и позы, пересчёт координат и декодирование рамок и масок ONNX. |
| [`NOTICE.md`](NOTICE.md), [`LICENSE`](LICENSE) | Описывают происхождение компонентов и применимые условия лицензирования. |

### Зависимости и проверка

| Режим | Что требуется |
| --- | --- |
| Публикация ROS 2 | `colcon`, `ament_cmake`, `ros2launch`, `launch_ros`, `geometry_msgs` и `std_msgs`. Для тестов нужен `ament_cmake_pytest`. |
| ROS-захват | ROS 2 Humble, системный Python с NumPy, `rclpy`, `message_filters`, `sensor_msgs` и `tf2_ros`, запущенный `realsense2_camera`. |
| Координаты в системе G1 | Unitree SDK2 Python, Cyclone DDS и URDF конкретной комплектации робота. Эти пути задаются при настройке проекта. |
| PyTorch на CPU | [`requirements/base.txt`](requirements/base.txt) задаёт NumPy, OpenCV и Ultralytics. [`requirements/cpu.txt`](requirements/cpu.txt) добавляет совместимые сборки PyTorch и Torchvision для x86-64 и ARM64. `bash setup.sh` создаёт `.venv` и устанавливает зависимости CPU-режима. |
| ONNX на GPU keks | NumPy и OpenCV на хосте, Docker с NVIDIA Container Runtime и локальный образ `dustynv/onnxruntime:r35.3.1`. Для настройки путей используйте `bash setup.sh --onnx`. |
| Экспорт ONNX | PyTorch, Ultralytics, ONNX, CLIP и MobileCLIP. См. [requirements/yoloe.txt](requirements/yoloe.txt) и [экспорт YOLOE](#экспорт-yoloe). |
| Прямой USB-захват | `g++`, заголовки и библиотека `librealsense2`. |

Из файлов весов Git отслеживает только `models/yoloe-11s-seg-six.onnx`.
Остальные ONNX, исходные `.pt` и `.ts`, окружения Python и
`.cup_detector.env` остаются локальными.

Для проверки обмена сообщениями ROS 2 после сборки выполните команды
в терминале с подключённым Humble. Тест использует отдельные топики и
заранее заданный ответ модели. Робот и камера не нужны.

```bash
colcon test --packages-select g1_cup_detector --return-code-on-test-failure
colcon test-result --verbose
```

Модульные тесты можно запустить отдельно.

```bash
python -m unittest discover -s tests -t . -v
```

Модульные тесты запускаются без камеры и робота. Для проверки полного
прохода от кадра до JSON используйте `--once` из раздела выбранного режима.
