# Детектор стакана для Unitree G1

Самостоятельный процесс с таким же интерфейсом stdout, как у
[g1_palm_detector](https://github.com/Gor513/g1_palm_detector). Захват RGB-D
работает на RealSense D435i, YOLO11n-seg распознаёт классы cup и wine glass,
а глубина даёт 3D-точку видимой поверхности. Для координат используются
измеренное крепление камеры keks и текущие углы пояса из rt/lf/lowstate.
В выходном JSON база обозначена как base_link, в URDF это pelvis.
Оси направлены вперёд, влево и вверх. Для запуска хватает камеры, Unitree SDK и
инференса. Процесс записывает результат в stdout и читает телеметрию.
Калибровочные кадры и команды движения ему не нужны.

## Подготовка

Проект размещён в ~/g1/g1_cup_detector в Ubuntu 22.04. При переносе копируйте
эту директорию как отдельный проект, включая calibration/keks.json.
Калибровка привязана к установленной D435i на keks. Для другого крепления
передайте свой принятый файл через CUP_CALIBRATION.

На роботе нужны g++, заголовки и библиотека librealsense2, доступ к RealSense,
Unitree SDK2 Python со штатным Cyclone DDS, URDF своего G1 и отдельное
Python-окружение модели. Скрипт сборки ищет librealsense2 через pkg-config,
Humble, Noetic и /usr/local.

~~~
bash build-g1-capture.sh
./capture_diagnostics --list
~~~

Если уже собран захват из g1_palm_detector, можно использовать его напрямую,
задав CUP_CAPTURE абсолютным путём к capture_diagnostics.

Для WSL уже подходит Conda-окружение unitree_cup_detection, которое использовал
предыдущий проект. Для нового x86-64 CPU-окружения список в requirements-cpu.txt.
На G1 с ARM64 PyTorch и torchvision нужно подобрать под архитектуру, Python
и версию JetPack. Затем в это окружение устанавливаются пакеты из
requirements.txt. Штатный SDK читает телеметрию своим Python, отдельно от
окружения модели. Проверенное CPU-окружение WSL использует PyTorch 2.5.1 и
Ultralytics 8.3.40.

Положите проверенные веса в models/yolo11n-seg.pt или скачайте их командой:

~~~
python3 download_model.py
~~~

## Запуск

Выполните из каталога проекта на роботе. CUP_PYTHON указывает на Python с
моделью, CUP_URDF — на URDF этого робота. Если Unitree SDK лежит в другом месте,
задайте UNITREE_SDK. По умолчанию запуск использует CPU.

~~~bash
export CUP_PYTHON=/path/to/model-env/bin/python
export CUP_URDF="$HOME/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"
bash collect_acceptance.sh --live
bash collect_acceptance.sh --once
~~~

В режиме --live процесс пишет одну строку JSON на обработанную пару кадров.
В режиме --once выдаёт результат для одной пары, включая статус, если стакана
в ней нет. Оба режима по умолчанию ожидают свободную камеру. Если на G1
камеру держит штатный video_hub_pc4, интерактивный запуск с
--manage-video временно передаст камеру детектору и восстановит штатный
видеосервис при завершении. Для этого варианта нужен TTY и sudo.

~~~bash
bash collect_acceptance.sh --live --manage-video
~~~

Параметры модели передаются после режима. Для CUDA-окружения можно задать
--device 0. При наличии нескольких камер укажите --serial с серийным номером
откалиброванной D435i. При необходимости задайте обе границы рабочей зоны
через --zone-min X Y Z и --zone-max X Y Z. По умолчанию зона охватывает весь
кадр. Для прямого подключения к потоку G1RGBD01 из другого процесса
live_cup.py без --capture читает RGB-D из stdin.

## Результат

~~~json
{"frame_id":"base_link","timestamp_ms":1796918400123.0,"age_ms":92,"transform_source":"measured","detected_2d":1,"status":"detected","xyz_m":[0.48,-0.06,0.07],"pixel":[366,104],"label":"cup","confidence":0.72}
~~~

- Проверяйте status == "detected" перед чтением xyz_m. Если в кадре несколько
  стаканов с пригодной глубиной, выдаётся ближайшая к камере измеренная точка.
- no_cup означает, что YOLO ничего не нашла. no_depth с detected_2d > 0
  означает, что объект найден, а глубина не прошла проверку. У прозрачного
  стакана RealSense иногда видит фон через стенку.
- stale_frame, stale_pose, invalid_pose и waist_moving не содержат координат.
  На быстром движении пояса детектор пропускает кадры, как в примере с ладонью.
- timestamp_ms — время цветного кадра по Unix в миллисекундах. Когда
  RealSense сообщает только аппаратное время, используется момент получения
  кадра на G1. Возраст измерения ограничен 350 мс. Логи пишутся в stderr.

Преобразование в base_link использует цепочку URDF от pelvis к torso_link
и измеренную матрицу torso_link → camera_color_optical_frame из файла
калибровки. При сохранении крепления камера использует тот же файл при
каждом запуске.

## Проверка без робота

~~~bash
conda activate unitree_cup_detection
python -m unittest discover -s tests -v
~~~
