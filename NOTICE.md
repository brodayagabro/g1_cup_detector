# Происхождение кода

Детектор YOLO, фильтрация глубины, загрузчик весов и результат калибровки
перенесены из локального проекта unitree_g1_cup_detection, коммит 06dfc21.
Детали происхождения исходного кода кобота-ресторатора описаны в его NOTICE.
Заимствованные оттуда наработки используют Apache-2.0.

В репозитории есть готовая модель `models/yoloe-11s-seg-six.onnx`.
Она получена из `yoloe-11s-seg.pt` с помощью `mobileclip_blt.ts` и
Ultralytics 8.3.200. В метаданных ONNX указаны автор Ultralytics и
[лицензия AGPL-3.0](https://www.ultralytics.com/license).
[Исходные веса](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
и [инструкция по экспорту](README.md#экспорт-yoloe) позволяют повторить сборку.
Веса YOLO11n-seg для CPU скачиваются отдельно.

Захват G1RGBD01 (src/capture.cpp), чтение телеметрии (src/waist_live.py) и расчёт
кинематики URDF (src/g1_geometry.py) взяты из локального g1_palm_detector
(https://github.com/Gor513/g1_palm_detector, коммит 34fa5c7).
В src/capture.cpp добавлено время получения кадра на случай аппаратных часов
камеры. Своя реализация читателя потока использует тот же бинарный формат.
Отдельная лицензия в указанной ревизии g1_palm_detector не опубликована.
Приложенный LICENSE относится к коду из unitree_g1_cup_detection.
