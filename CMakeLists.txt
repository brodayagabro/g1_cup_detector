cmake_minimum_required(VERSION 3.8)
project(g1_cup_detector NONE)
find_package(ament_cmake REQUIRED)

set(app lib/${PROJECT_NAME})
install(PROGRAMS src/cup_node.py DESTINATION ${app})
# Symlink builds run directly from src/. A regular install is self-contained
# under lib/g1_cup_detector, with the Python modules next to the executable.
if(NOT AMENT_CMAKE_SYMLINK_INSTALL)
  install(FILES
    collect_acceptance.sh src/depth.py src/detector.py src/g1_geometry.py
    src/live_cup.py src/localize.py src/onnx_detector.py src/rgbd.py
    src/ros_rgbd_capture.py src/runtime_paths.py src/waist_live.py
    DESTINATION ${app})
  install(FILES models/yoloe-11s-seg-six.onnx DESTINATION ${app}/models)
  install(FILES models/yolo11n-seg.pt DESTINATION ${app}/models OPTIONAL)
  install(FILES calibration/keks.json DESTINATION ${app}/calibration)
  install(FILES .cup_detector.env DESTINATION ${app} OPTIONAL PERMISSIONS OWNER_READ OWNER_WRITE)
endif()
install(FILES launch/cup.launch.py DESTINATION share/${PROJECT_NAME}/launch)
install(FILES LICENSE NOTICE.md DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest QUIET)
  if(ament_cmake_pytest_FOUND)
    ament_add_pytest_test(cup_detector tests
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      ENV "ROS_LOCALHOST_ONLY=1")
  endif()
endif()

ament_package()
