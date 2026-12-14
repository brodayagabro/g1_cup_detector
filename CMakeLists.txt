cmake_minimum_required(VERSION 3.8)
project(g1_cup_detector NONE)
find_package(ament_cmake REQUIRED)

set(app lib/${PROJECT_NAME})
install(PROGRAMS cup_node.py DESTINATION ${app})
# The symlinked node resolves __file__ to the checkout, where the scripts,
# model and machine-local .cup_detector.env already live together.
if(NOT AMENT_CMAKE_SYMLINK_INSTALL)
  install(FILES
    collect_acceptance.sh depth.py detector.py g1_geometry.py live_cup.py localize.py
    onnx_detector.py rgbd.py ros_rgbd_capture.py waist_live.py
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
