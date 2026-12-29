cmake_minimum_required(VERSION 3.16)
project(robocar_autorace)

find_package(ament_cmake REQUIRED)

# nodes (python). With --symlink-install these are symlinks to scripts/.
install(PROGRAMS
  scripts/perception.py
  scripts/mission.py
  scripts/adapter.py
  scripts/camera_effects.py
  scripts/judge.py
  scripts/recorder.py
  scripts/drive_test.py
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch config maps DESTINATION share/${PROJECT_NAME})   # maps: the bird's-eye track image

ament_package()
