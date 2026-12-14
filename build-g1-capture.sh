#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
compiler=(g++ -std=c++14 -O2)
if pkg-config --exists realsense2 2>/dev/null; then
    read -r -a flags <<< "$(pkg-config --cflags --libs realsense2)"
    "${compiler[@]}" src/capture.cpp "${flags[@]}" -o capture_diagnostics
    exit
fi

triplet=$(g++ -dumpmachine)
for prefix in /opt/ros/humble /opt/ros/noetic /usr/local; do
    include="$prefix/include"
    [[ -r $include/librealsense2/rs.hpp ]] || continue
    for lib in "$prefix/lib/$triplet" "$prefix/lib"; do
        [[ -r $lib/librealsense2.so ]] || continue
        "${compiler[@]}" -I"$include" src/capture.cpp -L"$lib" -Wl,-rpath,"$lib" \
            -lrealsense2 -o capture_diagnostics
        exit
    done
done
printf 'Не найдены заголовки и библиотека librealsense2. См. README.\n' >&2
exit 1
