#!/usr/bin/env bash
# Build the two EuRoC examples on Ubuntu 22.04 (including WSL2).
set -euo pipefail
orb_commit=0df83dde1c85c7ab91a0d47de7a29685d046f637
pangolin_commit=aff6883c83f3fd7e8268a9715e84266c42e2efe3
build_root=${1:?Usage: bash code/build_orbslam3.sh BUILD_ROOT}
jobs=${ORB_BUILD_JOBS:-1}

for command_name in cmake c++ pkg-config; do
    if ! command -v "$command_name" >/dev/null; then
        echo "Missing build dependency: $command_name" >&2
        exit 1
    fi
done
if ! pkg-config --exists 'opencv4 >= 4.4' eigen3; then
    echo "OpenCV >= 4.4 and Eigen development packages are required." >&2
    exit 1
fi
mkdir -p "$build_root"
build_root=$(cd "$build_root" && pwd)
if (( $(df -Pk "$build_root" | awk 'END {print $4}') < 3 * 1024 * 1024 )); then
    echo "Use a filesystem with at least 3 GiB available for the native build and temporary files." >&2
    exit 1
fi

checkout() {
    local repo=$1 directory=$2 tag=$3 commit=$4
    if [[ ! -d "$directory/.git" ]]; then
        git clone --depth 1 --branch "$tag" "$repo" "$directory"
    fi
    if [[ $(git -C "$directory" rev-parse HEAD) != "$commit" ]]; then
        echo "Unexpected revision in $directory (expected $commit)" >&2
        exit 1
    fi
}

pangolin="$build_root/Pangolin"
orb="$build_root/ORB_SLAM3"
checkout https://github.com/stevenlovegrove/Pangolin.git "$pangolin" v0.8 "$pangolin_commit"
checkout https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$orb" v1.0-release "$orb_commit"

cmake -S "$pangolin" -B "$pangolin/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TOOLS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF \
    -DBUILD_PANGOLIN_PYTHON=OFF -DCMAKE_INSTALL_PREFIX="$build_root/prefix"
cmake --build "$pangolin/build" --parallel "$jobs"
cmake --install "$pangolin/build"

# Pangolin 0.8 requires C++17. The inertial example already disables the viewer.
sed -i 's/-std=c++11/-std=c++17/g' "$orb/CMakeLists.txt"
sed -i 's/ORB_SLAM3::System::STEREO, true/ORB_SLAM3::System::STEREO, false/' \
    "$orb/Examples/Stereo/stereo_euroc.cc"
for dependency in DBoW2 g2o; do
    source_dir="$orb/Thirdparty/$dependency"
    cmake -S "$source_dir" -B "$source_dir/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$source_dir/build" --parallel "$jobs"
done
if [[ ! -s "$orb/Vocabulary/ORBvoc.txt" ]]; then
    tar -xf "$orb/Vocabulary/ORBvoc.txt.tar.gz" -C "$orb/Vocabulary"
fi
cmake -S "$orb" -B "$orb/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$build_root/prefix"
cmake --build "$orb/build" --parallel "$jobs" --target stereo_inertial_euroc stereo_euroc
for example in Stereo-Inertial/stereo_inertial_euroc Stereo/stereo_euroc; do
    test -x "$orb/Examples/$example"
    # No arguments deliberately exercise dynamic loading and the example's usage path.
    status=0
    "$orb/Examples/$example" > "$orb/build/${example##*/}-usage.log" 2>&1 || status=$?
    if [[ $status != 1 ]] || ! grep -qi usage "$orb/build/${example##*/}-usage.log"; then
        cat "$orb/build/${example##*/}-usage.log" >&2
        exit 1
    fi
done
printf 'ORB-SLAM3 %s built under %s\n' "$orb_commit" "$orb"
