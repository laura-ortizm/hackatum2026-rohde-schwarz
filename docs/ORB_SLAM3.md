# Task C · ORB-SLAM3 stereo-inertial

The runner uses the team VO to estimate camera–IMU offset for each recording. It runs an independent ORB-SLAM3 process for each repetition, converts frame poses to challenge format, and saves a comparison of repeated runs. See [RESULTS.md](../RESULTS.md) for measured progress.

## Build on Ubuntu 22.04 or WSL2

Use a Linux filesystem for builds and transient PNGs. Allow several GiB for the toolchain, dependencies, and build products. The build defaults to one compiler job. The Ubuntu VirtualBox VM examined for this task had about 1.1 GiB free before the seq01 export. Its Docker daemon was reachable, and the cached images were for unrelated services. WSL2 availability on the Windows host requires a host-side check.

On Windows, run `wsl --list --verbose` in PowerShell. If Ubuntu 22.04 is absent, install it from an administrator PowerShell with `wsl --install -d Ubuntu-22.04` and restart if requested. Enter the distribution with `wsl -d Ubuntu-22.04`.

In Ubuntu, install the prerequisites and check out the integration. If you already have the repository on that machine, fetch and switch to Laura's branch in the existing checkout.

```bash
sudo apt update
sudo apt install --no-install-recommends build-essential cmake git pkg-config time \
  python3-venv libopencv-dev libeigen3-dev libboost-serialization-dev libssl-dev \
  libgl1-mesa-dev libegl1-mesa-dev libglew-dev libx11-dev libxext-dev \
  libjpeg-dev libpng-dev
git clone -b feat/laura-vo-frontend https://github.com/laura-ortizm/hackatum2026-rohde-schwarz.git
cd hackatum2026-rohde-schwarz
bash code/build_orbslam3.sh ~/src/taskc
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r vo_challenge/requirements.txt
```

The script pins [ORB-SLAM3 v1.0](https://github.com/UZ-SLAMLab/ORB_SLAM3/tree/0df83dde1c85c7ab91a0d47de7a29685d046f637) and [Pangolin v0.8](https://github.com/stevenlovegrove/Pangolin/tree/aff6883c83f3fd7e8268a9715e84266c42e2efe3). It updates ORB's C++ standard flag for Pangolin and disables the viewer for the plain stereo example. The inertial example already runs headless. The script builds the two EuRoC targets and checks that each executable prints its usage. Native compilation remains unverified on the Task C VM. Upstream licensing applies to the separate third-party checkouts.

## Run and resume

Enter the existing dataset folder as seen from Linux. In WSL2, a Windows directory on the C drive is accessible beneath `/mnt/c`. The folder you enter must directly contain `seq01` through `seq20`.

```bash
read -r -p 'Linux path to the existing extracted dataset: ' HACKATUM_DATA
export HACKATUM_DATA="$(realpath "$HACKATUM_DATA")"
test -r "$HACKATUM_DATA/seq01/left.mp4"
export HACKATUM_OUT="$PWD/out"
export ORB_DIR="$HOME/src/taskc/ORB_SLAM3"

python vo_challenge/main.py --sequence seq01 --no-gui --data-dir "$HACKATUM_DATA" \
  --output-dir "$HACKATUM_OUT/esteban_runs/v2" --log-every 0
python code/run_orbslam3.py --orb-dir "$ORB_DIR" --vo "$HACKATUM_OUT/esteban_runs/v2" \
  --seqs seq01 --runs 1
python code/evaluate.py "$HACKATUM_OUT/orbslam3_si" --seqs seq01
python code/run_orbslam3.py --orb-dir "$ORB_DIR" --vo "$HACKATUM_OUT/esteban_runs/v2" --seqs seq01

python vo_challenge/main.py --sequence seq10 --no-gui --data-dir "$HACKATUM_DATA" \
  --output-dir "$HACKATUM_OUT/esteban_runs/v2" --log-every 0
python code/run_orbslam3.py --orb-dir "$ORB_DIR" --vo "$HACKATUM_OUT/esteban_runs/v2" --seqs seq10
python vo_challenge/benchmark.py --data-dir "$HACKATUM_DATA" \
  --output-root "$HACKATUM_OUT/esteban_runs" --run-name v2 --first 2 --last 9 --workers 1
python vo_challenge/benchmark.py --data-dir "$HACKATUM_DATA" \
  --output-root "$HACKATUM_OUT/esteban_runs" --run-name v2 --first 11 --last 20 --workers 1
python code/run_orbslam3.py --orb-dir "$ORB_DIR" --vo "$HACKATUM_OUT/esteban_runs/v2"
python code/run_orbslam3.py --orb-dir "$ORB_DIR" --stereo --seqs seq01 seq10
```

Preserve a pinned copy of the VO outputs used in the experiment. The runner accepts both the nested VO output above and the flat `out/esteban_v2` directory. For each measured IMU time it exports `round((raw_ms - td_ms) * 1e6)`. The image times retain their original clock. When the last corrected sample falls within one nominal 5 ms IMU period of the last image, the exporter holds the last measurement through a synthetic sample 1 ns after the final frame. This supplies the look-ahead sample required by the EuRoC reader. Larger endpoint gaps and missing initial coverage fail export. Each attempt records the actual offset and endpoint extension.

The runner reuses one temporary EuRoC export across the requested repetitions. Use `--scratch` to move that export to a larger writable filesystem. Raw inputs and logs live under `out/orbslam3_si_raw/seqXX/rN/`. Interrupted attempts get a new directory. To retry a recorded failure, use `--retry-failed`. Run one instance per output method. Parameter sweeps use a fresh `--method` and can set `--features`, `--noise-gyro`, `--noise-acc`, `--gyro-walk`, and `--acc-walk`. Tune on development sequences before running evaluation sequences.

`result.json` records runtime, peak RSS, raw coverage, largest missing span, tracking messages, completed VIBA stages if printed by upstream, and development errors when available. A valid run requires exit code zero, at least 95% raw frame coverage, a largest gap of at most 15 frames, and a validated challenge file. These are initial Task C quality cutoffs. The canonical trajectory is the first valid repetition in numerical order. `agreement.json` compares valid repetitions on jointly tracked frames by rigid position and constant orientation alignment. It measures repeatability.

The exporter uses the calibrated metric baseline and the pose of the rectified left camera in the IMU frame. ORB's inertial frame file contains world-from-IMU poses. The importer composes these with IMU-from-camera once to produce world-from-camera poses. It matches frame timestamps in nanoseconds, uses the first available pose for leading gaps, and holds the preceding pose for later gaps. To reproduce the import by hand, use `python code/import_traj.py out/orbslam3_si_raw/seq01/r1/f_seq01_r1.txt seq01 orbslam3_si_manual --imu-frame --orb-frames`. Plain stereo frame poses use the camera frame directly.

## Compare against the team pipeline

After the 20 canonical trajectories and the hybrid_v6 inputs from the [README](../README.md) are available, run:

```bash
python code/evaluate.py "$HACKATUM_OUT/orbslam3_si"
python code/evaluate.py "$HACKATUM_OUT/hybrid_v6"
python code/try_external.py orbslam3_si
```

`try_external.py` calls the team ensemble implementation. It compares a position average with `ens_pos_v2fb` and an orientation ensemble that adds ORB-SLAM3 to the four members of `ens_ori_D`. Each component must lower the development mean and improve at least seven of ten recordings to qualify under the team's adoption rule. All accuracy metrics use seq01–seq10. Report validity and repeatability on seq11–seq20.

Quick regression checks run with `python -m unittest discover -s code -p test_orbslam3.py -v` and `python -m unittest discover -s vo_challenge -v`.
