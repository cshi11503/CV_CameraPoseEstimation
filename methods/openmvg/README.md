# OpenMVG

The Colab experiment used OpenMVG v2.1, SIFT, exhaustive image pairs, essential matrix filtering, and the global SfM engine with fixed intrinsics. The frames and intrinsics come from `configs/experiment.yaml`. Output rows use the original frame index, camera center, and camera-to-world quaternion in `x y z w` order. An empty pose file means that a completed reconstruction registered zero images.

## Reproduce the run

Build [OpenMVG v2.1](https://github.com/openMVG/openMVG/tree/v2.1) with its submodules. The original Colab build used these commands on Linux:

```bash
apt-get update
apt-get install -y build-essential cmake git libpng-dev libjpeg-dev libtiff-dev \
  libxxf86vm1 libxxf86vm-dev libxi-dev libxrandr-dev graphviz
git clone --recursive --branch v2.1 https://github.com/openMVG/openMVG.git
cmake -S openMVG/src -B openMVG_build -DCMAKE_BUILD_TYPE=Release \
  -DOpenMVG_BUILD_TESTS=OFF -DOpenMVG_BUILD_EXAMPLES=OFF
cmake --build openMVG_build -j2
find openMVG_build -type f -name openMVG_main_SfM
```

From the project root, extract the Microsoft 7-Scenes chess sequence so `data/7scenes/chess/seq-01/` contains `frame-XXXXXX.color.png` and `frame-XXXXXX.pose.txt`. Install Python dependencies and pass the directory that contains `openMVG_main_SfM`:

```bash
python -m pip install -r requirements.txt
python -m methods.openmvg.run --bin-dir /path/to/openMVG_build/Linux-x86_64-Release
```

Use `--strides 5` for a single run. The runtime covers the OpenMVG commands and pose serialization, starting after image staging. Reconstruction files are saved under `.openmvg-runs/`. The runner refuses to replace an existing pose file or runtime for the same experiment. For a fresh run beside the archived results, supply `--config` with a copy of the experiment config whose `output.pose_directory` and `output.results_directory` point to fresh folders.

## Score saved poses

```bash
python -m shared.evaluate --methods openmvg
python -m shared.plot_results
```

On this branch these commands generate the OpenMVG metrics, PNG/PDF figures, trajectory, and CSV/LaTeX summary in `results/`. Use the same `--config` for both commands if scoring a fresh run. The shared evaluator selects the Sim(3) rotation using camera orientations. The original Colab evaluation used camera centers for its Umeyama fit, so its translation and rotation metrics can differ from the shared scores for the same poses.

## Colab results

The December 6 rerun used OpenMVG v2.1 (`01193a2`) on a Colab Intel Xeon CPU. It registered zero cameras at stride 1 and all 20 cameras at each of strides 2, 5, 10, and 20. The stride 1 pose file is empty, and its translation and rotation scores are undefined.

- [Pose exports](../../outputs/openmvg/) contain the five original files from the rerun.
- [Shared scores](../../results/metrics.csv), [runtimes](../../results/runtimes.csv), [summary](../../results/table1.csv), and [figures](../../results/figures/) were generated in that run. The [run record](../../results/openmvg_run_provenance.json) records the executable version and hardware. Timing covers image listing through pose serialization on that Colab CPU.
- [Original Colab notebook results](../../results/colab_original/) preserve the tables and plots recovered from the earlier notebook. Those scores use the notebook's camera-center alignment. Use `results/metrics.csv` for comparisons with the other methods.

The full Colab export archive includes the reconstruction reports, point clouds, and OpenMVG scene files for the rerun.
