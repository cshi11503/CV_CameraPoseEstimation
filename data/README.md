# Data

Microsoft 7-Scenes lives in `data/7scenes/`, which git ignores. Each teammate downloads it locally to the same path.

Dataset page: https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/

## Download

From the repo root:

```bash
mkdir -p data/7scenes && cd data/7scenes
curl -L -o chess.zip https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/chess.zip
unzip chess.zip
cd chess && unzip seq-01.zip
```

`chess.zip` is 3.1 GB and holds one zip per sequence. Only `seq-01` needs extracting.

## Layout

```
data/7scenes/chess/seq-01/
    frame-000000.color.png    640x480 RGB, the method input
    frame-000000.depth.png    unused
    frame-000000.pose.txt     4x4 camera-to-world pose, the scoring ground truth
    ...
    frame-000999.*
```

`shared/build_frame_list.py` resolves image paths from `configs/experiment.yaml` against this tree. Its default output, `data/frame_lists/`, holds absolute paths and is ignored.
