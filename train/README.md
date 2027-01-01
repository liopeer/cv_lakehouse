<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# Training

The scripts that train a detector on an export release. The project stays outside the
workspace. It has its own lock, which installs the CUDA build of torch.

`train_object_detection.py` trains with the defaults of lightly-train. It takes the model,
the run directory and the data config that the fetch prints. The default model is
`ltdetrv2-s-coco`, the LT-DETRv2 small model with its COCO weights.

## The image size

`IMAGE_SIZE` sets the side of the square input. `JITTER_SIZES` lists the train sizes. Each
entry has the same chance, so repeat a size to favour it. Each size is a multiple of 32.

lightly-train drops each box with a side under 4 px after the resize. `MIN_BOX_PX` lowers
that limit to 1 px, because a dropped face counts as background.

`MAX_BOXES` leaves out each train image with more boxes. The default is 300, the number of
boxes that the model can predict.

## Train on dlmachine

The host has two GeForce RTX 4060 Ti with 16 GB each, and 31 GB of RAM that k3s shares. The
data goes to the 8 TB disk.

1. Install uv, and clone the repository:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   git clone https://github.com/liopeer/cv_lakehouse.git ~/cv_lakehouse
   ```

2. Export `CV_LAKEHOUSE_ROOT` and `CV_LAKEHOUSE_STORAGE_OPTIONS`, as the Dagster
   deployment sets them.

3. Fetch the release, check each image, and save the data config:

   ```bash
   cd ~/cv_lakehouse
   RELEASE_DIR=/mnt/8_tb/datasets/releases/face_wider/r0001
   mkdir -p $RELEASE_DIR
   make -s fetch-release SPEC=face_wider RELEASE=1 VERIFY=1 OUT=$RELEASE_DIR \
       > $RELEASE_DIR/data.yaml
   ```

4. Start the run in a tmux session:

   ```bash
   make -C train train DATA_CONFIG=$RELEASE_DIR/data.yaml \
       IMAGE_SIZE=960 JITTER_SIZES="640 768 896 960 960 960 1024 1120" \
       STEPS=60000 BATCH_SIZE=16 NUM_WORKERS=6 \
       OUT=/mnt/8_tb/runs/face_wider_r0001_ltdetrv2-s_960
   ```

   `BATCH_SIZE` is the total over both GPUs, and `NUM_WORKERS` counts per GPU. At 8 images
   per GPU, a test on crowded images used 12 GB of GPU memory.

5. Watch the run with `make -C train tensorboard OUT=<run directory>`.

The last checkpoint goes to `<OUT>/checkpoints/last.ckpt`, and its model goes to
`<OUT>/exported_models/exported_last.pt`. The val split of `face_wider` is also the benchmark
against other detectors. Report the last model there, not `exported_best.pt`.

lightly-train does not skip a step with a NaN gradient before it includes
lightly-ai/lightly-train#1039. If the loss turns NaN, repeat the run with `NAN_CAPTURE=1`. The
run then stops at that step, and saves the batch, the weights and the RNG state to
`<OUT>/debug/nan_capture/rank0/nan_capture.pt`.

To continue an interrupted run, repeat the same command with `RESUME=1`. Keep every other
argument the same. The run continues from `<OUT>/checkpoints/last.ckpt`.
