<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# Training

The scripts that train a detector on an export release. The project stays outside the
workspace. It has its own lock, which installs the ROCm build of torch.

`train_object_detection.py` trains with the defaults of lightly-train. It takes the model,
the run directory and the data config that the fetch prints. The default model is
`ltdetrv2-s-coco`, the LT-DETRv2 small model with its COCO weights.

## Train on dlmachine

The host has a Radeon RX 7900 XTX (gfx1100) and ROCm 7.2. The data goes to the 8 TB disk.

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
   RELEASE_DIR=/mnt/8_tb/datasets/releases/person_head_face/r0001
   mkdir -p $RELEASE_DIR
   make -s fetch-release SPEC=person_head_face RELEASE=1 VERIFY=1 OUT=$RELEASE_DIR \
       > $RELEASE_DIR/data.yaml
   ```

4. Start the run in a tmux session:

   ```bash
   make -C train train DATA_CONFIG=$RELEASE_DIR/data.yaml BATCH_SIZE=16 NUM_WORKERS=4 \
       OUT=/mnt/8_tb/runs/person_head_face_r0001_ltdetrv2-s
   ```

   At the default batch size 32, the RX 7900 XTX runs out of memory on crowded batches.
   The host has 31 GB of RAM for k3s and the training. At the default 8 workers, the host
   ran out of memory, and the OOM killer stopped gold-api.

5. Watch the run with `make -C train tensorboard OUT=<run directory>`.

The last checkpoint goes to `<OUT>/checkpoints/last.ckpt`. The best model goes to
`<OUT>/exported_models/exported_best.pt`.

If the gradient norm of a step is NaN or inf, lightly-train skips the step and logs
`Skipping step`. It also restores the BatchNorm statistics that the forward pass of that
step changed. With `NAN_CAPTURE=1`, the run stops at that step instead. The batch, the
weights and the RNG state then go to `<OUT>/debug/nan_capture/rank0/nan_capture.pt`.
Replay the step with `lightly_train._debug.nan_capture.load_nan_capture`.

To continue an interrupted run, repeat the same command with `RESUME=1`. Keep every other
argument the same. The run continues from `<OUT>/checkpoints/last.ckpt`.
