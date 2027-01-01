#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#

.PHONY: sync lock train tensorboard

UV_RUN := uv run --frozen

sync:  ## Install dependencies from the lock file.
	uv sync --frozen

lock:  ## Update the lock file after a dependency change.
	uv lock

train: sync  ## Train a detector: DATA_CONFIG=, OUT=, MODEL= (ltdetrv2-s-coco), IMAGE_SIZE=1280x800, JITTER_SIZES="1024x640 1280x800", STEPS=, MAX_BOXES= (300), MIN_BOX_PX= (4), BATCH_SIZE=, NUM_WORKERS=, NAN_CAPTURE=1, RESUME=1.
	$(UV_RUN) python train_object_detection.py --data-config $(DATA_CONFIG) --out $(OUT) \
		$(if $(MODEL),--model $(MODEL)) $(if $(MAX_BOXES),--max-boxes-per-image $(MAX_BOXES)) \
		$(if $(IMAGE_SIZE),--image-size $(IMAGE_SIZE)) $(if $(JITTER_SIZES),--jitter-sizes $(JITTER_SIZES)) \
		$(if $(STEPS),--steps $(STEPS)) $(if $(MIN_BOX_PX),--min-box-side-px $(MIN_BOX_PX)) \
		$(if $(BATCH_SIZE),--batch-size $(BATCH_SIZE)) $(if $(NUM_WORKERS),--num-workers $(NUM_WORKERS)) \
		$(if $(NAN_CAPTURE),--nan-capture) $(if $(RESUME),--resume)

tensorboard: sync  ## Show the logs of a run: OUT=.
	$(UV_RUN) tensorboard --logdir $(OUT) --bind_all
