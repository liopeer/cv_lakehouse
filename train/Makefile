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

train: sync  ## Train a detector: DATA_CONFIG=, OUT=, MODEL= (ltdetrv2-s-coco).
	$(UV_RUN) python train_object_detection.py --data-config $(DATA_CONFIG) --out $(OUT) \
		$(if $(MODEL),--model $(MODEL))

tensorboard: sync  ## Show the logs of a run: OUT=.
	$(UV_RUN) tensorboard --logdir $(OUT) --bind_all
