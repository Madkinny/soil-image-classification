CONFIG ?= configs/default.yaml
SOILCLF = soilclf --config $(CONFIG)

.PHONY: install install-train install-torch audit baseline train evaluate export all train-torch evaluate-torch bench-torch torch-all test app clean

install:          ## core + dev deps (no TensorFlow)
	pip install -e ".[dev]"

install-train:    ## everything, including TensorFlow and Streamlit
	pip install -e ".[train,app,dev]"

install-torch:    ## core + PyTorch (no TensorFlow)
	pip install -e ".[torch,dev]"

audit:            ## de-duplicate, flag label conflicts, write leakage-free split
	$(SOILCLF) audit

baseline: audit   ## handcrafted color/texture features + scikit-learn
	$(SOILCLF) baseline

train: audit      ## MobileNetV2 transfer learning (head, then fine-tune)
	$(SOILCLF) train

evaluate:         ## val/test metrics with bootstrap 95% CIs
	$(SOILCLF) evaluate

export:           ## TFLite fp32/fp16/int8 + size, accuracy, latency benchmark
	$(SOILCLF) export

all: baseline train evaluate export

train-torch: audit  ## PyTorch port of the same model and recipe
	$(SOILCLF) train-torch

evaluate-torch:   ## val/test metrics for the PyTorch model
	$(SOILCLF) evaluate-torch

bench-torch:      ## GPU throughput / memory: fp32 vs AMP, contiguous vs channels_last
	$(SOILCLF) bench-torch

torch-all: train-torch evaluate-torch bench-torch

test:
	pytest -q

app:
	streamlit run app/streamlit_app.py

clean:
	rm -rf artifacts .pytest_cache
