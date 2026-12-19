#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_DIR := $(shell dirname $(realpath $(lastword $(MAKEFILE_LIST))))
PROJECT_NAME = SEAuAIS
# Keep the folder name .venv, but lock files/env name follow PROJECT_NAME
VENV_DIR := .venv
LOCK_FILE := $(PROJECT_NAME).lock
LOCK_FILE_CPU := $(PROJECT_NAME)_cpu.lock
LOCK_FILE_GPU := $(PROJECT_NAME)_gpu.lock

# Use .venv/bin/python if it exists, otherwise use python from PATH (works with conda or activated venv)
PYTHON_INTERPRETER := $(shell if [ -f $(VENV_DIR)/bin/python ]; then echo $(VENV_DIR)/bin/python; else echo python; fi)

HAS_UV := $(shell if command -v uv > /dev/null 2>&1; then echo True; else echo False; fi)
HAS_CONDA := $(shell if command -v conda > /dev/null 2>&1; then echo True; else echo False; fi)
HAS_MAMBA := $(shell if command -v mamba > /dev/null 2>&1; then echo True; else echo False; fi)
HAS_NVIDIA_SMI := $(shell if command -v nvidia-smi > /dev/null 2>&1; then echo True; else echo False; fi)

ENV_FILE ?= environment.yml

# pick mamba if available, else fallback to conda
CONDA        := $(if $(filter True,$(HAS_MAMBA)),mamba,conda)
CONDA_FLAGS  := --name $(PROJECT_NAME) -y
CREATE_FLAGS := $(CONDA_FLAGS) -c pytorch
GPU_FLAGS    := -c nvidia pytorch-cuda

# pick uv for environment management (preferred)
UV := uv

.ONESHELL:

################################################################################
# PHONY TARGETS
################################################################################
.PHONY: \
  check_environment \
  clean lint format \
  data_download data_preprocess \
  train_Svalbard train_Bornholm \
  setup_uv create_environment_uv_gpu create_environment_uv_cpu \
  create_environment_conda remove_environment_uv remove_environment_conda \
  test_environment test \
  uv_cpu uv_gpu \
  help


#################################################################################
# COMMANDS                                                                      #
#################################################################################
## Checking the environment
check_environment:
	@echo ">>> Checking environment..."
	@echo ">>> Python interpreter: $(PYTHON_INTERPRETER)"
	@echo ">>> UV: $(HAS_UV) (recommended)"
	@echo ">>> Conda: $(HAS_CONDA)"
	@echo ">>> Mamba: $(HAS_MAMBA)"
	@echo ">>> Nvidia SMI: $(HAS_NVIDIA_SMI)"

## Delete all compiled Python files
clean:
	@echo "Cleaning build artifacts and cache..."
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf src/*.egg-info/
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "✓ Cleanup complete"

## Lint using flake8 and black (use `make format` to do formatting)
lint:
	@echo "Running linting checks..."
	isort --check --diff --profile black .
	black --check --config pyproject.toml .
	flake8 .
	$(UV) run mypy src/model_utils/helper.py src/model_utils/config.py src/SEAuAIS/__init__.py --ignore-missing-imports
	@echo "✓ Linting complete"

## Format source code with black
format:
	black --config pyproject.toml .
	isort --profile black .

## Download data from kystdatahuset.no
data_download: 
	$(PYTHON_INTERPRETER) scripts/data/data_download.py config/data_config.json

## Process downloaded data
data_preprocess: 
	$(PYTHON_INTERPRETER) scripts/data/data_preprocessing.py config/data_config_Svalbard.json

## Train model on Svalbard data
train_Svalbard: 
	$(PYTHON_INTERPRETER) scripts/model/train_Svalbard.py 

## Train model on Bornholm data
train_Bornholm: 
	$(PYTHON_INTERPRETER) scripts/model/train_Bornholm.py 

## Create GPU environment with UV (recommended)
create_environment_uv_gpu: setup_uv    ## Create GPU environment with UV (auto-detects CUDA)
	@echo ">>> Creating GPU environment with UV..."
	@echo ">>> GPU available: $(HAS_NVIDIA_SMI)"
	@if [ "$(HAS_UV)" = "True" ]; then \
	  ./uv_install.sh || { echo "Failed to create GPU environment"; exit 1; }; \
	else \
	  echo "UV not found. Please install UV first."; \
	  exit 1; \
	fi
	@echo ">>> GPU environment setup complete!"
	@echo ">>> Activate with: source $(VENV_DIR)/bin/activate"

## Create CPU environment with UV (recommended)
create_environment_uv_cpu: setup_uv    ## Create CPU-only environment with UV
	@echo ">>> Creating CPU environment with UV..."
	@if [ "$(HAS_UV)" = "True" ]; then \
	  ./uv_install.sh --cpu-only || { echo "Failed to create CPU environment"; exit 1; }; \
	else \
	  echo "UV not found. Please install UV first."; \
	  exit 1; \
	fi
	@echo ">>> CPU environment setup complete!"
	@echo ">>> Activate with: source $(VENV_DIR)/bin/activate"

## Create environment with conda/mamba (legacy)
create_environment_conda:    ## Create or update the conda/mamba env (GPU if available)
	@echo ">>> Using $(CONDA)"
	@echo ">>> GPU available: $(HAS_NVIDIA_SMI)"
	@if [ -z "$$($(CONDA) env list | awk '{print $$1}' | grep -x $(PROJECT_NAME))" ]; then \
	  if [ "$(HAS_NVIDIA_SMI)" = "True" ]; then \
	    echo ">>> Creating GPU environment…"; \
	    $(CONDA) create $(CREATE_FLAGS) pytorch $(GPU_FLAGS) || { echo "Failed to create GPU environment"; exit 1; }; \
	  else \
	    echo ">>> Creating CPU environment…"; \
	    $(CONDA) create $(CREATE_FLAGS) pytorch || { echo "Failed to create CPU environment"; exit 1; }; \
	  fi \
	else \
	  echo ">>> Environment exists – updating…"; \
	fi
	@echo ">>> Installing remaining dependencies from $(ENV_FILE)"
	@$(CONDA) env update --name $(PROJECT_NAME) -f $(ENV_FILE) --prune || { echo "Failed to update environment"; exit 1; }
	@echo ">>> Environment setup complete!"
	@echo ">>> Activate with: $(CONDA) activate $(PROJECT_NAME)"

## Remove UV environments
remove_environment_uv:
	@echo ">>> Removing UV environment..."
	rm -rf $(VENV_DIR)
	@echo ">>> UV environment removed!"

## Ensure uv installer/script is present and uv is available
setup_uv:
	@echo ">>> Preparing UV installer..."
	@if [ ! -f ./uv_install.sh ]; then \
		echo "uv_install.sh not found in repository; cannot proceed."; exit 1; \
	fi
	@chmod +x ./uv_install.sh || true
	@if [ "$(HAS_UV)" != "True" ]; then \
		echo "Warning: 'uv' executable not found. Install it (e.g. 'pip install uv') or use conda/mamba flow."; \
	fi

## Remove the conda/mamba environment
remove_environment_conda:
	@echo ">>> Removing conda/mamba env '$(PROJECT_NAME)'"
	$(CONDA) env remove --name $(PROJECT_NAME)


## Test python environment is setup correctly
test_environment:
	$(PYTHON_INTERPRETER) test_environment.py

## Run tests (if test directory exists)
test:
	@if [ -d "tests" ]; then \
		$(PYTHON_INTERPRETER) -m pytest tests/ -v; \
	else \
		echo "No tests directory found. Skipping tests."; \
	fi

## Create venv from CPU lock file
uv_cpu:
	@echo ">>> Creating venv from CPU lock file..."
	@if [ -f "uv.lock" ]; then \
		cp uv.lock uv.lock.backup; \
	fi
	@if [ -f "$(LOCK_FILE_CPU)" ]; then \
		cp $(LOCK_FILE_CPU) uv.lock; \
	else \
		echo "CPU lock file $(LOCK_FILE_CPU) not found"; \
		exit 1; \
	fi
	$(UV) venv $(VENV_DIR) --prompt $(PROJECT_NAME)
	$(UV) sync --frozen
	cp uv.lock $(LOCK_FILE_CPU)
	@if [ -f "uv.lock.backup" ]; then \
		mv uv.lock.backup uv.lock; \
	fi
	@echo ">>> CPU venv created!"
	@echo ">>> Activate with: source $(VENV_DIR)/bin/activate"

## Create venv from GPU lock file
uv_gpu:
	@echo ">>> Creating venv from GPU lock file..."
	@if [ -f "uv.lock" ]; then \
		cp uv.lock uv.lock.backup; \
	fi
	@if [ -f "$(LOCK_FILE_GPU)" ]; then \
		cp $(LOCK_FILE_GPU) uv.lock; \
	else \
		echo "GPU lock file $(LOCK_FILE_GPU) not found"; \
		exit 1; \
	fi
	$(UV) venv $(VENV_DIR) --prompt $(PROJECT_NAME)
	$(UV) sync --frozen
	cp uv.lock $(LOCK_FILE_GPU)
	@if [ -f "uv.lock.backup" ]; then \
		mv uv.lock.backup uv.lock; \
	fi
	@echo ">>> GPU venv created!"
	@echo ">>> Activate with: source $(VENV_DIR)/bin/activate"

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

# Inspired by <http://marmelab.com/blog/2016/02/29/auto-documented-makefile.html>
# sed script explained:
# /^##/:
# 	* save line in hold space
# 	* purge line
# 	* Loop:
# 		* append newline + line to hold space
# 		* go to next line
# 		* if line starts with doc comment, strip comment character off and loop
# 	* remove target prerequisites
# 	* append hold space (+ newline) to line
# 	* replace newline plus comments by `---`
# 	* print line
# Separate expressions are necessary because labels cannot be delimited by
# semicolon; see <http://stackoverflow.com/a/11799865/1968>
help:
	@echo "$$(tput bold)Available rules:$$(tput sgr0)"
	@echo
	@sed -n -e "/^## / { \
		h; \
		s/.*//; \
		:doc" \
		-e "H; \
		n; \
		s/^## //; \
		t doc" \
		-e "s/:.*//; \
		G; \
		s/\\n## /---/; \
		s/\\n/ /g; \
		p; \
	}" ${MAKEFILE_LIST} \
	| LC_ALL='C' sort --ignore-case \
	| awk -F '---' \
		-v ncol=$$(tput cols) \
		-v indent=19 \
		-v col_on="$$(tput setaf 6)" \
		-v col_off="$$(tput sgr0)" \
	'{ \
		printf "%s%*s%s ", col_on, -indent, $$1, col_off; \
		n = split($$2, words, " "); \
		line_length = ncol - indent; \
		for (i = 1; i <= n; i++) { \
			line_length -= length(words[i]) + 1; \
			if (line_length <= 0) { \
				line_length = ncol - indent - length(words[i]) - 1; \
				printf "\n%*s ", -indent, " "; \
			} \
			printf "%s ", words[i]; \
		} \
		printf "\n"; \
	}' \
	| more $(shell test $(shell uname) = Darwin && echo '--no-init --raw-control-chars')
