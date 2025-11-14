.PHONY: help install install-dev test lint format clean train predict

# Default target
help:
	@echo "Available commands:"
	@echo "  install     Install the package"
	@echo "  install-dev  Install the package with development dependencies"
	@echo "  test         Run tests"
	@echo "  lint         Run linting"
	@echo "  format       Format code"
	@echo "  clean        Clean temporary files"
	@echo "  train        Train the model"
	@echo "  predict      Run inference"

# Installation
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

# Testing
test:
	pytest tests/ -v

# Code quality
lint:
	flake8 src/ tests/
	mypy src/

format:
	black src/ tests/
	isort src/ tests/

# Cleaning
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/
	rm -rf dist/

# Training and inference
train:
	python src/training/train.py --config configs/default_config.yaml

predict:
	python src/inference/predict.py --model models/best_model.pth --input data/test/sample.nii.gz