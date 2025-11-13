"""
Configuration file for CPC18 LLM experiment.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project root directory
PROJECT_ROOT = Path(__file__).parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
GENERATED_DATA_DIR = DATA_DIR / "generated"

# Results directories
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
PROCESSED_RESULTS_DIR = RESULTS_DIR / "processed"

# Notebooks directory
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Experiment configuration
EXPERIMENT_CONFIG = {
    "n_subjects": 100,  # Number of subjects per condition
    "n_trials": 100,    # Number of trials per subject
    "temperature": 1.0, # LLM temperature setting
    "seed": 42,         # Random seed for reproducibility
}

# LLM models to test
MODELS = {
    "gpt-4": {"provider": "openai", "model": "gpt-4"},
    "gpt-3.5-turbo": {"provider": "openai", "model": "gpt-3.5-turbo"},
    "claude-3-opus": {"provider": "anthropic", "model": "claude-3-opus-20240229"},
    "claude-3-sonnet": {"provider": "anthropic", "model": "claude-3-sonnet-20240229"},
}

# Ensure directories exist
for directory in [RAW_DATA_DIR, GENERATED_DATA_DIR, RAW_RESULTS_DIR, PROCESSED_RESULTS_DIR, NOTEBOOKS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
