#!/usr/bin/env python3
"""
main.py - Entry point for Codebase Dataset Builder.

Edit the configuration block below and run ``python main.py``. For
command-line flags, use ``python scripts/build_dataset.py --help`` instead.
"""

from scripts.build_dataset import run_pipeline

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Path to the codebase to scan (relative to this folder, or absolute).
# Defaults to the bundled sample project so the pipeline runs out of the box.
CODEBASE_PATH = "examples/sample_project"

# Where to save the generated JSONL dataset.
OUTPUT_DATASET_PATH = "datasets/out/sample_qa.jsonl"

# Dataset format: "vertex" (Gemini tuning) or "openai" (chat fine-tuning).
OUTPUT_FORMAT = "vertex"

# Generation mode: "auto" (LLM if OPENAI_API_KEY is set, otherwise offline
# heuristic), "llm", or "heuristic".
GENERATION_MODE = "auto"

# Maximum number of files to process (useful for quick testing).
# Set to None to process the entire codebase.
MAX_FILES = None

# Set to True to ignore the checkpoint and rebuild the output file from scratch.
# If False, the pipeline resumes where the previous run stopped.
RESTART_FROM_SCRATCH = False

# Skip files whose content has not changed since the last run (hash cache).
USE_CACHE = False

# Delay in seconds between LLM calls to avoid rate limits.
API_DELAY_SECONDS = 0.5

# Enable detailed debug logging while the script runs.
VERBOSE_LOGGING = True

# ==============================================================================
# EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print(f"Starting Codebase Dataset Builder against: {CODEBASE_PATH}")
    run_pipeline(
        root_dir=CODEBASE_PATH,
        out_file=OUTPUT_DATASET_PATH,
        output_format=OUTPUT_FORMAT,
        mode=GENERATION_MODE,
        max_files=MAX_FILES,
        since_cache=USE_CACHE,
        restart=RESTART_FROM_SCRATCH,
        delay=API_DELAY_SECONDS,
        verbose=VERBOSE_LOGGING,
    )
