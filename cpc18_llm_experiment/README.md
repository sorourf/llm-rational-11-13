# CPC18 LLM Experiment

This project implements experiments to test Large Language Models (LLMs) on CPC18 choice tasks.

## Project Structure

```
cpc18_llm_experiment/
├── .env                          # API keys (DO NOT commit to git)
├── .gitignore                   # Git ignore file
├── requirements.txt             # Python dependencies
├── config.py                    # Configuration
├── src/
│   ├── __init__.py
│   ├── experiment_core.py      # Main experiment code
│   ├── llm_interface.py        # LLM API interface
│   └── analysis.py             # Analysis functions
├── data/
│   ├── raw/                    # Original CPC18 data files
│   └── generated/              # Generated outcomes
├── results/                     # Experimental results
│   ├── raw/                    # Raw JSON results
│   └── processed/              # Analyzed results
├── notebooks/                   # Jupyter notebooks for analysis
└── run_experiment.py           # Main script to run experiments
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API keys:**
   - Copy `.env` and add your API keys:
   ```bash
   OPENAI_API_KEY=your_openai_api_key_here
   ANTHROPIC_API_KEY=your_anthropic_api_key_here
   ```

## Usage

### Running an Experiment

Basic usage:
```bash
python run_experiment.py --model gpt-4 --n-trials 100
```

With custom parameters:
```bash
python run_experiment.py \
  --model claude-3-opus \
  --n-trials 200 \
  --n-repetitions 3 \
  --temperature 0.7 \
  --seed 42
```

### Available Models

- `gpt-4`
- `gpt-3.5-turbo`
- `claude-3-opus`
- `claude-3-sonnet`

### Command-line Arguments

- `--model`: LLM model to use (default: gpt-3.5-turbo)
- `--n-trials`: Number of lottery pairs to test (default: 100)
- `--n-repetitions`: Repeat each pair N times (default: 1)
- `--temperature`: LLM temperature parameter (default: 1.0)
- `--seed`: Random seed for reproducibility (default: 42)
- `--output-dir`: Directory to save results (default: results/raw/)

## Analysis

Results are automatically analyzed and saved to `results/processed/`. You can also use the Jupyter notebooks in the `notebooks/` directory for custom analysis.

### Loading and Analyzing Results

```python
from src.analysis import load_results, results_to_dataframe, analyze_choice_consistency

# Load results
results = load_results('results/raw/gpt-4_20240101_120000.json')

# Convert to DataFrame
df = results_to_dataframe(results)

# Analyze
metrics = analyze_choice_consistency(df)
print(metrics)
```

## Development

### Adding New LLM Providers

1. Update `src/llm_interface.py` to add support for the new provider
2. Add the provider configuration to `config.py`
3. Update the model choices in `run_experiment.py`

### Custom Lottery Pairs

To use custom lottery pairs instead of random generation, modify the `generate_lottery_pairs` function in `src/experiment_core.py` or load them from `data/raw/`.

## License

MIT License
