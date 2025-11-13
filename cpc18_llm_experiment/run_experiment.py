"""
Main script to run CPC18 LLM experiments.

Usage:
    python run_experiment.py --model gpt-4 --n-trials 100
"""
import argparse
from datetime import datetime
from pathlib import Path

import config
from src.llm_interface import create_llm_interface
from src.experiment_core import CPC18Experiment, generate_lottery_pairs
from src.analysis import generate_summary_report


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description='Run CPC18 LLM experiment')

    parser.add_argument(
        '--model',
        type=str,
        default='gpt-3.5-turbo',
        choices=list(config.MODELS.keys()),
        help='LLM model to use'
    )

    parser.add_argument(
        '--n-trials',
        type=int,
        default=100,
        help='Number of lottery pairs to test'
    )

    parser.add_argument(
        '--n-repetitions',
        type=int,
        default=1,
        help='Number of times to repeat each lottery pair'
    )

    parser.add_argument(
        '--temperature',
        type=float,
        default=1.0,
        help='LLM temperature parameter'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )

    parser.add_argument(
        '--output-dir',
        type=Path,
        default=config.RAW_RESULTS_DIR,
        help='Directory to save results'
    )

    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()

    # Get model configuration
    model_config = config.MODELS[args.model]
    provider = model_config['provider']
    model = model_config['model']

    print("=" * 60)
    print("CPC18 LLM EXPERIMENT")
    print("=" * 60)
    print(f"Model: {args.model} ({provider}/{model})")
    print(f"Number of trials: {args.n_trials}")
    print(f"Repetitions: {args.n_repetitions}")
    print(f"Temperature: {args.temperature}")
    print(f"Random seed: {args.seed}")
    print("=" * 60)
    print()

    # Initialize LLM interface
    print("Initializing LLM interface...")
    llm = create_llm_interface(provider, model)

    # Initialize experiment
    print("Setting up experiment...")
    experiment = CPC18Experiment(llm, seed=args.seed)

    # Generate lottery pairs
    print(f"Generating {args.n_trials} lottery pairs...")
    lottery_pairs = generate_lottery_pairs(args.n_trials, seed=args.seed)

    # Create output filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"{args.model}_{timestamp}.json"
    output_path = args.output_dir / output_filename

    # Run experiment
    print("Running experiment...")
    results = experiment.run_experiment(
        lottery_pairs=lottery_pairs,
        n_repetitions=args.n_repetitions,
        temperature=args.temperature,
        output_path=output_path
    )

    print(f"\nExperiment complete! Results saved to: {output_path}")

    # Generate and display summary report
    print("\nGenerating summary report...")
    report_path = config.PROCESSED_RESULTS_DIR / f"{args.model}_{timestamp}_report.txt"
    report = generate_summary_report(output_path, report_path)
    print(report)
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
