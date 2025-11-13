"""
Analysis functions for CPC18 LLM experiment results.
"""
import json
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_results(results_path: Path) -> List[Dict[str, Any]]:
    """
    Load experimental results from JSON file.

    Args:
        results_path: Path to results JSON file

    Returns:
        List of trial results
    """
    with open(results_path, 'r') as f:
        return json.load(f)


def results_to_dataframe(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Convert results to pandas DataFrame for analysis.

    Args:
        results: List of trial results

    Returns:
        DataFrame with trial data
    """
    rows = []

    for trial in results:
        row = {
            'trial_idx': trial['trial_idx'],
            'choice': trial['choice'],
            'temperature': trial['temperature'],
            'response': trial['response']
        }

        # Extract lottery A info
        if 'lottery_a' in trial:
            lottery_a = trial['lottery_a']
            row['lottery_a_outcome_1'] = lottery_a['outcomes'][0]
            row['lottery_a_outcome_2'] = lottery_a['outcomes'][1]
            row['lottery_a_prob_1'] = lottery_a['probabilities'][0]
            row['lottery_a_prob_2'] = lottery_a['probabilities'][1]

            # Expected value for lottery A
            row['lottery_a_ev'] = sum(
                o * p for o, p in zip(lottery_a['outcomes'], lottery_a['probabilities'])
            )

        # Extract lottery B info
        if 'lottery_b' in trial:
            lottery_b = trial['lottery_b']
            row['lottery_b_outcome_1'] = lottery_b['outcomes'][0]
            row['lottery_b_outcome_2'] = lottery_b['outcomes'][1]
            row['lottery_b_prob_1'] = lottery_b['probabilities'][0]
            row['lottery_b_prob_2'] = lottery_b['probabilities'][1]

            # Expected value for lottery B
            row['lottery_b_ev'] = sum(
                o * p for o, p in zip(lottery_b['outcomes'], lottery_b['probabilities'])
            )

        rows.append(row)

    return pd.DataFrame(rows)


def analyze_choice_consistency(df: pd.DataFrame) -> Dict[str, float]:
    """
    Analyze choice consistency and rationality metrics.

    Args:
        df: DataFrame with trial results

    Returns:
        Dictionary with analysis metrics
    """
    metrics = {}

    # Valid choice rate (excluding INVALID responses)
    metrics['valid_choice_rate'] = (df['choice'] != 'INVALID').mean()

    # Choice A rate (among valid choices)
    valid_df = df[df['choice'] != 'INVALID']
    if len(valid_df) > 0:
        metrics['choice_a_rate'] = (valid_df['choice'] == 'A').mean()
        metrics['choice_b_rate'] = (valid_df['choice'] == 'B').mean()

        # Expected value maximization rate
        if 'lottery_a_ev' in valid_df.columns and 'lottery_b_ev' in valid_df.columns:
            ev_correct = []
            for _, row in valid_df.iterrows():
                if row['lottery_a_ev'] > row['lottery_b_ev'] and row['choice'] == 'A':
                    ev_correct.append(True)
                elif row['lottery_b_ev'] > row['lottery_a_ev'] and row['choice'] == 'B':
                    ev_correct.append(True)
                elif row['lottery_a_ev'] == row['lottery_b_ev']:
                    ev_correct.append(None)  # Indifferent
                else:
                    ev_correct.append(False)

            ev_correct = [x for x in ev_correct if x is not None]
            if ev_correct:
                metrics['ev_maximization_rate'] = np.mean(ev_correct)

    return metrics


def plot_choice_distribution(df: pd.DataFrame, save_path: Path = None):
    """
    Plot distribution of choices.

    Args:
        df: DataFrame with trial results
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(8, 6))

    choice_counts = df['choice'].value_counts()
    sns.barplot(x=choice_counts.index, y=choice_counts.values)

    plt.title('Distribution of Choices')
    plt.xlabel('Choice')
    plt.ylabel('Count')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_ev_comparison(df: pd.DataFrame, save_path: Path = None):
    """
    Plot expected value comparisons and choices.

    Args:
        df: DataFrame with trial results
        save_path: Optional path to save figure
    """
    if 'lottery_a_ev' not in df.columns or 'lottery_b_ev' not in df.columns:
        print("Expected value data not available")
        return

    valid_df = df[df['choice'].isin(['A', 'B'])].copy()

    plt.figure(figsize=(10, 8))

    # Color by choice
    colors = valid_df['choice'].map({'A': 'blue', 'B': 'red'})

    plt.scatter(valid_df['lottery_a_ev'], valid_df['lottery_b_ev'],
                c=colors, alpha=0.6, s=50)

    # Add diagonal line (equal EV)
    max_ev = max(valid_df['lottery_a_ev'].max(), valid_df['lottery_b_ev'].max())
    plt.plot([0, max_ev], [0, max_ev], 'k--', alpha=0.5, label='Equal EV')

    plt.xlabel('Lottery A Expected Value')
    plt.ylabel('Lottery B Expected Value')
    plt.title('Expected Value Comparison by Choice')
    plt.legend(['Equal EV', 'Choice A', 'Choice B'])
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def generate_summary_report(results_path: Path, output_path: Path = None) -> str:
    """
    Generate a summary report of experimental results.

    Args:
        results_path: Path to results JSON file
        output_path: Optional path to save report

    Returns:
        Summary report as string
    """
    results = load_results(results_path)
    df = results_to_dataframe(results)
    metrics = analyze_choice_consistency(df)

    report = "=" * 60 + "\n"
    report += "CPC18 LLM EXPERIMENT SUMMARY REPORT\n"
    report += "=" * 60 + "\n\n"

    report += f"Total Trials: {len(df)}\n"
    report += f"Valid Choice Rate: {metrics.get('valid_choice_rate', 0):.2%}\n"
    report += f"Choice A Rate: {metrics.get('choice_a_rate', 0):.2%}\n"
    report += f"Choice B Rate: {metrics.get('choice_b_rate', 0):.2%}\n"

    if 'ev_maximization_rate' in metrics:
        report += f"EV Maximization Rate: {metrics['ev_maximization_rate']:.2%}\n"

    report += "\n" + "=" * 60 + "\n"

    if output_path:
        with open(output_path, 'w') as f:
            f.write(report)

    return report
