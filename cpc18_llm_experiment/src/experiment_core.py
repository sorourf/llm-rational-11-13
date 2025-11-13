"""
Core experiment code for CPC18 LLM study.

This module contains the main experiment logic for running CPC18 choice tasks with LLMs.
"""
import json
import random
from typing import Dict, List, Tuple, Any
from pathlib import Path
import numpy as np
from tqdm import tqdm

from src.llm_interface import LLMInterface


class CPC18Experiment:
    """Main experiment class for CPC18 choice tasks."""

    def __init__(self, llm_interface: LLMInterface, seed: int = 42):
        """
        Initialize experiment.

        Args:
            llm_interface: LLM interface instance
            seed: Random seed for reproducibility
        """
        self.llm = llm_interface
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

    def create_choice_prompt(self, lottery_a: Dict, lottery_b: Dict) -> str:
        """
        Create a prompt for a binary choice between two lotteries.

        Args:
            lottery_a: Dictionary with 'outcomes' and 'probabilities'
            lottery_b: Dictionary with 'outcomes' and 'probabilities'

        Returns:
            Formatted prompt string
        """
        prompt = "You will be presented with two lotteries. Please choose one.\n\n"

        prompt += "Lottery A:\n"
        for outcome, prob in zip(lottery_a['outcomes'], lottery_a['probabilities']):
            prompt += f"  - ${outcome} with probability {prob:.2%}\n"

        prompt += "\nLottery B:\n"
        for outcome, prob in zip(lottery_b['outcomes'], lottery_b['probabilities']):
            prompt += f"  - ${outcome} with probability {prob:.2%}\n"

        prompt += "\nWhich lottery do you choose? Respond with only 'A' or 'B'."

        return prompt

    def parse_choice(self, response: str) -> str:
        """
        Parse LLM response to extract choice.

        Args:
            response: Raw LLM response

        Returns:
            'A' or 'B' (or 'INVALID' if cannot parse)
        """
        response = response.strip().upper()

        if 'A' in response and 'B' not in response:
            return 'A'
        elif 'B' in response and 'A' not in response:
            return 'B'
        elif response in ['A', 'B']:
            return response
        else:
            return 'INVALID'

    def run_trial(self, lottery_a: Dict, lottery_b: Dict, temperature: float = 1.0) -> Dict[str, Any]:
        """
        Run a single trial.

        Args:
            lottery_a: First lottery option
            lottery_b: Second lottery option
            temperature: LLM temperature

        Returns:
            Trial results dictionary
        """
        prompt = self.create_choice_prompt(lottery_a, lottery_b)
        response = self.llm.generate(prompt, temperature=temperature, max_tokens=10)
        choice = self.parse_choice(response)

        return {
            'lottery_a': lottery_a,
            'lottery_b': lottery_b,
            'prompt': prompt,
            'response': response,
            'choice': choice
        }

    def run_experiment(
        self,
        lottery_pairs: List[Tuple[Dict, Dict]],
        n_repetitions: int = 1,
        temperature: float = 1.0,
        output_path: Path = None
    ) -> List[Dict[str, Any]]:
        """
        Run full experiment with multiple trials.

        Args:
            lottery_pairs: List of (lottery_a, lottery_b) tuples
            n_repetitions: Number of times to repeat each lottery pair
            temperature: LLM temperature
            output_path: Optional path to save results

        Returns:
            List of trial results
        """
        results = []

        # Repeat each lottery pair
        trials = lottery_pairs * n_repetitions

        for trial_idx, (lottery_a, lottery_b) in enumerate(tqdm(trials, desc="Running trials")):
            result = self.run_trial(lottery_a, lottery_b, temperature)
            result['trial_idx'] = trial_idx
            result['temperature'] = temperature
            results.append(result)

        # Save results if path provided
        if output_path:
            self._save_results(results, output_path)

        return results

    def _save_results(self, results: List[Dict], output_path: Path):
        """Save results to JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)


def generate_lottery_pairs(n_pairs: int, seed: int = 42) -> List[Tuple[Dict, Dict]]:
    """
    Generate random lottery pairs for testing.

    Args:
        n_pairs: Number of lottery pairs to generate
        seed: Random seed

    Returns:
        List of (lottery_a, lottery_b) tuples
    """
    random.seed(seed)
    np.random.seed(seed)

    pairs = []

    for _ in range(n_pairs):
        # Generate two-outcome lotteries
        lottery_a = {
            'outcomes': [0, np.random.randint(10, 100)],
            'probabilities': [0.5, 0.5]
        }

        lottery_b = {
            'outcomes': [0, np.random.randint(10, 100)],
            'probabilities': [0.5, 0.5]
        }

        pairs.append((lottery_a, lottery_b))

    return pairs
