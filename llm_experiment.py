# llm_experiment.py

import anthropic
import openai
from typing import List, Callable
import json
import time
from pathlib import Path

# ============================================================================
# LLM INTERFACE
# ============================================================================

class LLMInterface:
    """Interface for querying different LLM APIs"""

    def __init__(self, model_name: str, api_key: str = None):
        self.model_name = model_name
        self.api_key = api_key

        # Initialize appropriate client
        if 'gpt' in model_name.lower() or 'o1' in model_name.lower():
            self.client = openai.OpenAI(api_key=api_key)
            self.query_function = self._query_openai
        elif 'claude' in model_name.lower():
            self.client = anthropic.Anthropic(api_key=api_key)
            self.query_function = self._query_anthropic
        else:
            raise ValueError(f"Unknown model family: {model_name}")

    def _query_openai(self, context: List[str], prompt: str) -> str:
        """Query OpenAI models"""
        # Combine context into messages
        messages = []

        # System message
        messages.append({
            "role": "system",
            "content": "You are a participant in a decision-making experiment. Follow the instructions carefully and make your choices."
        })

        # Add context as user/assistant alternation
        for i, ctx in enumerate(context):
            role = "user" if i % 2 == 0 else "assistant"
            messages.append({"role": role, "content": ctx})

        # Add current prompt
        messages.append({"role": "user", "content": prompt})

        # Query
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=1.0,
            max_tokens=100  # Short responses expected
        )

        return response.choices[0].message.content

    def _query_anthropic(self, context: List[str], prompt: str) -> str:
        """Query Anthropic Claude models"""
        # Combine context
        full_context = "\n\n".join(context) + "\n\n" + prompt

        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=100,
            temperature=1.0,
            messages=[
                {"role": "user", "content": full_context}
            ]
        )

        return response.content[0].text

    def query(self, context: List[str], prompt: str) -> str:
        """Main query method"""
        return self.query_function(context, prompt)

# ============================================================================
# EXPERIMENT ORCHESTRATOR
# ============================================================================

def run_cpc18_experiment(
    model_name: str,
    api_key: str,
    problems_file: str,
    set_number: int = 6,
    seed: int = 42,
    condition: str = 'ByProb',
    output_dir: str = 'results'
):
    """
    Run the complete CPC18 experiment for one model

    Args:
        model_name: Name of the LLM (e.g., 'gpt-4', 'claude-sonnet-4')
        api_key: API key for the model
        problems_file: Path to CPC18 problems Excel file
        set_number: Which set of 30 problems to use (6 or 7 recommended)
        seed: Random seed for reproducibility
        condition: 'ByProb' (standard) or 'Isolated' (control)
        output_dir: Where to save results
    """

    # Setup
    print(f"\n{'='*70}")
    print(f"CPC18 EXPERIMENT: {model_name}")
    print(f"Condition: {condition}, Seed: {seed}")
    print(f"{'='*70}\n")

    # Load problems
    from experiment_code import load_problems_from_excel, ExperimentRunner
    problems = load_problems_from_excel(problems_file, set_number=set_number)
    print(f"Loaded {len(problems)} problems from Set {set_number}")

    # Initialize LLM
    llm = LLMInterface(model_name, api_key)

    # Initialize experiment runner
    runner = ExperimentRunner(problems, seed=seed)

    # Define query function
    def query_function(context: List[str], prompt: str) -> str:
        try:
            response = llm.query(context, prompt)
            time.sleep(0.5)  # Rate limiting
            return response
        except Exception as e:
            print(f"Error querying LLM: {e}")
            return "I choose: A"  # Default fallback

    # Run experiment
    print("Starting experiment...")
    start_time = time.time()

    results = runner.run_full_experiment(query_function, condition=condition)

    elapsed = time.time() - start_time
    print(f"\nExperiment completed in {elapsed/60:.1f} minutes")

    # Save results
    Path(output_dir).mkdir(exist_ok=True)
    output_file = f"{output_dir}/{model_name.replace('/', '-')}_{condition}_seed{seed}.json"

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {output_file}")

    # Quick analysis
    from experiment_code import ResultsAnalyzer
    analyzer = ResultsAnalyzer()

    choice_props = analyzer.compute_choice_proportions(results)
    print("\n" + "="*70)
    print("PRELIMINARY RESULTS")
    print("="*70)
    print(f"\nOverall proportion choosing B: {choice_props['prop_b'].mean():.3f}")
    print(f"\nBy block:")
    for block in range(1, 6):
        block_data = choice_props[choice_props['block'] == block]
        print(f"  Block {block}: {block_data['prop_b'].mean():.3f}")

    return results

# ============================================================================
# BATCH RUNNER
# ============================================================================

def run_multiple_conditions(
    model_names: List[str],
    api_keys: dict,
    problems_file: str,
    seeds: List[int] = [42, 43, 44],
    conditions: List[str] = ['ByProb', 'Isolated']
):
    """Run experiments across multiple models, seeds, and conditions"""

    for model_name in model_names:
        for seed in seeds:
            for condition in conditions:
                try:
                    run_cpc18_experiment(
                        model_name=model_name,
                        api_key=api_keys[model_name],
                        problems_file=problems_file,
                        seed=seed,
                        condition=condition
                    )
                except Exception as e:
                    print(f"Error running {model_name}, seed {seed}, {condition}: {e}")
                    continue

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Example: Run for one model
    run_cpc18_experiment(
        model_name='gpt-4',
        api_key='your-api-key-here',
        problems_file='/mnt/user-data/uploads/cpc18-all-210-problems-detailed-distributions-aggregate-results_1_.xlsx',
        set_number=6,
        seed=42,
        condition='ByProb'
    )
