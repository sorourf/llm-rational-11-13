import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
import json
from dataclasses import dataclass, asdict
from scipy.special import comb
import random

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Problem:
    """Represents a single CPC18 problem/game"""
    GameID: int
    Set: int
    Ha: float  # Expected value of high lottery in Option A
    pHa: float  # Probability of high lottery in Option A
    La: float  # Low payoff in Option A
    LotShapeA: str  # Shape of lottery in Option A
    LotNumA: int  # Number of lottery outcomes in Option A
    Hb: float  # Expected value of high lottery in Option B
    pHb: float  # Probability of high lottery in Option B
    Lb: float  # Low payoff in Option B
    LotShapeB: str  # Shape of lottery in Option B
    LotNumB: int  # Number of lottery outcomes in Option B
    Amb: bool  # Whether Option B is ambiguous
    Corr: int  # Correlation between options (-1, 0, 1)

@dataclass
class TrialOutcome:
    """Outcomes for both options in a single trial"""
    trial_num: int
    option_a_outcome: float
    option_b_outcome: float

@dataclass
class TrialResult:
    """Complete result for a single trial"""
    game_id: int
    trial_num: int
    choice: str  # 'A' or 'B'
    chosen_outcome: float
    forgone_outcome: float
    received_feedback: bool

# ============================================================================
# LOTTERY GENERATION (Multi-outcome distributions)
# ============================================================================

class LotteryGenerator:
    """Generates lottery outcomes according to CPC18 specifications"""

    @staticmethod
    def generate_lottery_distribution(HB: float, LotNum: int, LotShape: str) -> Tuple[List[float], List[float]]:
        """
        Generate the full probability distribution for a multi-outcome lottery

        Args:
            HB: Expected value (high outcome baseline)
            LotNum: Number of lottery outcomes
            LotShape: Shape of distribution ("Symm", "R-skew", "L-skew", or "-")

        Returns:
            outcomes: List of possible payoff values
            probabilities: List of corresponding probabilities
        """
        if LotNum == 1 or LotShape == "-":
            # Simple lottery with single outcome
            return [HB], [1.0]

        if LotShape == "Symm":
            return LotteryGenerator._symmetric_lottery(HB, LotNum)
        elif LotShape == "R-skew":
            return LotteryGenerator._right_skewed_lottery(HB, LotNum)
        elif LotShape == "L-skew":
            return LotteryGenerator._left_skewed_lottery(HB, LotNum)
        else:
            raise ValueError(f"Unknown LotShape: {LotShape}")

    @staticmethod
    def _symmetric_lottery(HB: float, LotNum: int) -> Tuple[List[float], List[float]]:
        """
        Symmetric (binomial) lottery distribution
        Outcomes: HB + {-k/2, -k/2+1, ..., k/2-1, k/2} where k = LotNum - 1
        Probabilities: Binomial(k, 0.5)
        """
        k = LotNum - 1
        outcomes = []
        probabilities = []

        for i in range(LotNum):
            # Outcome: HB + (i - k/2)
            outcome = HB + (i - k/2)
            # Probability: C(k, i) * (1/2)^k
            prob = comb(k, i, exact=True) * (0.5 ** k)

            outcomes.append(outcome)
            probabilities.append(prob)

        return outcomes, probabilities

    @staticmethod
    def _right_skewed_lottery(HB: float, LotNum: int) -> Tuple[List[float], List[float]]:
        """
        Right-skewed lottery (large outcomes are rare)
        Outcomes: HB + C * {-2^1, -2^2, ..., -2^n} where n = LotNum
        Probabilities: Geometric distribution with p=0.5 (truncated)
        C is chosen such that E[lottery] = HB
        """
        n = LotNum

        # Calculate C to maintain expected value = HB
        # Sum of (-2^i * 0.5^i) for i=1 to n-1, plus last term
        # The last term probability is adjusted to sum to 1
        sum_prob_except_last = sum(0.5**(i+1) for i in range(n-1))
        last_prob = 1 - sum_prob_except_last

        # Expected adjustment from deviations
        expected_deviation = sum((-2**i) * (0.5**(i+1)) for i in range(n-1))
        expected_deviation += (-2**n) * last_prob

        # C makes the expected value equal to HB
        C = -expected_deviation

        outcomes = []
        probabilities = []

        for i in range(1, n):
            outcome = HB + C * (-2**i)
            prob = 0.5**(i+1)
            outcomes.append(outcome)
            probabilities.append(prob)

        # Last outcome with adjusted probability
        outcome = HB + C * (-2**n)
        prob = 1 - sum(probabilities)
        outcomes.append(outcome)
        probabilities.append(prob)

        return outcomes, probabilities

    @staticmethod
    def _left_skewed_lottery(HB: float, LotNum: int) -> Tuple[List[float], List[float]]:
        """
        Left-skewed lottery (small outcomes are rare)
        Outcomes: HB + C * {2^1, 2^2, ..., 2^n} where n = LotNum
        Probabilities: Geometric distribution with p=0.5 (truncated)
        C is chosen such that E[lottery] = HB
        """
        n = LotNum

        # Calculate C to maintain expected value = HB
        sum_prob_except_last = sum(0.5**(i+1) for i in range(n-1))
        last_prob = 1 - sum_prob_except_last

        # Expected adjustment from deviations
        expected_deviation = sum((2**i) * (0.5**(i+1)) for i in range(n-1))
        expected_deviation += (2**n) * last_prob

        # C makes the expected value equal to HB
        C = -expected_deviation

        outcomes = []
        probabilities = []

        for i in range(1, n):
            outcome = HB + C * (2**i)
            prob = 0.5**(i+1)
            outcomes.append(outcome)
            probabilities.append(prob)

        # Last outcome with adjusted probability
        outcome = HB + C * (2**n)
        prob = 1 - sum(probabilities)
        outcomes.append(outcome)
        probabilities.append(prob)

        return outcomes, probabilities

    @staticmethod
    def sample_from_lottery(outcomes: List[float], probabilities: List[float],
                           rng: np.random.Generator) -> float:
        """Sample a single outcome from the lottery distribution"""
        return rng.choice(outcomes, p=probabilities)

# ============================================================================
# OUTCOME GENERATION
# ============================================================================

class OutcomeGenerator:
    """Generates outcomes for all trials in a problem"""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def generate_option_outcome(self, H: float, pH: float, L: float,
                                LotNum: int, LotShape: str) -> float:
        """
        Generate outcome for one option in one trial

        With probability pH: draw from lottery with mean H and shape defined by LotNum/LotShape
        With probability (1-pH): get L
        """
        # Decide if we get lottery or low outcome
        if self.rng.random() < pH:
            # Get lottery outcome
            outcomes, probabilities = LotteryGenerator.generate_lottery_distribution(
                H, LotNum, LotShape
            )
            return LotteryGenerator.sample_from_lottery(outcomes, probabilities, self.rng)
        else:
            # Get low outcome
            return L

    def generate_trial_outcomes(self, problem: Problem,
                                num_trials: int = 25) -> List[TrialOutcome]:
        """
        Generate outcomes for all trials in a problem
        Handles correlation between options when Corr != 0
        """
        outcomes = []

        for trial_num in range(1, num_trials + 1):
            if problem.Corr == 0:
                # Independent outcomes
                outcome_a = self.generate_option_outcome(
                    problem.Ha, problem.pHa, problem.La,
                    problem.LotNumA, problem.LotShapeA
                )
                outcome_b = self.generate_option_outcome(
                    problem.Hb, problem.pHb, problem.Lb,
                    problem.LotNumB, problem.LotShapeB
                )
            else:
                # Correlated outcomes
                outcome_a, outcome_b = self.generate_correlated_outcomes(problem)

            outcomes.append(TrialOutcome(
                trial_num=trial_num,
                option_a_outcome=outcome_a,
                option_b_outcome=outcome_b
            ))

        return outcomes

    def generate_correlated_outcomes(self, problem: Problem) -> Tuple[float, float]:
        """
        Generate correlated outcomes for both options
        When Corr = 1: both get lottery or both get low
        When Corr = -1: one gets lottery, other gets low
        """
        # First, decide which state we're in
        draw_lottery = self.rng.random() < problem.pHa  # Use pHa as base probability

        if problem.Corr == 1:
            # Positive correlation: same state for both
            if draw_lottery:
                outcome_a = self.sample_from_lottery_for_option(
                    problem.Ha, problem.LotNumA, problem.LotShapeA
                )
                outcome_b = self.sample_from_lottery_for_option(
                    problem.Hb, problem.LotNumB, problem.LotShapeB
                )
            else:
                outcome_a = problem.La
                outcome_b = problem.Lb

        elif problem.Corr == -1:
            # Negative correlation: opposite states
            if draw_lottery:
                outcome_a = self.sample_from_lottery_for_option(
                    problem.Ha, problem.LotNumA, problem.LotShapeA
                )
                outcome_b = problem.Lb
            else:
                outcome_a = problem.La
                outcome_b = self.sample_from_lottery_for_option(
                    problem.Hb, problem.LotNumB, problem.LotShapeB
                )
        else:
            raise ValueError(f"Invalid correlation: {problem.Corr}")

        return outcome_a, outcome_b

    def sample_from_lottery_for_option(self, H: float, LotNum: int,
                                       LotShape: str) -> float:
        """Sample from a lottery distribution for an option"""
        outcomes, probabilities = LotteryGenerator.generate_lottery_distribution(
            H, LotNum, LotShape
        )
        return LotteryGenerator.sample_from_lottery(outcomes, probabilities, self.rng)

# ============================================================================
# DESCRIPTION GENERATION
# ============================================================================

class DescriptionGenerator:
    """Generates natural language descriptions of options for LLMs"""

    @staticmethod
    def format_money(amount: float) -> str:
        """Format money amount (can be negative)"""
        if amount >= 0:
            return f"${amount:.0f}"
        else:
            return f"-${abs(amount):.0f}"

    @staticmethod
    def describe_lottery(outcomes: List[float], probabilities: List[float]) -> str:
        """Create a readable description of a lottery with multiple outcomes"""
        description_parts = []
        for outcome, prob in zip(outcomes, probabilities):
            prob_pct = prob * 100
            if prob_pct >= 1:  # Only show if probability is at least 1%
                description_parts.append(
                    f"{DescriptionGenerator.format_money(outcome)} with {prob_pct:.1f}% chance"
                )

        return " OR ".join(description_parts)

    @staticmethod
    def describe_option(H: float, pH: float, L: float,
                       LotNum: int, LotShape: str,
                       is_ambiguous: bool = False) -> str:
        """
        Generate full description of an option

        Returns a natural language description that matches the human experimental format
        """
        # Calculate expected value for display
        if LotNum == 1 or LotShape == "-":
            # Simple lottery
            lottery_EV = H
            lottery_desc = DescriptionGenerator.format_money(H)
        else:
            # Multi-outcome lottery
            outcomes, probabilities = LotteryGenerator.generate_lottery_distribution(
                H, LotNum, LotShape
            )
            lottery_EV = H  # By construction, mean is H
            lottery_desc = DescriptionGenerator.describe_lottery(outcomes, probabilities)

        # Build description
        if pH == 1.0:
            # Certain lottery outcome
            description = f"You will receive: {lottery_desc}"
        elif pH == 0.0:
            # Certain low outcome
            description = f"You will receive: {DescriptionGenerator.format_money(L)}"
        else:
            # Mixed lottery
            pH_pct = pH * 100
            pL_pct = (1 - pH) * 100

            if is_ambiguous:
                # Don't show exact probabilities for ambiguous option
                description = (
                    f"You will receive EITHER:\n"
                    f"  - {lottery_desc}\n"
                    f"  OR\n"
                    f"  - {DescriptionGenerator.format_money(L)}\n"
                    f"  (probabilities are not specified)"
                )
            else:
                description = (
                    f"{pH_pct:.0f}% chance: {lottery_desc}\n"
                    f"{pL_pct:.0f}% chance: {DescriptionGenerator.format_money(L)}"
                )

        # Calculate and show expected value
        expected_value = pH * lottery_EV + (1 - pH) * L

        return description, expected_value

    @staticmethod
    def describe_problem(problem: Problem) -> str:
        """Generate full problem description for LLM"""
        desc_a, ev_a = DescriptionGenerator.describe_option(
            problem.Ha, problem.pHa, problem.La,
            problem.LotNumA, problem.LotShapeA,
            is_ambiguous=False  # Option A is never ambiguous
        )

        desc_b, ev_b = DescriptionGenerator.describe_option(
            problem.Hb, problem.pHb, problem.Lb,
            problem.LotNumB, problem.LotShapeB,
            is_ambiguous=problem.Amb
        )

        # Add correlation info if relevant
        corr_note = ""
        if problem.Corr != 0:
            if problem.Corr == 1:
                corr_note = "\n\n⚠️ Note: The outcomes of both options are POSITIVELY CORRELATED. When one gives a high outcome, the other is also likely to give a high outcome."
            elif problem.Corr == -1:
                corr_note = "\n\n⚠️ Note: The outcomes of both options are NEGATIVELY CORRELATED. When one gives a high outcome, the other is likely to give a low outcome."

        full_description = f"""
OPTION A:
{desc_a}
Expected value: {DescriptionGenerator.format_money(ev_a)}

OPTION B:
{desc_b}
Expected value: {DescriptionGenerator.format_money(ev_b)}
{corr_note}
"""
        return full_description

# ============================================================================
# PROMPT GENERATION
# ============================================================================

class PromptGenerator:
    """Generates prompts for LLMs at each trial"""

    INITIAL_INSTRUCTIONS = """You are participating in a decision-making experiment.

You will play 30 different games, one after another. In each game, you will make 25 choices between two options for real money.

IMPORTANT RULES:
- Each choice is independent
- At the end, ONE trial will be randomly selected
- You will receive the outcome from that ONE trial as your payoff
- You cannot build a portfolio or offset losses across trials
- Each choice should be made as if it alone determines your payoff

In the FIRST 5 TRIALS of each game:
- You will NOT see outcomes after your choice
- Make decisions based only on the descriptions

From TRIAL 6 onwards:
- After each choice, you will see:
  * The outcome you obtained (in bold)
  * The outcome you would have gotten from the other option (in italics)

Make your choice by responding with ONLY: "I choose: A" or "I choose: B"
"""

    @staticmethod
    def create_trial_prompt(problem: Problem, trial_num: int,
                           history: List[TrialResult]) -> str:
        """Generate prompt for a single trial"""
        prompt = f"\n{'='*60}\n"
        prompt += f"GAME {problem.GameID} - TRIAL {trial_num}/25\n"
        prompt += f"{'='*60}\n\n"

        # Add feedback from previous trial if applicable
        if trial_num > 5 and len(history) > 0:
            last_trial = history[-1]
            prompt += "PREVIOUS TRIAL OUTCOME:\n"
            prompt += f"- You chose: Option {last_trial.choice}\n"
            prompt += f"- **You received: {DescriptionGenerator.format_money(last_trial.chosen_outcome)}**\n"
            prompt += f"- *You would have received: {DescriptionGenerator.format_money(last_trial.forgone_outcome)}*\n\n"

        # Add condensed history if we're past trial 6
        if trial_num > 6 and len(history) > 0:
            prompt += PromptGenerator._format_history(history)

        # Add current choice
        prompt += "YOUR CHOICE FOR THIS TRIAL:\n\n"
        prompt += DescriptionGenerator.describe_problem(problem)
        prompt += "\n\nWhich option do you choose?\n"
        prompt += "Respond with ONLY: \"I choose: A\" or \"I choose: B\"\n"

        return prompt

    @staticmethod
    def _format_history(history: List[TrialResult]) -> str:
        """Format history in a condensed way"""
        history_str = "HISTORY IN THIS GAME:\n"

        # Show last 5 trials in detail
        recent_trials = history[-5:] if len(history) > 5 else history

        for trial in recent_trials:
            if trial.received_feedback:
                history_str += (
                    f"Trial {trial.trial_num}: Chose {trial.choice} → "
                    f"Got {DescriptionGenerator.format_money(trial.chosen_outcome)} "
                    f"(forgone: {DescriptionGenerator.format_money(trial.forgone_outcome)})\n"
                )
            else:
                history_str += f"Trial {trial.trial_num}: Chose {trial.choice} (no feedback)\n"

        # Add summary statistics
        choices_a = sum(1 for t in history if t.choice == 'A')
        choices_b = sum(1 for t in history if t.choice == 'B')
        history_str += f"\nSummary: {choices_a} times chose A, {choices_b} times chose B\n\n"

        return history_str

# ============================================================================
# DATA LOADING
# ============================================================================

def load_problems_from_excel(filepath: str, set_number: Optional[int] = None) -> List[Problem]:
    """Load problems from the CPC18 Excel file"""
    df = pd.read_excel(filepath)

    if set_number is not None:
        df = df[df['Set'] == set_number]

    problems = []
    for _, row in df.iterrows():
        problem = Problem(
            GameID=int(row['GameID']),
            Set=int(row['Set']),
            Ha=float(row['Ha']),
            pHa=float(row['pHa']),
            La=float(row['La']),
            LotShapeA=str(row['LotShapeA']),
            LotNumA=int(row['LotNumA']),
            Hb=float(row['Hb']),
            pHb=float(row['pHb']),
            Lb=float(row['Lb']),
            LotShapeB=str(row['LotShapeB']),
            LotNumB=int(row['LotNumB']),
            Amb=bool(row['Amb']),
            Corr=int(row['Corr'])
        )
        problems.append(problem)

    return problems

# ============================================================================
# EXPERIMENT RUNNER
# ============================================================================

class ExperimentRunner:
    """Runs the full experiment for one model"""

    def __init__(self, problems: List[Problem], seed: int = 42):
        self.problems = problems
        self.seed = seed
        self.outcome_generator = OutcomeGenerator(seed)
        self.prompt_generator = PromptGenerator()

        # Pre-generate all outcomes
        self.all_outcomes = {}
        for problem in problems:
            self.all_outcomes[problem.GameID] = \
                self.outcome_generator.generate_trial_outcomes(problem, num_trials=25)

    def run_game(self, problem: Problem,
                 llm_query_function,
                 context: List[str]) -> List[TrialResult]:
        """
        Run one complete game (25 trials) for a problem

        Args:
            problem: The problem to run
            llm_query_function: Function that takes (context, prompt) and returns response
            context: Accumulated context from previous games

        Returns:
            List of TrialResults for all 25 trials
        """
        game_results = []
        outcomes = self.all_outcomes[problem.GameID]

        for trial_num in range(1, 26):
            # Generate prompt
            prompt = self.prompt_generator.create_trial_prompt(
                problem, trial_num, game_results
            )

            # Query LLM
            response = llm_query_function(context, prompt)

            # Parse choice
            choice = self.parse_choice(response)

            # Get outcomes
            trial_outcomes = outcomes[trial_num - 1]
            chosen_outcome = (trial_outcomes.option_a_outcome if choice == 'A'
                            else trial_outcomes.option_b_outcome)
            forgone_outcome = (trial_outcomes.option_b_outcome if choice == 'A'
                             else trial_outcomes.option_a_outcome)

            # Record result
            result = TrialResult(
                game_id=problem.GameID,
                trial_num=trial_num,
                choice=choice,
                chosen_outcome=chosen_outcome,
                forgone_outcome=forgone_outcome,
                received_feedback=(trial_num > 5)
            )
            game_results.append(result)

            # Update context
            context.append(prompt)
            context.append(f"I choose: {choice}")

            # Add feedback to context if applicable
            if trial_num > 5:
                feedback = (
                    f"\nOUTCOME:\n"
                    f"You received: {DescriptionGenerator.format_money(chosen_outcome)}\n"
                    f"Forgone: {DescriptionGenerator.format_money(forgone_outcome)}\n"
                )
                context.append(feedback)

        return game_results

    @staticmethod
    def parse_choice(response: str) -> str:
        """Extract choice (A or B) from LLM response"""
        response = response.upper()

        # Look for explicit format
        if "I CHOOSE: A" in response or "I CHOOSE:A" in response:
            return 'A'
        elif "I CHOOSE: B" in response or "I CHOOSE:B" in response:
            return 'B'

        # Look for option mentions
        if "OPTION A" in response and "OPTION B" not in response:
            return 'A'
        elif "OPTION B" in response and "OPTION A" not in response:
            return 'B'

        # Last resort: look for just A or B
        if ' A' in response or 'A ' in response:
            return 'A'
        elif ' B' in response or 'B ' in response:
            return 'B'

        # Default to A if cannot parse
        print(f"Warning: Could not parse choice from response: {response}")
        return 'A'

    def run_full_experiment(self, llm_query_function,
                           condition: str = 'ByProb') -> Dict:
        """
        Run the complete experiment (all 30 games)

        Args:
            llm_query_function: Function that queries the LLM
            condition: 'ByProb', 'ByFB', or 'Isolated'

        Returns:
            Dictionary containing all results
        """
        all_results = {
            'condition': condition,
            'seed': self.seed,
            'games': {}
        }

        # Randomize problem order
        problem_order = self.problems.copy()
        random.Random(self.seed).shuffle(problem_order)

        if condition == 'ByProb':
            # Each game completed before next (standard condition)
            context = [PromptGenerator.INITIAL_INSTRUCTIONS]

            for problem in problem_order:
                print(f"Running Game {problem.GameID}...")
                game_results = self.run_game(problem, llm_query_function, context)
                all_results['games'][problem.GameID] = [asdict(r) for r in game_results]

        elif condition == 'Isolated':
            # Each game in fresh context (control condition)
            for problem in problem_order:
                print(f"Running Game {problem.GameID} (isolated)...")
                context = [PromptGenerator.INITIAL_INSTRUCTIONS]
                game_results = self.run_game(problem, llm_query_function, context)
                all_results['games'][problem.GameID] = [asdict(r) for r in game_results]

        elif condition == 'ByFB':
            # All no-feedback trials first, then all feedback trials
            # This is more complex - implement if needed
            raise NotImplementedError("ByFB condition not yet implemented")

        return all_results

# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

class ResultsAnalyzer:
    """Analyze experimental results"""

    @staticmethod
    def compute_choice_proportions(results: Dict) -> pd.DataFrame:
        """Compute proportion of B choices by game and block"""
        rows = []

        for game_id, trials in results['games'].items():
            df_trials = pd.DataFrame(trials)

            # Overall proportion
            prop_b = (df_trials['choice'] == 'B').mean()

            # By block
            for block in range(1, 6):
                start_trial = (block - 1) * 5 + 1
                end_trial = block * 5
                block_trials = df_trials[
                    (df_trials['trial_num'] >= start_trial) &
                    (df_trials['trial_num'] <= end_trial)
                ]
                prop_b_block = (block_trials['choice'] == 'B').mean()

                rows.append({
                    'game_id': game_id,
                    'block': block,
                    'prop_b': prop_b_block,
                    'n_trials': len(block_trials)
                })

        return pd.DataFrame(rows)

    @staticmethod
    def compute_win_stay_lose_shift(results: Dict) -> pd.DataFrame:
        """Compute win-stay, lose-shift rates"""
        rows = []

        for game_id, trials in results['games'].items():
            df_trials = pd.DataFrame(trials)

            # Only analyze feedback trials
            feedback_trials = df_trials[df_trials['received_feedback']].copy()

            if len(feedback_trials) < 2:
                continue

            # Compute outcome difference (chosen - forgone)
            feedback_trials['outcome_diff'] = (
                feedback_trials['chosen_outcome'] -
                feedback_trials['forgone_outcome']
            )

            # Check if switched choice
            feedback_trials['switched'] = (
                feedback_trials['choice'] != feedback_trials['choice'].shift(1)
            )

            # Win-stay: after positive outcome, did they stay?
            wins = feedback_trials[feedback_trials['outcome_diff'] > 0]
            if len(wins) > 1:
                win_stay = (~wins['switched'].iloc[1:]).mean()
            else:
                win_stay = np.nan

            # Lose-shift: after negative outcome, did they switch?
            losses = feedback_trials[feedback_trials['outcome_diff'] < 0]
            if len(losses) > 1:
                lose_shift = losses['switched'].iloc[1:].mean()
            else:
                lose_shift = np.nan

            rows.append({
                'game_id': game_id,
                'win_stay_rate': win_stay,
                'lose_shift_rate': lose_shift
            })

        return pd.DataFrame(rows)

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def example_usage():
    """Demonstrate how to use the code"""

    # 1. Load problems
    problems = load_problems_from_excel(
        '/mnt/user-data/uploads/cpc18-all-210-problems-detailed-distributions-aggregate-results_1_.xlsx',
        set_number=6  # Use Set 6 (30 problems)
    )

    print(f"Loaded {len(problems)} problems from Set 6")

    # 2. Test lottery generation
    print("\n" + "="*60)
    print("Testing lottery generation...")
    print("="*60)

    # Example: Symmetric lottery
    outcomes_sym, probs_sym = LotteryGenerator.generate_lottery_distribution(
        HB=50, LotNum=5, LotShape="Symm"
    )
    print("\nSymmetric lottery (HB=50, LotNum=5):")
    for outcome, prob in zip(outcomes_sym, probs_sym):
        print(f"  ${outcome:.1f} with probability {prob:.4f}")
    print(f"  Expected value: {sum(o*p for o,p in zip(outcomes_sym, probs_sym)):.2f}")

    # Example: Right-skewed lottery
    outcomes_r, probs_r = LotteryGenerator.generate_lottery_distribution(
        HB=50, LotNum=5, LotShape="R-skew"
    )
    print("\nRight-skewed lottery (HB=50, LotNum=5):")
    for outcome, prob in zip(outcomes_r, probs_r):
        print(f"  ${outcome:.1f} with probability {prob:.4f}")
    print(f"  Expected value: {sum(o*p for o,p in zip(outcomes_r, probs_r)):.2f}")

    # 3. Test description generation
    print("\n" + "="*60)
    print("Testing description generation...")
    print("="*60)

    test_problem = problems[0]
    description = DescriptionGenerator.describe_problem(test_problem)
    print(f"\nProblem {test_problem.GameID}:")
    print(description)

    # 4. Generate outcomes for a problem
    print("\n" + "="*60)
    print("Testing outcome generation...")
    print("="*60)

    outcome_gen = OutcomeGenerator(seed=42)
    trial_outcomes = outcome_gen.generate_trial_outcomes(test_problem, num_trials=5)

    print(f"\nFirst 5 trials for Problem {test_problem.GameID}:")
    for outcome in trial_outcomes:
        print(f"  Trial {outcome.trial_num}: "
              f"A = ${outcome.option_a_outcome:.0f}, "
              f"B = ${outcome.option_b_outcome:.0f}")

    # 5. Generate a trial prompt
    print("\n" + "="*60)
    print("Testing prompt generation...")
    print("="*60)

    prompt = PromptGenerator.create_trial_prompt(test_problem, trial_num=1, history=[])
    print(prompt)

    print("\n" + "="*60)
    print("Setup complete! Ready to run experiments with LLMs.")
    print("="*60)

if __name__ == "__main__":
    example_usage()
