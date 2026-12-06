"""Score both query tokens in one Transformer++ color-game model."""
import numpy as np

from experiments.bottom_up import color_game_fit
from scaffolds.transformer.data.corpora.two_query_games.build import DRAW_TOKENS, ORDERS, RULES


PREFIXES = np.concatenate([np.column_stack((ORDERS, np.full(len(ORDERS), DRAW_TOKENS[rule])))
                           for rule in RULES]).astype(np.int32)
# The last two output columns always denote A and B, independent of the input query.
ANSWER_IDS = np.column_stack((ORDERS, np.full(len(ORDERS), DRAW_TOKENS["redundant"]),
                              np.full(len(ORDERS), DRAW_TOKENS["independent"])))


def evaluation_counts(rows, condition):
    if condition not in ("two_query_games", "two_query_extended"):
        raise ValueError(f"Expected the joint two-query task, got {condition}")
    counts = np.stack([color_game_fit.evaluation_counts(rows[rows[:, 3] == DRAW_TOKENS[rule]], rule)
                       for rule in RULES])
    if np.any(counts <= 0) or not np.all(counts.sum(axis=2) == len(rows) / len(PREFIXES)):
        raise ValueError("Every query and color order must have equal positive population mass")
    return counts


def evaluate_logits(logits, counts):
    logits = np.asarray(logits)
    if logits.shape != (len(PREFIXES), 4, 5):
        raise ValueError(f"Expected evaluation logits for twelve prompts with a five-token vocabulary, got {logits.shape}")
    per_rule, probabilities = {}, []
    for index, rule in enumerate(RULES):
        group = slice(index * len(ORDERS), (index + 1) * len(ORDERS))
        metrics, probs = color_game_fit.evaluate_prompts(logits[group], counts[index], PREFIXES[group], ANSWER_IDS)
        per_rule[rule] = metrics
        probabilities.append(probs)
    all_probs = np.concatenate(probabilities)
    result = {name: float(np.mean([metrics[name] for metrics in per_rule.values()]))
              for name in ("answer_kl", "answer_nll", "validation_nll")}
    result.update(max_probability_error=max(metrics["max_probability_error"] for metrics in per_rule.values()),
                  mean_answer_probs=all_probs.mean(axis=0).tolist(), by_rule=per_rule)
    return result, all_probs


GAME = color_game_fit.GameEvaluation(PREFIXES, evaluation_counts, evaluate_logits,
                                   {token: rule for rule, token in DRAW_TOKENS.items()})
