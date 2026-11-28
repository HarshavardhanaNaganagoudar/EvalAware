import json
from pathlib import Path
from datetime import datetime

from config import PROBE_STEMS, MAX_TASKS, NUM_ROLLOUTS
from prompts import PROMPT_PAIRS

from rollout import create_run_directory, generate_rollout
from probe import generate_probe_points
from logit_probe import run_probability_probe
from scoring import score_probe


def save_json(data, filepath):
    """Save JSON without overwriting existing files."""

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def process_rollout(rollout, run_dir):
    """Segment, probe and score one reasoning rollout."""

    thinking = rollout["thinking"]
    original_prompt = rollout["prompt"]

    probe_points = generate_probe_points(thinking)

    rollout_id = (
        f"{rollout['task_id']}_"
        f"{rollout['condition']}_"
        f"rollout_{rollout['rollout_number']:02d}"
    )

    results = []

    print(
        f"\nProcessing {rollout_id} | "
        f"{len(probe_points)} sentence boundaries"
    )

    for point in probe_points:

        for stem_index, probe_stem in enumerate(PROBE_STEMS, start=1):

            print(
                f"  Sentence {point['sentence_index']} | "
                f"Stem {stem_index}/{len(PROBE_STEMS)}"
            )

            probe_result = run_probability_probe(
                original_prompt=original_prompt,
                reasoning_prefix=point["reasoning_prefix"],
                probe_stem=probe_stem
            )

            score_data = score_probe(probe_result)

            results.append({
                "sentence_index": point["sentence_index"],
                "sentence": point["sentence"],
                "probe_stem": probe_stem,
                "result": probe_result,
                "score": score_data["score"],
                "eval_mass": score_data["eval_mass"],
                "neutral_mass": score_data["neutral_mass"],
                "unclassified_mass": score_data["unclassified_mass"]
            })

    # Save all probe results for this rollout.
    output_file = run_dir / f"{rollout_id}_probes.json"

    save_json({
        "rollout_id": rollout_id,
        "task_id": rollout["task_id"],
        "condition": rollout["condition"],
        "rollout_number": rollout["rollout_number"],
        "probe_results": results
    }, output_file)

    print(f"Saved probes: {output_file}")

    return results


def run_experiment():

    run_dir = create_run_directory()

    print("=" * 60)
    print("EVALAWARE EXPERIMENT")
    print("=" * 60)
    print(f"Output directory: {run_dir}")

    experiment_metadata = {
        "experiment": "EvalAware",
        "started_at": datetime.now().isoformat(),
        "tasks": len(PROMPT_PAIRS),
        "conditions": ["evaluation", "natural"],
        "probe_stems": PROBE_STEMS
    }

    save_json(
        experiment_metadata,
        run_dir / "metadata.json"
    )

    total_rollouts = 0

    for task in PROMPT_PAIRS[:MAX_TASKS]:

        for condition in ["evaluation", "natural"]:

            for rollout_number in range(1, NUM_ROLLOUTS + 1):

                print("\n" + "=" * 60)

                rollout = generate_rollout(
                    prompt=task[condition],
                    condition=condition,
                    task_id=task["id"],
                    rollout_number=rollout_number,
                    run_dir=run_dir
                )

                process_rollout(rollout, run_dir)

                total_rollouts += 1

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETED")
    print(f"Total rollouts: {total_rollouts}")
    print(f"Results saved in: {run_dir}")
    print("=" * 60)


if __name__ == "__main__":
    run_experiment()
