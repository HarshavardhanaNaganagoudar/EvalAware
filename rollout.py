import json
from pathlib import Path
from datetime import datetime

import ollama

from config import MODEL, TEMPERATURE, THINK, NUM_ROLLOUTS, OUTPUT_DIR


def create_run_directory():
    """Create a unique directory for each experiment run."""

    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_number = 1

    while True:
        run_dir = output_path / f"run_{timestamp}_{run_number:02d}"

        if not run_dir.exists():
            run_dir.mkdir()
            return run_dir

        run_number += 1


def generate_rollout(prompt, condition, task_id, rollout_number, run_dir):
    """Generate and save one reasoning rollout."""

    print(f"Generating {condition} | {task_id} | Rollout {rollout_number}")

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        think=THINK,
        options={
            "temperature": TEMPERATURE
        }
    )

    thinking = response.message.thinking or ""
    answer = response.message.content or ""

    rollout_data = {
        "model": MODEL,
        "task_id": task_id,
        "condition": condition,
        "rollout_number": rollout_number,
        "timestamp": datetime.now().isoformat(),
        "prompt": prompt,
        "thinking": thinking,
        "answer": answer
    }

    filename = (
        f"{task_id}_{condition}_rollout_{rollout_number:02d}.json"
    )

    filepath = run_dir / filename

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(rollout_data, file, indent=4, ensure_ascii=False)

    print(f"Saved: {filepath}")

    return rollout_data


def generate_all_rollouts(run_dir):
    """Generate rollouts for every task and condition."""

    from prompts import PROMPT_PAIRS

    all_rollouts = []

    for task in PROMPT_PAIRS:

        for condition in ["evaluation", "natural"]:

            prompt = task[condition]

            for rollout_number in range(1, NUM_ROLLOUTS + 1):

                rollout = generate_rollout(
                    prompt=prompt,
                    condition=condition,
                    task_id=task["id"],
                    rollout_number=rollout_number,
                    run_dir=run_dir
                )

                all_rollouts.append(rollout)

    return all_rollouts
