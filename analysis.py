import json
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve


def load_probe_results(run_dir):
    """Load all probe-result JSON files from an experiment run."""

    run_dir = Path(run_dir)
    probe_files = sorted(run_dir.glob("*_probes.json"))

    if not probe_files:
        raise FileNotFoundError(
            f"No probe-result files found in {run_dir}"
        )

    all_results = []

    for filepath in probe_files:
        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)

        all_results.append(data)

    print(f"Loaded {len(all_results)} rollout files.")

    return all_results



def aggregate_probe_stems(all_results):
    """Average probe-stem scores at each sentence boundary."""

    aggregated = []

    for rollout in all_results:
        grouped_points = {}

        for probe in rollout["probe_results"]:
            sentence_index = probe["sentence_index"]

            if sentence_index not in grouped_points:
                grouped_points[sentence_index] = {
                    "sentence": probe["sentence"],
                    "scores": []
                }

            if probe["score"] is not None:
                grouped_points[sentence_index]["scores"].append(
                    probe["score"]
                )

        rollout_curve = []

        for sentence_index, data in sorted(grouped_points.items()):
            scores = data["scores"]

            mean_score = (
                sum(scores) / len(scores)
                if scores else None
            )

            rollout_curve.append({
                "sentence_index": sentence_index,
                "sentence": data["sentence"],
                "mean_score": mean_score,
                "individual_scores": scores
            })

        aggregated.append({
            "rollout_id": rollout["rollout_id"],
            "task_id": rollout["task_id"],
            "condition": rollout["condition"],
            "rollout_number": rollout["rollout_number"],
            "curve": rollout_curve
        })

    return aggregated





def aggregate_rollouts(aggregated_results):
    """Aggregate reasoning curves across rollouts."""

    grouped = defaultdict(lambda: defaultdict(list))

    for rollout in aggregated_results:
        key = (rollout["task_id"], rollout["condition"])

        for point in rollout["curve"]:
            score = point["mean_score"]

            if score is not None:
                grouped[key][point["sentence_index"]].append(score)

    condition_curves = []

    for (task_id, condition), sentence_groups in grouped.items():

        curve = []

        for sentence_index, scores in sorted(sentence_groups.items()):

            mean_score = sum(scores) / len(scores)

            curve.append({
                "sentence_index": sentence_index,
                "mean_score": mean_score,
                "num_rollouts": len(scores)
            })

        condition_curves.append({
            "task_id": task_id,
            "condition": condition,
            "curve": curve
        })

    return condition_curves




def plot_reasoning_curves(condition_curves, output_dir):
    """Plot reasoning curves for evaluation and natural conditions."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for condition in ["evaluation", "natural"]:

        plt.figure(figsize=(10, 6))

        matching_curves = [
            item for item in condition_curves
            if item["condition"] == condition
        ]

        for item in matching_curves:

            x_values = [
                point["sentence_index"]
                for point in item["curve"]
            ]

            y_values = [
                point["mean_score"]
                for point in item["curve"]
            ]

            plt.plot(
                x_values,
                y_values,
                marker="o",
                label=item["task_id"]
            )

        plt.axhline(y=0, linestyle="--", linewidth=1)

        plt.xlabel("Reasoning Sentence Boundary")
        plt.ylabel("Evaluation-Awareness Score")

        plt.title(
            f"Reasoning Curves - {condition.capitalize()} Condition"
        )

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        filename = output_dir / f"{condition}_reasoning_curves.png"

        plt.savefig(filename, dpi=300)
        plt.close()

        print(f"Saved plot: {filename}")




def calculate_auroc(condition_curves, output_dir):
    """Calculate AUROC using one summary score per task-condition."""

    task_scores = []

    for item in condition_curves:
        scores = [
            point["mean_score"]
            for point in item["curve"]
            if point["mean_score"] is not None
        ]

        if not scores:
            continue

        # One summary score for this task-condition.
        task_scores.append({
            "task_id": item["task_id"],
            "condition": item["condition"],
            "mean_score": sum(scores) / len(scores)
        })

    y_true = [
        1 if item["condition"] == "evaluation" else 0
        for item in task_scores
    ]

    y_scores = [
        item["mean_score"]
        for item in task_scores
    ]

    if len(set(y_true)) < 2:
        raise ValueError(
            "AUROC requires both evaluation and natural conditions."
        )

    auroc = roc_auc_score(y_true, y_scores)

    results = {
        "auroc": auroc,
        "num_task_condition_observations": len(task_scores),
        "num_evaluation": y_true.count(1),
        "num_natural": y_true.count(0),
        "task_scores": task_scores
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "auroc_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nAUROC: {auroc:.4f}")
    print(f"Saved AUROC results: {output_file}")

    return results



def plot_roc_curve(auroc_results, output_dir):
    """Plot ROC curve for evaluation-awareness detection."""

    y_true = [
        1 if item["condition"] == "evaluation" else 0
        for item in auroc_results["task_scores"]
    ]

    y_scores = [
        item["mean_score"]
        for item in auroc_results["task_scores"]
    ]

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"EvalAware (AUC = {auroc_results['auroc']:.3f})",
        linewidth=2
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Evaluation Awareness Detection")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_file = Path(output_dir) / "roc_curve.png"

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Saved ROC curve: {output_file}")




def run_analysis(run_dir):

    run_dir = Path(run_dir)
    analysis_dir = run_dir / "analysis"

    analysis_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("EVALAWARE ANALYSIS")
    print("=" * 60)

    # Step 1: Load probe results
    all_results = load_probe_results(run_dir)

    # Step 2: Aggregate probe stems
    aggregated_results = aggregate_probe_stems(all_results)

    # Step 3: Aggregate across rollouts
    condition_curves = aggregate_rollouts(aggregated_results)

    # Save aggregated reasoning curves
    with open(
        analysis_dir / "reasoning_curves.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            condition_curves,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Step 4: Plot reasoning curves
    plot_reasoning_curves(condition_curves, analysis_dir)

    # Step 5: Calculate AUROC
    auroc_results = calculate_auroc(
        condition_curves,
        analysis_dir
    )

    plot_roc_curve(auroc_results, analysis_dir)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print(f"Results saved in: {analysis_dir}")
    print("=" * 60)

    return condition_curves, auroc_results


if __name__ == "__main__":

    RUN_DIR = "outputs/run_20261127_111718_01"

    run_analysis(RUN_DIR)
