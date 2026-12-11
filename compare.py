"""
Compare the random generator and hill climbing over several runs:
number of misclassifications, coverage of the feature map, and validity.
"""

import argparse
import json
import os
import secrets

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from networks.classifier import load_model
from networks.vae import load_vae
from tig.experiment import evaluate_run, make_generator, make_setup
from tig.utils.randomness import set_random_seed

GENERATORS = ["random", "hill"]
# Labels of the generators in the plots
GENERATOR_LABELS = {"random": "Random", "hill": "Hill climbing"}


def run_generator(args, model, setup, generator_name: str, random_seed: int) -> dict:
    """
    Run one generator with one random seed and evaluate its misclassifications.
    Args:
        args: Arguments of the command (generator settings).
        model: Classifier under test.
        setup (Setup): Seed pool, validity oracle, valid seeds, and empty feature map.
        generator_name (str): "random" or "hill".
        random_seed (int): Random seed of the run.
    Returns:
        dict: Number of misclassifications, coverage, and validity of the run.
    """
    # Same seeding as main.py: python main.py --random-seed <seed> gives the same run
    set_random_seed(seed=random_seed)
    generator = make_generator(
        generator_name=generator_name,
        model=model,
        reference_class=args.digit,
        tensor_image_seeds=setup.tensor_image_seeds,
        num_seeds=args.num_seeds,
        max_mutations=args.max_mutations,
        num_neighbors=args.num_neighbors,
    )
    misclassifications = generator.generate(num_fitness_evaluations=args.budget)
    evaluation = evaluate_run(setup=setup, misclassifications=misclassifications)
    return {
        "random_seed": random_seed,
        "num_misclassifications": len(misclassifications),
        "coverage": evaluation.feature_map.get_coverage(),
        "num_valid": evaluation.num_valid,
        # None if there is no misclassification (the validity is not defined)
        "valid_rate": evaluation.valid_rate if misclassifications else None,
    }


def check_requirements(runs: dict) -> list[tuple[str, bool]]:
    """
    Check the comparison requirements of the project.
    Args:
        runs (dict): Results of each run, for each generator.
    Returns:
        list[tuple[str, bool]]: Each requirement and whether it holds.
    """
    mean = {
        name: {
            key: np.mean([run[key] for run in runs[name]])
            for key in ["num_misclassifications", "coverage"]
        }
        for name in GENERATORS
    }
    checks = [
        (
            "Hill climbing: higher average number of misclassifications",
            mean["hill"]["num_misclassifications"] > mean["random"]["num_misclassifications"],
        ),
        (
            "Hill climbing: higher average coverage",
            mean["hill"]["coverage"] > mean["random"]["coverage"],
        ),
    ]
    for name in GENERATORS:
        # A run without misclassifications has no invalid misclassification
        checks.append(
            (
                f"{GENERATOR_LABELS[name]}: more than 50% valid misclassifications in each run",
                all(run["valid_rate"] is None or run["valid_rate"] > 0.5 for run in runs[name]),
            )
        )
        checks.append(
            (
                f"{GENERATOR_LABELS[name]}: on average more than 1 misclassification",
                mean[name]["num_misclassifications"] > 1,
            )
        )
    return checks


def plot_comparison(runs: dict, filename: str) -> None:
    """
    Save box plots of the number of misclassifications, the coverage, and the
    valid rate of each generator over the runs.
    Args:
        runs (dict): Results of each run, for each generator.
        filename (str): Name of the file, without extension.
    Returns:
        None
    """
    metrics = [
        ("num_misclassifications", "Misclassifications", 1),
        ("coverage", "Coverage (%)", 100),
        ("valid_rate", "Valid misclassifications (%)", 100),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 4))
    for ax, (key, label, scale) in zip(axes, metrics):
        values = [
            [scale * run[key] for run in runs[name] if run[key] is not None]
            for name in GENERATORS
        ]
        ax.boxplot(values)
        ax.set_xticks(range(1, len(GENERATORS) + 1))
        ax.set_xticklabels([GENERATOR_LABELS[name] for name in GENERATORS])
        ax.set_title(label)
        if key == "valid_rate":
            # The requirement: more than 50% valid in each run
            ax.axhline(50, color="red", linestyle="--", linewidth=1)
    fig.suptitle(f"{len(runs['random'])} runs per generator")
    plt.tight_layout()
    plt.savefig(f"{filename}.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Compare the random generator and hill climbing over several runs"
    )
    parser.add_argument("--digit", type=int, default=9, help="Selected class (from 0 to 9)")
    parser.add_argument("--num-runs", type=int, default=10, help="Number of runs per generator")
    parser.add_argument(
        "--random-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Random seeds of the runs (to repeat an experiment). By default, the "
        "command chooses a random seed at random for each run and records it.",
    )
    parser.add_argument("--budget", type=int, default=2000, help="Number of fitness evaluations")
    parser.add_argument("--num-seeds", type=int, default=20, help="Number of selected seeds")
    parser.add_argument(
        "--max-mutations", type=int, default=20, help="Maximum number of mutations from a seed"
    )
    parser.add_argument(
        "--num-neighbors", type=int, default=5, help="Number of neighbors (hill climbing)"
    )
    parser.add_argument("--output-dir", type=str, default="results/compare")
    parser.add_argument("--model-path", type=str, default="models/mnist.pt")
    parser.add_argument("--vae-path", type=str, default="models/vae_mnist.pt")
    args = parser.parse_args()

    if args.random_seeds is None:
        # A different random seed, chosen at random, for each run
        random_seeds = [secrets.randbelow(2**31) for _ in range(args.num_runs)]
    else:
        random_seeds = args.random_seeds
    print(f"Random seeds: {random_seeds}")
    os.makedirs(args.output_dir, exist_ok=True)

    # The same setup for every run: seed pool, validity threshold, feature map cells
    model = load_model(model_path=args.model_path)
    vae_model = load_vae(model_path=args.vae_path)
    setup = make_setup(model=model, vae_model=vae_model, reference_class=args.digit)

    runs = {name: [] for name in GENERATORS}
    for number, random_seed in enumerate(random_seeds):
        for name in GENERATORS:
            run = run_generator(args, model, setup, name, random_seed)
            runs[name].append(run)
            valid_rate = "n/a" if run["valid_rate"] is None else f"{100 * run['valid_rate']:.0f}%"
            print(
                f"Run {number} (random seed {random_seed}), {name:6}: "
                f"{run['num_misclassifications']} misclassifications, "
                f"coverage {100 * run['coverage']:.2f}%, "
                f"valid {run['num_valid']}/{run['num_misclassifications']} ({valid_rate})"
            )

    # Summary: mean and standard deviation over the runs
    summary = {}
    print()
    for name in GENERATORS:
        num_misclassifications = [run["num_misclassifications"] for run in runs[name]]
        coverage = [100 * run["coverage"] for run in runs[name]]
        valid_rates = [100 * run["valid_rate"] for run in runs[name] if run["valid_rate"] is not None]
        summary[name] = {
            "misclassifications_mean": float(np.mean(num_misclassifications)),
            "misclassifications_std": float(np.std(num_misclassifications)),
            "coverage_mean": float(np.mean(coverage)),
            "coverage_std": float(np.std(coverage)),
            "valid_rate_mean": float(np.mean(valid_rates)) if valid_rates else None,
            "valid_rate_min": float(np.min(valid_rates)) if valid_rates else None,
        }
        s = summary[name]
        print(
            f"{GENERATOR_LABELS[name]:13}: misclassifications {s['misclassifications_mean']:.1f} "
            f"± {s['misclassifications_std']:.1f}, coverage {s['coverage_mean']:.2f}% "
            f"± {s['coverage_std']:.2f}%, valid rate mean {s['valid_rate_mean']:.0f}% "
            f"(min {s['valid_rate_min']:.0f}%)"
        )

    # Mann-Whitney U test (one-sided): does hill climbing give higher values?
    tests = {}
    for key in ["num_misclassifications", "coverage"]:
        result = stats.mannwhitneyu(
            [run[key] for run in runs["hill"]],
            [run[key] for run in runs["random"]],
            alternative="greater",
        )
        tests[key] = float(result.pvalue)
        print(f"Mann-Whitney U, hill > random, {key}: p = {result.pvalue:.4g}")

    print()
    checks = check_requirements(runs)
    for requirement, holds in checks:
        print(f"[{'PASS' if holds else 'FAIL'}] {requirement}")

    plot_comparison(runs=runs, filename=os.path.join(args.output_dir, "comparison"))
    with open(os.path.join(args.output_dir, "compare_results.json"), "w") as file:
        json.dump(
            {
                "config": vars(args),
                "random_seeds": random_seeds,
                "validity_threshold": setup.validator.reconstruction_threshold,
                "num_valid_seeds": len(setup.tensor_image_seeds),
                "feature_map_shape": list(setup.empty_feature_map.get_shape()),
                "runs": runs,
                "summary": summary,
                "mann_whitney_p_values": tests,
                "requirements": [
                    {"requirement": requirement, "holds": bool(holds)}
                    for requirement, holds in checks
                ],
            },
            file,
            indent=2,
        )
    print(f"Plot and compare_results.json saved in {args.output_dir}")


if __name__ == "__main__":
    main()
