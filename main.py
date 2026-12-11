import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from networks.classifier import load_model
from networks.vae import load_vae
from tig.evaluation.feature_map import FeatureMap
from tig.experiment import evaluate_run, make_generator, make_setup
from tig.representation.individual import Individual
from tig.utils.randomness import set_random_seed
from tig.utils.torch_utils import tensor_image_to_array_image


def plot_misclassification(
    individual: Individual,
    reference_class: int,
    seed_pool_index: int,
    valid: bool,
    filename: str,
) -> None:
    """
    Save the seed and the misclassified image side by side.
    Args:
        individual (Individual): Misclassified individual (the fitness sets its label).
        reference_class (int): Expected class.
        seed_pool_index (int): Index of the seed in the seed pool.
        valid (bool): Validity of the misclassification.
        filename (str): Name of the file, without extension.
    Returns:
        None
    """
    # individual.tensor_image is the seed image (mutate keeps it)
    seed_array_image = tensor_image_to_array_image(tensor_image=individual.tensor_image)
    array_image, _ = individual.get_image_array_and_tensor_representation()

    fig, axes = plt.subplots(1, 2, figsize=(5, 3.1))
    axes[0].imshow(seed_array_image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Seed {seed_pool_index}\npredicted: {reference_class}")
    axes[1].imshow(array_image, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(
        f"expected: {reference_class}, predicted: {individual.get_label()}\n"
        f"{'valid' if valid else 'invalid'}"
    )
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{filename}.png", dpi=120)
    plt.close(fig)


def plot_feature_map(feature_map: FeatureMap, title: str, filename: str) -> None:
    """
    Save the feature map as a heat map: number of misclassifications in each cell.
    Args:
        feature_map (FeatureMap): Filled feature map.
        title (str): Title of the plot.
        filename (str): Name of the file, without extension.
    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(5, 4.5))
    # Rows: boldness, columns: orientation. The extent shows the feature values.
    image = ax.imshow(
        feature_map.counts,
        origin="lower",
        cmap="Blues",
        aspect="auto",
        extent=(
            feature_map.orientation_edges[0],
            feature_map.orientation_edges[-1],
            feature_map.boldness_edges[0],
            feature_map.boldness_edges[-1],
        ),
    )
    colorbar = fig.colorbar(image, ax=ax, label="Misclassifications")
    # Whole numbers only: a cell has 0, 1, 2, ... misclassifications
    colorbar.locator = MaxNLocator(integer=True)
    colorbar.update_ticks()
    ax.set_xlabel("Orientation (degrees)")
    ax.set_ylabel("Boldness (pixels)")
    ax.set_title(f"{title}\ncoverage {100 * feature_map.get_coverage():.1f}%")
    plt.tight_layout()
    plt.savefig(f"{filename}.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Build the seed pool of a class, run a test generator (random or hill climbing), and save the misclassifications"
    )
    parser.add_argument(
        "--digit", type=int, default=9, help="Selected class (from 0 to 9)"
    )
    parser.add_argument(
        "--generator",
        type=str,
        choices=["random", "hill"],
        default="random",
        help="Test generator: random or hill climbing (1+1)",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=2000,
        help="Number of fitness evaluations (model executions)",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=20,
        help="Number of seeds that the generator selects at random from the seed pool",
    )
    parser.add_argument(
        "--max-mutations",
        type=int,
        default=20,
        help="Maximum number of mutations from a seed before the generator restarts from it",
    )
    parser.add_argument(
        "--num-neighbors",
        type=int,
        default=5,
        help="Number of neighbors of each hill climbing step (only for --generator hill)",
    )
    parser.add_argument("--random-seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/main",
        help="Directory of the plots and of results.json",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/mnist.pt",
        help="Path of the classifier",
    )
    parser.add_argument(
        "--vae-path",
        type=str,
        default="models/vae_mnist.pt",
        help="Path of the VAE (validity)",
    )
    args = parser.parse_args()

    assert args.digit in range(10), "Digit must be between 0 and 9"
    assert args.budget > 0, "Budget must be greater than 0"
    assert os.path.exists(args.model_path), f"{args.model_path} does not exist"
    assert os.path.exists(args.vae_path), f"{args.vae_path} does not exist"

    output_dir = os.path.join(
        args.output_dir, args.generator, f"random_seed_{args.random_seed}"
    )
    os.makedirs(output_dir, exist_ok=True)

    # 1. Seed pool, validity threshold (fixed before the generation), valid seeds
    model = load_model(model_path=args.model_path)
    vae_model = load_vae(model_path=args.vae_path)
    setup = make_setup(model=model, vae_model=vae_model, reference_class=args.digit)
    print(setup.seed_pool_statistics)
    print(
        f"  validity threshold:        {setup.validator.reconstruction_threshold:.5f}\n"
        f"  valid seeds:               {len(setup.tensor_image_seeds)}"
    )

    # 2. Test generator. Seed all the random generators just before it:
    # the same random seed gives the same misclassifications
    set_random_seed(seed=args.random_seed)
    generator = make_generator(
        generator_name=args.generator,
        model=model,
        reference_class=args.digit,
        tensor_image_seeds=setup.tensor_image_seeds,
        num_seeds=args.num_seeds,
        max_mutations=args.max_mutations,
        num_neighbors=args.num_neighbors,
    )
    misclassifications = generator.generate(num_fitness_evaluations=args.budget)

    # 3. Diversity and validity (they do not count towards the budget)
    evaluation = evaluate_run(setup=setup, misclassifications=misclassifications)
    feature_map = evaluation.feature_map
    num_boldness_cells, num_orientation_cells = feature_map.get_shape()
    print(
        f"Misclassifications ({args.generator}): {len(misclassifications)} "
        f"(budget {args.budget}, {args.num_seeds} seeds, max {args.max_mutations} mutations)\n"
        f"Feature map: {num_boldness_cells}x{num_orientation_cells} cells, "
        f"coverage {100 * feature_map.get_coverage():.2f}%\n"
        f"Valid misclassifications: {evaluation.num_valid}/{len(misclassifications)} "
        f"({100 * evaluation.valid_rate:.1f}%)"
    )
    plot_feature_map(
        feature_map=feature_map,
        title=f"{args.generator}, random seed {args.random_seed}",
        filename=os.path.join(output_dir, "feature_map"),
    )

    results = []
    for number, individual in enumerate(misclassifications):
        # Index of the seed in the seed pool (individual.seed_idx is in the valid seeds)
        seed_pool_index = setup.seed_pool_indices[individual.seed_idx]
        valid = evaluation.valid[number]
        filename = os.path.join(
            output_dir,
            f"misclassification_{number}_seed_{seed_pool_index}_predicted_{individual.get_label()}",
        )
        plot_misclassification(
            individual=individual,
            reference_class=args.digit,
            seed_pool_index=seed_pool_index,
            valid=valid,
            filename=filename,
        )
        individual.plot_svg_representation(filename=filename)
        print(
            f"  {number}: seed {seed_pool_index}, predicted {individual.get_label()}, "
            f"fitness {individual.get_fitness():.4f}, {'valid' if valid else 'invalid'}"
        )
        results.append(
            {
                "seed_pool_index": seed_pool_index,
                "predicted": individual.get_label(),
                "fitness": individual.get_fitness(),
                "boldness": individual.get_boldness_feature_value(threshold=FeatureMap.THRESHOLD),
                "orientation": individual.get_orientation_feature_value(threshold=FeatureMap.THRESHOLD),
                "cell": list(feature_map.get_cell(individual)),
                "reconstruction_error": evaluation.reconstruction_errors[number],
                "valid": valid,
            }
        )

    with open(os.path.join(output_dir, "results.json"), "w") as file:
        json.dump(
            {
                "config": vars(args),
                "seed_pool": setup.seed_pool_statistics.to_dict(),
                "validity_threshold": setup.validator.reconstruction_threshold,
                "num_valid_seeds": len(setup.tensor_image_seeds),
                "selected_seed_pool_indices": [
                    setup.seed_pool_indices[index] for index in generator.selected_seed_indices
                ],
                "num_misclassifications": len(misclassifications),
                "feature_map_shape": list(feature_map.get_shape()),
                "coverage": feature_map.get_coverage(),
                "num_valid": evaluation.num_valid,
                "valid_rate": evaluation.valid_rate,
                "misclassifications": results,
            },
            file,
            indent=2,
        )
    print(f"Plots and results.json saved in {output_dir}")


if __name__ == "__main__":
    main()
