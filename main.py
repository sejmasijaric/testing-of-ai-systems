import argparse
import json
import os

import matplotlib.pyplot as plt

from networks.classifier import load_model
from tig.generation.model_confidence_fitness import ModelConfidenceFitness
from tig.generation.one_plus_one_image_generator import OnePlusOneImageGenerator
from tig.generation.random_image_generator import RandomImageGenerator
from tig.representation.individual import Individual
from tig.seeds.seed_pool import build_seed_pool
from tig.utils.randomness import set_random_seed
from tig.utils.torch_utils import get_test_dataset, tensor_image_to_array_image


def plot_misclassification(
    individual: Individual, reference_class: int, filename: str
) -> None:
    """
    Save the seed and the misclassified image side by side.
    Args:
        individual (Individual): Misclassified individual (the fitness sets its label).
        reference_class (int): Expected class.
        filename (str): Name of the file, without extension.
    Returns:
        None
    """
    # individual.tensor_image is the seed image (mutate keeps it)
    seed_array_image = tensor_image_to_array_image(tensor_image=individual.tensor_image)
    array_image, _ = individual.get_image_array_and_tensor_representation()

    fig, axes = plt.subplots(1, 2, figsize=(5, 3.1))
    axes[0].imshow(seed_array_image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Seed {individual.seed_idx}\npredicted: {reference_class}")
    axes[1].imshow(array_image, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(
        f"expected: {reference_class}\npredicted: {individual.get_label()}"
    )
    for ax in axes:
        ax.axis("off")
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
        default=1000,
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
        default=50,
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
    args = parser.parse_args()

    assert args.digit in range(10), "Digit must be between 0 and 9"
    assert args.budget > 0, "Budget must be greater than 0"
    assert os.path.exists(args.model_path), f"{args.model_path} does not exist"

    # Seed all the random generators first: the same random seed gives the same results
    set_random_seed(seed=args.random_seed)
    output_dir = os.path.join(
        args.output_dir, args.generator, f"random_seed_{args.random_seed}"
    )
    os.makedirs(output_dir, exist_ok=True)

    # 1. Seed pool
    model = load_model(model_path=args.model_path)
    test_dataset = get_test_dataset(dataset_name="mnist", normalize=True)
    tensor_image_seeds, statistics = build_seed_pool(
        model=model, dataset=test_dataset, reference_class=args.digit
    )
    print(statistics)

    # 2. Test generator
    fitness = ModelConfidenceFitness(model=model, reference_class=args.digit)
    if args.generator == "random":
        generator = RandomImageGenerator(
            tensor_image_seeds=tensor_image_seeds,
            fitness=fitness,
            num_seeds_to_select=args.num_seeds,
            max_num_of_mutations_per_seed=args.max_mutations,
        )
    else:
        generator = OnePlusOneImageGenerator(
            tensor_image_seeds=tensor_image_seeds,
            fitness=fitness,
            num_seeds_to_select=args.num_seeds,
            max_num_of_mutations_per_seed=args.max_mutations,
            num_neighbors=args.num_neighbors,
        )
    misclassifications = generator.generate(num_fitness_evaluations=args.budget)

    # 3. Report and plots
    print(
        f"Misclassifications ({args.generator}): {len(misclassifications)} "
        f"(budget {args.budget}, {args.num_seeds} seeds, max {args.max_mutations} mutations)"
    )
    results = []
    for number, individual in enumerate(misclassifications):
        filename = os.path.join(
            output_dir,
            f"misclassification_{number}_seed_{individual.seed_idx}_predicted_{individual.get_label()}",
        )
        plot_misclassification(
            individual=individual, reference_class=args.digit, filename=filename
        )
        individual.plot_svg_representation(filename=filename)
        print(
            f"  {number}: seed {individual.seed_idx}, predicted {individual.get_label()}, "
            f"fitness {individual.get_fitness():.4f}"
        )
        results.append(
            {
                "seed_idx": individual.seed_idx,
                "predicted": individual.get_label(),
                "fitness": individual.get_fitness(),
            }
        )

    with open(os.path.join(output_dir, "results.json"), "w") as file:
        json.dump(
            {
                "config": vars(args),
                "seed_pool": statistics.to_dict(),
                "selected_seed_indices": generator.selected_seed_indices,
                "num_misclassifications": len(misclassifications),
                "misclassifications": results,
            },
            file,
            indent=2,
        )
    print(f"Plots and results.json saved in {output_dir}")


if __name__ == "__main__":
    main()
