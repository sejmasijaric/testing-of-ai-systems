"""
Make the figures of the README:
- results/mutation/digit_9_index_0_mutation_steps.png (section 3.2)
- results/random_generator/random_seed_0.png (section 3.4)
- results/hill_climbing/random_seed_0.png (section 3.5)
- results/feature_map/<generator>_random_seed_0.png (section 3.7)
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from main import plot_feature_map
from main_demo import get_image_of_a_class, predict
from networks.classifier import load_model
from networks.vae import load_vae
from tig.experiment import Setup, evaluate_run, make_generator, make_setup
from tig.representation.individual import Individual
from tig.utils.randomness import set_random_seed
from tig.utils.torch_utils import tensor_image_to_array_image

# Mutation steps shown in the mutation figure
MUTATION_STEPS = [1, 5, 10, 25, 50]


def plot_mutation_steps(model, digit: int, index: int, filename: str) -> None:
    """
    Save the original image, the converted image, and the image after some
    successive mutations, with the prediction of the classifier.
    Args:
        model: Classifier.
        digit (int): Label of the image.
        index (int): Index of the image among the test images with this label.
        filename (str): Name of the file, without extension.
    Returns:
        None
    """
    tensor_image = get_image_of_a_class(digit=digit, index=index)
    individual = Individual(tensor_image=tensor_image)
    converted_array_image, converted_tensor_image = (
        individual.get_image_array_and_tensor_representation()
    )
    panels = [
        (
            tensor_image_to_array_image(tensor_image=tensor_image),
            f"Original\npred {predict(model, tensor_image)}",
        ),
        (
            converted_array_image,
            f"Converted (step 0)\npred {predict(model, converted_tensor_image)}",
        ),
    ]
    current = individual
    for step in range(1, max(MUTATION_STEPS) + 1):
        current = current.mutate()
        if step in MUTATION_STEPS:
            array_image, mutated_tensor_image = (
                current.get_image_array_and_tensor_representation()
            )
            # Pixels that differ from the converted image
            num_changed = int((np.abs(array_image - converted_array_image) > 0.05).sum())
            panels.append(
                (
                    array_image,
                    f"Step {step}\npred {predict(model, mutated_tensor_image)}, "
                    f"{num_changed} px changed",
                )
            )

    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.8))
    for ax, (array_image, title) in zip(axes, panels):
        ax.imshow(array_image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{filename}.png", dpi=150)
    plt.close(fig)


def plot_misclassifications(
    setup: Setup, misclassifications: list, valid: list, filename: str
) -> None:
    """
    Save the misclassifications in a grid: for each one, the seed (top) and the
    misclassification (bottom) with the predicted class and the validity.
    Args:
        setup (Setup): Setup of the experiment.
        misclassifications (list[Individual]): Misclassified individuals.
        valid (list[bool]): Validity of each misclassification.
        filename (str): Name of the file, without extension.
    Returns:
        None
    """
    num_columns = min(len(misclassifications), 7)
    num_rows = (len(misclassifications) + num_columns - 1) // num_columns
    fig, axes = plt.subplots(
        2 * num_rows,
        num_columns,
        figsize=(1.9 * num_columns, 4.4 * num_rows),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")
    for number, individual in enumerate(misclassifications):
        row, column = 2 * (number // num_columns), number % num_columns
        array_image, _ = individual.get_image_array_and_tensor_representation()
        seed_array_image = tensor_image_to_array_image(tensor_image=individual.tensor_image)
        axes[row, column].imshow(seed_array_image, cmap="gray", vmin=0, vmax=1)
        axes[row, column].set_title(
            f"seed {setup.seed_pool_indices[individual.seed_idx]}", fontsize=9
        )
        axes[row + 1, column].imshow(array_image, cmap="gray", vmin=0, vmax=1)
        axes[row + 1, column].set_title(
            f"predicted {individual.get_label()}\n"
            f"{'valid' if valid[number] else 'INVALID'}",
            fontsize=9,
            color="black" if valid[number] else "red",
        )
    plt.tight_layout()
    plt.savefig(f"{filename}.png", dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Make the figures of the README")
    parser.add_argument("--digit", type=int, default=9, help="Selected class")
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--max-mutations", type=int, default=20)
    parser.add_argument("--num-neighbors", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--model-path", type=str, default="models/mnist.pt")
    parser.add_argument("--vae-path", type=str, default="models/vae_mnist.pt")
    args = parser.parse_args()

    model = load_model(model_path=args.model_path)
    vae_model = load_vae(model_path=args.vae_path)

    # 1. Mutation steps (README section 3.2): first test image of the class
    os.makedirs("results/mutation", exist_ok=True)
    set_random_seed(seed=args.random_seed)
    filename = f"results/mutation/digit_{args.digit}_index_0_mutation_steps"
    plot_mutation_steps(model=model, digit=args.digit, index=0, filename=filename)
    print(f"Saved {filename}.png")

    # 2. Misclassifications and feature maps of both generators (sections 3.4, 3.5, 3.7)
    setup = make_setup(model=model, vae_model=vae_model, reference_class=args.digit)
    os.makedirs("results/feature_map", exist_ok=True)
    for generator_name, directory in [
        ("random", "results/random_generator"),
        ("hill", "results/hill_climbing"),
    ]:
        # Same seeding as main.py: the figures show the misclassifications of main.py
        set_random_seed(seed=args.random_seed)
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

        os.makedirs(directory, exist_ok=True)
        filename = os.path.join(directory, f"random_seed_{args.random_seed}")
        plot_misclassifications(
            setup=setup,
            misclassifications=misclassifications,
            valid=evaluation.valid,
            filename=filename,
        )
        print(f"Saved {filename}.png")

        filename = f"results/feature_map/{generator_name}_random_seed_{args.random_seed}"
        plot_feature_map(
            feature_map=evaluation.feature_map,
            title=f"{generator_name}, random seed {args.random_seed}",
            filename=filename,
        )
        print(f"Saved {filename}.png")


if __name__ == "__main__":
    main()
