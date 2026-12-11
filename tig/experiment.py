"""
Steps shared by main.py and compare.py: the seed pool, the validity oracle,
the generators, and the evaluation of one run.
"""

import copy
from dataclasses import dataclass

import torch
from torch import nn

from networks.vae import ConvVAE
from tig.evaluation.feature_map import FeatureMap
from tig.evaluation.validity import Validator, get_validator
from tig.generation.image_generator import ImageGenerator
from tig.generation.model_confidence_fitness import ModelConfidenceFitness
from tig.generation.one_plus_one_image_generator import OnePlusOneImageGenerator
from tig.generation.random_image_generator import RandomImageGenerator
from tig.representation.individual import Individual
from tig.seeds.seed_pool import SeedPoolStatistics, build_seed_pool
from tig.utils.torch_utils import (
    array_image_to_tensor_image,
    get_test_dataset,
    get_train_dataset,
)

# Confidence of the validity threshold: 95% of the probability mass of the fitted
# gamma distribution is below the threshold
VALIDITY_CONFIDENCE = 0.95


def get_calibration_images(reference_class: int) -> torch.Tensor:
    """
    Get the calibration images of the validity oracle: the training images of the
    reference class, converted (png-svg-png) as the generated images.
    Args:
        reference_class (int): Selected class.
    Returns:
        torch.Tensor: Images with shape (N, 1, 28, 28) and pixel values in [0, 1].
    """
    train_dataset = get_train_dataset(dataset_name="mnist", normalize=True)
    images = []
    for tensor_image, label in train_dataset:
        if label != reference_class:
            continue
        # Add the batch dimension: from (1, 28, 28) to (1, 1, 28, 28)
        individual = Individual(tensor_image=tensor_image.unsqueeze(0))
        array_image, _ = individual.get_image_array_and_tensor_representation()
        images.append(array_image_to_tensor_image(array_image=array_image, normalize=False))
    return torch.cat(images)


def filter_valid_seeds(
    validator: Validator, tensor_image_seeds: torch.Tensor
) -> tuple[torch.Tensor, list[int]]:
    """
    Keep only the seeds that the validity oracle considers valid: a misclassification
    from an invalid seed is almost always invalid.
    Args:
        validator (Validator): Validity oracle.
        tensor_image_seeds (torch.Tensor): Seeds with shape (N, 1, 1, 28, 28).
    Returns:
        tuple[torch.Tensor, list[int]]: Valid seeds and their indices in tensor_image_seeds.
    """
    valid_indices = [
        index
        for index, tensor_image in enumerate(tensor_image_seeds)
        if validator.is_valid(Individual(tensor_image=tensor_image))
    ]
    return tensor_image_seeds[valid_indices], valid_indices


@dataclass
class Setup:
    """
    Everything that a run needs and that does not depend on the random seed.
    Attributes:
        seed_pool_statistics (SeedPoolStatistics): Counts of the seed pool.
        validator (Validator): Validity oracle (threshold fixed before any run).
        tensor_image_seeds (torch.Tensor): Valid seeds, shape (N, 1, 1, 28, 28).
        seed_pool_indices (list[int]): Index in the seed pool of each valid seed.
        empty_feature_map (FeatureMap): Feature map without individuals; its ranges and
            cells come from the valid seeds. Each run fills a copy of it.
    """

    seed_pool_statistics: SeedPoolStatistics
    validator: Validator
    tensor_image_seeds: torch.Tensor
    seed_pool_indices: list[int]
    empty_feature_map: FeatureMap


def make_setup(model: nn.Module, vae_model: ConvVAE, reference_class: int) -> Setup:
    """
    Build the seed pool, the validity oracle, and the valid seeds.
    Args:
        model (nn.Module): Classifier under test.
        vae_model (ConvVAE): Trained VAE.
        reference_class (int): Selected class.
    Returns:
        Setup: Seed pool, validity oracle, and valid seeds.
    """
    test_dataset = get_test_dataset(dataset_name="mnist", normalize=True)
    tensor_image_seeds, statistics = build_seed_pool(
        model=model, dataset=test_dataset, reference_class=reference_class
    )
    # The threshold is fixed here, before any generated input is evaluated
    validator = get_validator(
        vae_model=vae_model,
        tensor_images=get_calibration_images(reference_class=reference_class),
        validity_confidence=VALIDITY_CONFIDENCE,
    )
    valid_seeds, valid_indices = filter_valid_seeds(
        validator=validator, tensor_image_seeds=tensor_image_seeds
    )
    return Setup(
        seed_pool_statistics=statistics,
        validator=validator,
        tensor_image_seeds=valid_seeds,
        seed_pool_indices=valid_indices,
        # The ranges and the cells are the same in every run
        empty_feature_map=FeatureMap(tensor_images=valid_seeds),
    )


def make_generator(
    generator_name: str,
    model: nn.Module,
    reference_class: int,
    tensor_image_seeds: torch.Tensor,
    num_seeds: int,
    max_mutations: int,
    num_neighbors: int,
) -> ImageGenerator:
    """
    Make a test generator. The generator selects its seeds when it is made, thus
    seed the random generators before calling this function.
    Args:
        generator_name (str): "random" or "hill".
        model (nn.Module): Classifier under test.
        reference_class (int): Selected class.
        tensor_image_seeds (torch.Tensor): Seeds with shape (N, 1, 1, 28, 28).
        num_seeds (int): Number of seeds to select.
        max_mutations (int): Maximum number of mutations from a seed.
        num_neighbors (int): Number of neighbors of each hill climbing step.
    Returns:
        ImageGenerator: Test generator.
    """
    fitness = ModelConfidenceFitness(model=model, reference_class=reference_class)
    if generator_name == "random":
        return RandomImageGenerator(
            tensor_image_seeds=tensor_image_seeds,
            fitness=fitness,
            num_seeds_to_select=num_seeds,
            max_num_of_mutations_per_seed=max_mutations,
        )
    if generator_name == "hill":
        return OnePlusOneImageGenerator(
            tensor_image_seeds=tensor_image_seeds,
            fitness=fitness,
            num_seeds_to_select=num_seeds,
            max_num_of_mutations_per_seed=max_mutations,
            num_neighbors=num_neighbors,
        )
    raise ValueError(f"Unknown generator {generator_name}")


@dataclass
class RunEvaluation:
    """
    Diversity and validity of the misclassifications of one run.
    Attributes:
        feature_map (FeatureMap): Feature map filled with the misclassifications.
        valid (list[bool]): Validity of each misclassification.
        reconstruction_errors (list[float]): Reconstruction error of each misclassification.
    """

    feature_map: FeatureMap
    valid: list[bool]
    reconstruction_errors: list[float]

    @property
    def num_valid(self) -> int:
        return sum(self.valid)

    @property
    def valid_rate(self) -> float:
        # No misclassification: no invalid misclassification either
        return self.num_valid / len(self.valid) if self.valid else 1.0


def evaluate_run(setup: Setup, misclassifications: list[Individual]) -> RunEvaluation:
    """
    Evaluate the diversity (feature map) and the validity of the misclassifications.
    These evaluations do not count towards the budget.
    Args:
        setup (Setup): Setup of the experiment.
        misclassifications (list[Individual]): Misclassified individuals.
    Returns:
        RunEvaluation: Feature map and validity of each misclassification.
    """
    feature_map = copy.deepcopy(setup.empty_feature_map)
    feature_map.fill_map(misclassified_individuals=misclassifications)
    reconstruction_errors = [
        setup.validator.get_reconstruction_error(individual)
        for individual in misclassifications
    ]
    valid = [
        error < setup.validator.reconstruction_threshold
        for error in reconstruction_errors
    ]
    return RunEvaluation(
        feature_map=feature_map, valid=valid, reconstruction_errors=reconstruction_errors
    )
