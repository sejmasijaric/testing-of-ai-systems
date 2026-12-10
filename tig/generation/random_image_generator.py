import torch

from tig.generation.fitness import Fitness
from tig.generation.image_generator import ImageGenerator
from tig.representation.individual import Individual


class RandomImageGenerator(ImageGenerator):

    def __init__(
        self,
        tensor_image_seeds: torch.Tensor,
        fitness: Fitness,
        num_seeds_to_select,
        max_num_of_mutations_per_seed: int,
    ) -> None:
        super().__init__(
            fitness=fitness,
            num_seeds_to_select=num_seeds_to_select,
            tensor_image_seeds=tensor_image_seeds,
        )
        self.max_num_of_mutations_per_seed = max_num_of_mutations_per_seed

    def generate(self, num_fitness_evaluations: int) -> list[Individual]:
        """
        Generate misclassifications with random mutations of the selected seeds.
        Args:
            num_fitness_evaluations (int): Number of fitness evaluations (model executions).
        At each step:
        1. Select one of the selected seeds at random.
        2. Apply a random number of mutations (from 1 to max_num_of_mutations_per_seed)
           to the seed.
        3. Evaluate the mutated individual once (one fitness evaluation).
        The search does not use the fitness to choose the next step (unguided search).
        Each step starts again from the seed, so the steps are independent.
        The seeds are not evaluated: the seed pool guarantees that the model
        classifies them correctly.
        Args:
            num_fitness_evaluations (int): Number of fitness evaluations (model executions).
        Returns:
            list[Individual]: Misclassified individuals.
        """
        rnd_state = self.random_generator.rnd_state
        reference_class = self.fitness.reference_class
        # The vectorization is slow: convert each seed only once
        seed_individuals: dict[int, Individual] = {}
        misclassified_individuals = []

        for _ in range(num_fitness_evaluations):
            seed_idx = self.selected_seed_indices[
                rnd_state.randint(len(self.selected_seed_indices))
            ]
            if seed_idx not in seed_individuals:
                seed_individuals[seed_idx] = Individual(
                    tensor_image=self.tensor_image_seeds[seed_idx], seed_idx=seed_idx
                )

            # mutate returns a new individual: the seed does not change
            individual = seed_individuals[seed_idx]
            num_mutations = rnd_state.randint(1, self.max_num_of_mutations_per_seed + 1)
            for _ in range(num_mutations):
                individual = individual.mutate()

            self.fitness.get_fitness(individual=individual)
            if individual.get_label() != reference_class:
                misclassified_individuals.append(individual)

        return misclassified_individuals
