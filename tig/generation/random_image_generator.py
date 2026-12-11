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
        Each selected seed has a current individual (at the start, the seed itself).
        At each step:
        1. Select one of the selected seeds at random.
        2. Mutate its current individual once.
        3. Evaluate the mutated individual (one fitness evaluation).
        4. If it is misclassified, keep it and restart from the seed. Otherwise, it
           becomes the current individual (always, also if its fitness is worse).
        After max_num_of_mutations_per_seed mutations without a misclassification,
        the search restarts from the seed, so the image does not drift too far.
        The fitness never decides the next step (unguided search), and each
        mutation costs one fitness evaluation, as in hill climbing.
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
        # Current individual and number of mutations since the last restart, per seed
        current_individuals: dict[int, Individual] = {}
        num_mutations: dict[int, int] = {}
        misclassified_individuals = []

        for _ in range(num_fitness_evaluations):
            seed_idx = self.selected_seed_indices[
                rnd_state.randint(len(self.selected_seed_indices))
            ]
            if seed_idx not in seed_individuals:
                seed_individuals[seed_idx] = Individual(
                    tensor_image=self.tensor_image_seeds[seed_idx], seed_idx=seed_idx
                )
            # Start, or restart after max_num_of_mutations_per_seed mutations
            if num_mutations.get(seed_idx, 0) in (0, self.max_num_of_mutations_per_seed):
                current_individuals[seed_idx] = seed_individuals[seed_idx]
                num_mutations[seed_idx] = 0

            # mutate returns a new individual: the seed does not change
            individual = current_individuals[seed_idx].mutate()
            num_mutations[seed_idx] += 1
            self.fitness.get_fitness(individual=individual)

            if individual.get_label() != reference_class:
                misclassified_individuals.append(individual)
                # Restart from the seed at the next selection
                num_mutations[seed_idx] = 0
            else:
                current_individuals[seed_idx] = individual

        return misclassified_individuals
