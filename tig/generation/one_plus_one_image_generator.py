import torch

from tig.generation.fitness import Fitness
from tig.generation.image_generator import ImageGenerator
from tig.representation.individual import Individual


class OnePlusOneImageGenerator(ImageGenerator):

    def __init__(
        self,
        tensor_image_seeds: torch.Tensor,
        fitness: Fitness,
        num_seeds_to_select: int,
        max_num_of_mutations_per_seed: int,
        num_neighbors: int,
    ) -> None:
        super().__init__(
            fitness=fitness,
            num_seeds_to_select=num_seeds_to_select,
            tensor_image_seeds=tensor_image_seeds,
        )
        self.max_num_of_mutations_per_seed = max_num_of_mutations_per_seed
        self.num_neighbors = num_neighbors

    def generate(self, num_fitness_evaluations: int) -> list[Individual]:
        """
        Generate misclassifications with hill climbing from the selected seeds.
        The generator takes the selected seeds one after the other (and starts again
        from the first one if there is budget left). For each seed:
        1. It evaluates the seed (the evaluation counts towards the budget).
        2. It mutates the current individual num_neighbors times and evaluates
           each neighbor.
        3. If the best neighbor has a lower fitness than the current individual,
           the best neighbor becomes the current individual. Otherwise, the search
           is in a local optimum and goes to the next seed.
        4. If the current individual is misclassified, the generator keeps it and
           goes to the next seed. Otherwise, it repeats from step 2, at most
           max_num_of_mutations_per_seed times.
        Args:
            num_fitness_evaluations (int): Number of fitness evaluations (model executions).
        Returns:
            list[Individual]: Misclassified individuals.
        """
        reference_class = self.fitness.reference_class
        misclassified_individuals = []
        num_evaluations = 0
        step = 0

        while num_evaluations < num_fitness_evaluations:
            seed_idx = self.selected_seed_indices[step % len(self.selected_seed_indices)]
            step += 1

            # 1. The seed
            current = Individual(
                tensor_image=self.tensor_image_seeds[seed_idx], seed_idx=seed_idx
            )
            current_fitness = self.fitness.get_fitness(individual=current)
            num_evaluations += 1

            for _ in range(self.max_num_of_mutations_per_seed):
                # 2. The neighbors (never more evaluations than the budget)
                best_neighbor, best_fitness = None, current_fitness
                for _ in range(self.num_neighbors):
                    if num_evaluations >= num_fitness_evaluations:
                        break
                    neighbor = current.mutate()
                    neighbor_fitness = self.fitness.get_fitness(individual=neighbor)
                    num_evaluations += 1
                    if neighbor_fitness < best_fitness:
                        best_neighbor, best_fitness = neighbor, neighbor_fitness

                # 3. Local optimum (or no budget left): go to the next seed
                if best_neighbor is None:
                    break
                current, current_fitness = best_neighbor, best_fitness

                # 4. Misclassification: keep it and go to the next seed
                if current.get_label() != reference_class:
                    misclassified_individuals.append(current)
                    break

        return misclassified_individuals
