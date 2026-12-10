import torch
from torch import nn

from tig.generation.fitness import Fitness
from tig.representation.individual import Individual


class ModelConfidenceFitness(Fitness):

    def __init__(self, model: nn.Module, reference_class: int) -> None:
        super().__init__(model=model, reference_class=reference_class)

    def get_fitness(self, individual: Individual) -> float:
        """
        Execute the model on the individual and compute its fitness from the
        confidence of the model. See Fitness.get_fitness.
        The fitness is the probability of the reference class minus the highest
        probability of the other classes:
        - fitness > 0: the model predicts the reference class;
        - fitness < 0: the model predicts another class (misclassification).
        Args:
            individual (Individual): Individual to evaluate.
        Returns:
            float: Fitness value.
        """
        # The tensor image is normalized, as the classifier requires
        _, tensor_image = individual.get_image_array_and_tensor_representation()

        # eval mode: the classifier has dropout layers, which are random in train mode
        self.model.eval()
        device = next(self.model.parameters()).device
        with torch.no_grad():
            # The output has shape (1, 10): one log-probability (log_softmax) for each class
            log_probabilities = self.model(tensor_image.to(device))
        probabilities = log_probabilities.exp()[0].cpu()

        reference_probability = probabilities[self.reference_class].item()
        other_probabilities = torch.cat(
            [
                probabilities[: self.reference_class],
                probabilities[self.reference_class + 1 :],
            ]
        )
        fitness_value = reference_probability - other_probabilities.max().item()
        label = int(probabilities.argmax().item())

        individual.set_fitness(fitness_value=fitness_value)
        individual.set_label(label=label)
        return fitness_value
