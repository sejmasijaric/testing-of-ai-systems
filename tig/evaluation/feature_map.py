import numpy as np
import torch

from tig.representation.individual import Individual


class FeatureMap:
    # Pixel value (in [0, 1]) from which a pixel is part of the digit, for both features
    THRESHOLD: float = 0.5

    def __init__(self, tensor_images: torch.Tensor) -> None:
        """
        Make an empty feature map with two features: boldness and orientation.
        The ranges and the granularity of the features are computed automatically 
        from a set of images.
        Args:
            tensor_images (torch.Tensor): Images (normalized) with shape (N, 1, 1, 28, 28), as in the seed pool.
                They set the ranges and the granularity.
        The features are computed on the converted images (png-svg-png), as for the
        generated individuals. The range of each feature goes from its minimum to its
        maximum value on these images. The number of cells of each feature follows
        the Sturges rule: ceil(log2(N)) + 1 cells of the same width.
        """
        individuals = [Individual(tensor_image=tensor_image) for tensor_image in tensor_images]
        boldness_values, orientation_values = self._get_feature_values(individuals)
        num_cells = int(np.ceil(np.log2(len(individuals)))) + 1
        # Edges of the cells of each feature (num_cells + 1 edges)
        self.boldness_edges = np.linspace(boldness_values.min(), boldness_values.max(), num_cells + 1)
        self.orientation_edges = np.linspace(orientation_values.min(), orientation_values.max(), num_cells + 1)
        # Number of individuals in each cell
        self.counts = np.zeros((num_cells, num_cells), dtype=int)

    @classmethod
    def _get_feature_values(cls, individuals: list[Individual]) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the boldness and the orientation of each individual.
        Args:
            individuals (list[Individual]): Individuals.
        Returns:
            tuple[np.ndarray, np.ndarray]: Boldness values and orientation values.
        """
        boldness_values = np.array([ind.get_boldness_feature_value(threshold=cls.THRESHOLD) for ind in individuals])
        orientation_values = np.array([ind.get_orientation_feature_value(threshold=cls.THRESHOLD) for ind in individuals])
        return boldness_values, orientation_values

    @staticmethod
    def _get_cell_index(value: float, edges: np.ndarray) -> int:
        """
        Get the cell of a feature value. A value outside the range goes in the
        first or in the last cell.
        Args:
            value (float): Feature value.
            edges (np.ndarray): Edges of the cells of the feature.
        Returns:
            int: Cell index.
        """
        num_cells = len(edges) - 1
        # searchsorted gives the index of the first edge greater than the value
        index = int(np.searchsorted(edges, value, side="right")) - 1
        return min(max(index, 0), num_cells - 1)

    def fill_map(self, misclassified_individuals: list[Individual]) -> None:
        """
        Put each individual in the cell of its feature values.
        Args:
            misclassified_individuals (list[Individual]): Individuals to put in the map.
        """
        for individual in misclassified_individuals:
            self.counts[self.get_cell(individual)] += 1

    def get_shape(self) -> tuple[int, int]:
        """
        Get the shape of the feature map.
        Returns:
            tuple[int, int]: Number of cells for the boldness and number of cells for the orientation.
        """
        return self.counts.shape

    def get_cell(self, individual: Individual) -> tuple[int, int]:
        """
        Get the cell of an individual, i.e., the cell of its feature values.
        The individual does not go in the map (see fill_map).
        Args:
            individual (Individual): Individual.
        Returns:
            tuple[int, int]: Cell for the boldness and cell for the orientation.
        """
        boldness = individual.get_boldness_feature_value(threshold=self.THRESHOLD)
        orientation = individual.get_orientation_feature_value(threshold=self.THRESHOLD)
        return (
            self._get_cell_index(boldness, self.boldness_edges),
            self._get_cell_index(orientation, self.orientation_edges),
        )

    def get_num_individuals(self) -> int:
        """
        Get the number of individuals in the map.
        Returns:
            int: Number of individuals that fill_map put in the map.
        """
        return int(self.counts.sum())

    def get_coverage(self) -> float:
        """
        Get the coverage of the feature map.
        Returns:
            float: Number of cells with at least one individual, divided by the number of cells.
        """
        return float((self.counts > 0).sum() / self.counts.size)
