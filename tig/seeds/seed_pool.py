from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.utils.data import Dataset

from tig.representation.individual import Individual


@dataclass
class SeedPoolStatistics:
    """
    Counts collected while building the seed pool of one class.
    Attributes:
        reference_class (int): Selected class.
        num_images_of_class (int): Test images with label reference_class.
        num_natural_failures (int): Images that the model misclassifies already
            (before any conversion).
        num_conversion_failures (int): Images that the model classifies correctly,
            but misclassifies after the conversion png-svg-png.
        num_seeds (int): Images kept in the seed pool.
    """

    reference_class: int
    num_images_of_class: int
    num_natural_failures: int
    num_conversion_failures: int
    num_seeds: int

    @property
    def conversion_failure_rate(self) -> float:
        """
        Fraction of conversion failures among the images that pass the first filter
        (i.e., without the natural failures). The project requires < 2%.
        """
        num_correct = self.num_images_of_class - self.num_natural_failures
        return self.num_conversion_failures / num_correct if num_correct > 0 else 0.0

    def to_dict(self) -> dict:
        stats = asdict(self)
        stats["conversion_failure_rate"] = self.conversion_failure_rate
        return stats

    def __str__(self) -> str:
        return (
            f"Seed pool for class {self.reference_class}:\n"
            f"  test images of the class:  {self.num_images_of_class}\n"
            f"  natural failures:          {self.num_natural_failures}\n"
            f"  conversion failures:       {self.num_conversion_failures} "
            f"({100 * self.conversion_failure_rate:.2f}% of the correctly classified images)\n"
            f"  seeds kept:                {self.num_seeds}"
        )


def _predict_labels(model: nn.Module, tensor_images: torch.Tensor) -> torch.Tensor:
    """
    Predict the labels of a batch of images.
    Args:
        model (nn.Module): Trained classifier.
        tensor_images (torch.Tensor): Images (normalized) with shape (B, 1, 28, 28).
    Returns:
        torch.Tensor: Predicted labels with shape (B,).
    """
    # eval mode: the classifier has dropout layers, which are random in train mode
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        return model(tensor_images.to(device)).argmax(dim=1).cpu()


def build_seed_pool(
    model: nn.Module, dataset: Dataset, reference_class: int
) -> tuple[torch.Tensor, SeedPoolStatistics]:
    """
    Build the seed pool of a class and count the images discarded by each filter.
    1. Keep only the images with label reference_class.
    2. Discard the images that the model misclassifies (natural failures).
    3. Discard the images that the model misclassifies after the conversion
       png-svg-png (conversion failures).
    The kept images are the original (not converted) images: the constructor of
    Individual converts them again.
    Args:
        model (nn.Module): Trained classifier.
        dataset (Dataset): Dataset of (image, label) pairs. Each image has shape (1, 28, 28).
        reference_class (int): Class label to filter images.
    Returns:
        tuple[torch.Tensor, SeedPoolStatistics]: Images with shape (N, 1, 1, 28, 28)
            and the counts of each filter.
    """
    # 1. Images of the class
    class_images = [image for image, label in dataset if label == reference_class]
    if len(class_images) == 0:
        raise ValueError(f"The dataset has no images with label {reference_class}")

    # 2. Natural failures (one batched prediction, the images are not converted yet)
    predictions = _predict_labels(model=model, tensor_images=torch.stack(class_images))
    correct_images = [
        image
        for image, prediction in zip(class_images, predictions)
        if int(prediction) == reference_class
    ]
    num_natural_failures = len(class_images) - len(correct_images)

    # 3. Conversion failures. The vectorization is the slow part (once per image).
    kept_images = []
    for image in correct_images:
        # Add the batch dimension: from (1, 28, 28) to (1, 1, 28, 28)
        tensor_image = image.unsqueeze(0)
        individual = Individual(tensor_image=tensor_image)
        _, converted_tensor_image = (
            individual.get_image_array_and_tensor_representation()
        )
        prediction = _predict_labels(model=model, tensor_images=converted_tensor_image)
        if int(prediction[0]) == reference_class:
            kept_images.append(tensor_image)
    num_conversion_failures = len(correct_images) - len(kept_images)

    statistics = SeedPoolStatistics(
        reference_class=reference_class,
        num_images_of_class=len(class_images),
        num_natural_failures=num_natural_failures,
        num_conversion_failures=num_conversion_failures,
        num_seeds=len(kept_images),
    )
    if len(kept_images) == 0:
        return torch.empty((0, 1, 1, 28, 28)), statistics
    return torch.stack(kept_images), statistics


def get_all_correctly_classified_images_of_a_class(
    model: nn.Module, dataset: Dataset, reference_class: int
) -> torch.Tensor:
    """
    Get all images of a specific class that are correctly classified by the model,
    also after the conversion png-svg-png.
    Args:
        model (nn.Module): Trained model.
        dataset (Dataset): Dataset of (image, label) pairs. Each image has shape (1, 28, 28).
        reference_class (int): Class label to filter images.
    Returns:
        torch.Tensor: Images with shape (N, 1, 1, 28, 28).
    """
    tensor_images, _ = build_seed_pool(
        model=model, dataset=dataset, reference_class=reference_class
    )
    return tensor_images
