import numpy as np
import torch
from scipy import stats

from networks.vae import ConvVAE
from tig.representation.individual import Individual
from tig.utils.torch_utils import array_image_to_tensor_image


class Validator:
    def __init__(self, vae_model: ConvVAE, reconstruction_threshold: float) -> None:
        """
        Validity oracle with a VAE.
        An individual is valid if its reconstruction error is less than a threshold.
        Args:
            vae_model (ConvVAE): Trained VAE.
            reconstruction_threshold (float): Threshold on the reconstruction error.
        """
        assert (
            reconstruction_threshold > 0
        ), f"Reconstruction threshold must be greater than 0, found {reconstruction_threshold}"
        self.vae_model = vae_model
        self.vae_model.eval()
        self.reconstruction_threshold = reconstruction_threshold
        self.device = next(vae_model.parameters()).device

    def get_reconstruction_error(self, individual: Individual) -> float:
        """
        Get the reconstruction error of the current image (svg representation) of an individual.
        Args:
            individual (Individual): Individual to evaluate.
        Returns:
            float: Reconstruction error of the image of the individual.
        """
        # The VAE uses images with pixel values in [0, 1] (not normalized)
        array_image, _ = individual.get_image_array_and_tensor_representation()
        tensor_image = array_image_to_tensor_image(array_image=array_image, normalize=False)
        return float(
            compute_reconstruction_errors(vae_model=self.vae_model, tensor_images=tensor_image)[0]
        )

    def is_valid(self, individual: Individual) -> bool:
        """
        Check if an individual is valid.
        Args:
            individual (Individual): Individual to evaluate.
        Returns:
            bool: True if the reconstruction error is less than the threshold.
        """
        return self.get_reconstruction_error(individual) < self.reconstruction_threshold


def compute_reconstruction_errors(
    vae_model: ConvVAE, tensor_images: torch.Tensor, batch_size: int = 1024
) -> np.ndarray:
    """
    Compute the reconstruction error of each image with a VAE.
    Args:
        vae_model (ConvVAE): Trained VAE.
        tensor_images (torch.Tensor): Images with shape (N, 1, 28, 28) and pixel values
            in [0, 1] (i.e., not normalized).
        batch_size (int): Number of images that the VAE processes at the same time.
    Returns:
        np.ndarray: Reconstruction error of each image, with shape (N,).
    The reconstruction error is the mean squared error between the image and its
    reconstruction. The reconstruction decodes the mean of the latent distribution
    (no sampling), so the same image always has the same reconstruction error.
    """
    vae_model.eval()
    device = next(vae_model.parameters()).device
    errors = []
    with torch.no_grad():
        for start in range(0, len(tensor_images), batch_size):
            batch = tensor_images[start : start + batch_size].to(device)
            # The encoder gives the mean and the log variance: decode the mean
            mu, _ = vae_model.encoder(batch)
            reconstructed_batch = vae_model.decoder(mu)
            errors.append(((reconstructed_batch - batch) ** 2).mean(dim=(1, 2, 3)).cpu())
    return torch.cat(errors).numpy()


def get_validator(
    vae_model: ConvVAE, tensor_images: torch.Tensor, validity_confidence: float
) -> Validator:
    """
    Compute the threshold on the reconstruction error and make the validity oracle.
    The threshold comes from a gamma distribution fitted to the reconstruction
    errors of the images.
    Args:
        vae_model (ConvVAE): Trained VAE.
        tensor_images (torch.Tensor): Images that set the threshold, with shape (N, 1, 28, 28)
            and pixel values in [0, 1].
        validity_confidence (float): Confidence that sets the threshold.
    Returns:
        Validator: Validity oracle.
    The threshold is the validity_confidence quantile of the fitted gamma
    distribution (e.g., 0.95: 95% of the probability mass is below the threshold).
    The location of the distribution is fixed to 0, because the reconstruction
    errors are positive.
    """
    errors = compute_reconstruction_errors(vae_model=vae_model, tensor_images=tensor_images)
    shape, location, scale = stats.gamma.fit(errors, floc=0)
    threshold = float(stats.gamma.ppf(validity_confidence, shape, loc=location, scale=scale))
    return Validator(vae_model=vae_model, reconstruction_threshold=threshold)

