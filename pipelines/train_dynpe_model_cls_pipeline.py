"""
Training pipeline for Vision Transformer with Dynamic Positional Encoding (DynPE).

This pipeline extends the standard training pipeline to support theta-based
dynamic positional encoding. It automatically passes theta from the batch to
the model, enabling adaptive PE based on augmentation intensity.

Key differences from standard pipeline:
- Extracts theta from batch and passes to model
- Supports backward compatibility (works without theta)
- Compatible with all existing dataset formats
"""

from .base import BasePipeline
from models.base import BaseModel
import torch


class TrainDynPEModelClsPipeline(BasePipeline):
    """
    Training pipeline for models with Dynamic Positional Encoding support.

    This pipeline automatically extracts theta from the batch (if available)
    and passes it to the model. The model (e.g., ViT-DynPE) uses theta to
    compute augmentation intensity and adapt the positional encoding weight.

    Batch formats supported:
    - (inputs, targets): Standard format without augmentation metadata
    - (inputs, placeholder, targets, theta): Format with theta from augmenter
    - (inputs, targets, ldmk1, theta1, sample2, ldmk2, theta2): Advanced format

    The pipeline is fully backward compatible - if theta is not in the batch,
    the model will use standard positional encoding.
    """

    def __init__(self,
                 model: BaseModel,
                 classifier: BaseModel,
                 optimizer,
                 lr_scheduler):
        super(TrainDynPEModelClsPipeline, self).__init__()

        self.model = model
        self.classifier = classifier
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    @property
    def module_names_list(self):
        return ['model', 'classifier', 'optimizer', 'lr_scheduler']

    def integrity_check(self, dataset):
        # Color space check
        dataset_color_space = dataset.color_space
        assert dataset_color_space == self.model.config.color_space
        self.color_space = dataset_color_space
        self.make_train_transform()

    def make_train_transform(self):
        return self.model.make_train_transform()

    def __call__(self, batch):
        """
        Process a batch through the model and classifier.

        This method extracts theta and/or quality_score from the batch if available
        and passes them to the model for dynamic PE computation.

        Args:
            batch: Tuple containing:
                - (inputs, targets): Standard format
                - (inputs, placeholder, targets, theta): With theta
                - (inputs, placeholder, targets, theta, quality_score): With theta and quality
                - (inputs, targets, ldmk1, theta1, sample2, ldmk2, theta2): Advanced

        Returns:
            loss: Classification loss from the classifier
        """
        # Initialize theta and quality_score as None
        theta = None
        quality_score = None

        if len(batch) == 2:
            # Standard format: (inputs, targets)
            inputs, targets = batch

        elif len(batch) == 4:
            # Format with theta: (inputs, placeholder, targets, theta)
            inputs, placeholder, targets, theta = batch

        elif len(batch) == 5:
            # Format with theta and quality_score: (inputs, placeholder, targets, theta, quality_score)
            inputs, placeholder, targets, theta, quality_score = batch

        elif len(batch) == 7:
            # Advanced format with two samples and their thetas
            inputs, targets, ldmk1, theta1, sample2, ldmk2, theta2 = batch
            theta = theta1  # Use first theta

            # If second sample is provided, concatenate
            if sample2.ndim != 1:
                inputs = torch.cat([inputs, sample2], dim=0)
                targets = torch.cat([targets, targets], dim=0)
                # Concatenate thetas for both samples
                if theta is not None and theta2 is not None:
                    theta = torch.cat([theta, theta2], dim=0)
        else:
            raise ValueError(f'Unsupported batch format with {len(batch)} elements')

        # Forward pass with theta and/or quality_score
        # Model will compute intensity and adapt PE accordingly
        # If both are None, model will use standard PE
        feats = self.model(inputs, theta=theta, quality_score=quality_score)        # Classification loss
        loss = self.classifier(feats, targets.to(self.classifier.device))

        return loss

    def train(self):
        """Set model and classifier to training mode."""
        if not self.model.config.freeze:
            self.model.train()
        if not self.classifier.config.freeze:
            self.classifier.train()

    def eval(self):
        """Set model and classifier to evaluation mode."""
        self.model.eval()
        self.classifier.eval()
