"""
Inference pipeline for Vision Transformer with Dynamic Positional Encoding (DynPE).

This pipeline supports passing optional quality scores during inference to enable
quality-aware positional encoding adaptation. When quality scores are not available,
it behaves exactly like the standard inference pipeline.

Key Features:
- Accepts batch or (batch, quality_score) tuple
- Backward compatible with standard inference
- Enables quality-adaptive PE during inference
"""

from .base import BasePipeline
from models.base import BaseModel


class InferDynPEModelPipeline(BasePipeline):
    """
    Inference pipeline for models with Dynamic Positional Encoding support.

    This pipeline can handle:
    1. Standard batch (images only) → uses full PE
    2. Batch with quality scores (images, quality) → adapts PE based on quality

    Quality scores represent face quality/alignment confidence in [0, 1]:
    - 1.0 = Perfect quality/alignment → Full PE (weight = 1.0)
    - 0.0 = Poor quality/alignment → Reduced PE (weight → min)

    Common quality score sources:
    - Faceness scores from face detector
    - Alignment confidence from landmark detector
    - Face quality scores from quality estimator
    - Blur/occlusion metrics

    Example Usage:
        >>> pipeline = InferDynPEModelPipeline(model)
        >>>
        >>> # Standard inference (no quality)
        >>> embeddings = pipeline(images)
        >>>
        >>> # Quality-aware inference
        >>> embeddings = pipeline((images, quality_scores))
    """

    def __init__(self,
                 model: BaseModel,
                 ):
        super(InferDynPEModelPipeline, self).__init__()

        self.model = model
        self.eval()

    @property
    def module_names_list(self):
        return ['model', ]

    def integrity_check(self, dataset_color_space):
        # Color space check
        assert dataset_color_space == self.model.config.color_space
        self.color_space = dataset_color_space
        self.make_test_transform()

    def make_test_transform(self):
        return self.model.make_test_transform()

    def __call__(self, batch):
        """
        Process a batch through the model for inference.

        Args:
            batch: Can be either:
                - Tensor [B, C, H, W]: Images only (standard inference)
                - Tuple (images, quality_scores): Images with quality scores
                  where quality_scores is [B] or scalar in [0, 1]

        Returns:
            feats: [B, num_classes] feature embeddings

        Examples:
            # Standard inference (no quality adaptation)
            >>> features = pipeline(images)

            # With quality scores (adapts PE based on quality)
            >>> features = pipeline((images, quality_scores))

            # Example with faceness scores
            >>> faces, probs = detector.detect(image)
            >>> face_images = extract_faces(image, faces)
            >>> embeddings = pipeline((face_images, probs))
        """
        # Check if batch contains quality scores
        if isinstance(batch, tuple) and len(batch) == 2:
            # Batch with quality scores: (images, quality_scores)
            inputs, quality_score = batch
            feats = self.model(inputs, quality_score=quality_score)
        else:
            # Standard batch: images only
            inputs = batch
            feats = self.model(inputs)

        return feats

    def train(self):
        raise NotImplementedError('InferDynPEModelPipeline does not support train mode')

    def eval(self):
        self.model.eval()
