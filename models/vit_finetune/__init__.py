from ..base import BaseModel
from .vit_finetune import VisionTransformer
from torchvision import transforms


class ViTFinetuneModel(BaseModel):

    """
    A class representing a Vision Transformer (ViT) model for finetuning that inherits from the BaseModel class.

    This model randomly omits positional embeddings for half of the training samples to improve robustness.
    During training, 50% of samples get positional embeddings while the other 50% don't.
    During inference, positional embeddings are always used.
    """

    def __init__(self, net, config):
        super(ViTFinetuneModel, self).__init__(config)
        self.net = net


    @classmethod
    def from_config(cls, config):

        if config.name == 'small':
            net = VisionTransformer(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=12,
                                    mlp_ratio=5, num_heads=8, drop_path_rate=0.1, norm_layer="ln",
                                    mask_ratio=config.mask_ratio, pos_drop_rate=config.pos_drop_rate)
        elif config.name == 'base':
            net = VisionTransformer(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=24,
                                    mlp_ratio=3, num_heads=16, drop_path_rate=0.1, norm_layer="ln",
                                    mask_ratio=config.mask_ratio, pos_drop_rate=config.pos_drop_rate)
        else:
            raise NotImplementedError

        model = cls(net, config)
        model.eval()
        return model

    def forward(self, x):
        if self.input_color_flip:
            x = x.flip(1)
        return self.net(x)

    def make_train_transform(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        return transform

    def make_test_transform(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        return transform

def load_model(model_config):
    model = ViTFinetuneModel.from_config(model_config)
    return model
