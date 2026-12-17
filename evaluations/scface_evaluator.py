from datasets import Dataset
import torch
from functools import partial
from .base_evaluator import BaseEvaluator
from tqdm import tqdm
import numpy as np
from .scface.evaluate import evaluate


def preprocess_transform(examples, image_transforms):
    images = [image.convert("RGB") for image in examples['image']]
    images = [image_transforms(image) for image in images]
    examples["pixel_values"] = images
    return examples


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

    indexes = torch.tensor([example["index"] for example in examples], dtype=torch.int)
    labels = torch.tensor([example["label"] for example in examples], dtype=torch.int)
    types = [example["type"] for example in examples]
    cameras = [example["camera"] for example in examples]
    distances = [example["distance"] for example in examples]

    return {
        "pixel_values": pixel_values,
        "index": indexes,
        "label": labels,
        "type": types,
        "camera": cameras,
        "distance": distances,
    }


class SCFaceEvaluator(BaseEvaluator):
    def __init__(self, name, data_path, transform, fabric, batch_size, num_workers):
        super().__init__(name, fabric, batch_size)
        self.name = name
        self.data_path = data_path
        dataset = Dataset.load_from_disk(data_path)
        preprocess = partial(preprocess_transform, image_transforms=transform)
        dataset = dataset.with_transform(preprocess)
        self.dataloader = fabric.setup_dataloader_from_dataset(dataset,
                                                               is_train=False,
                                                               batch_size=batch_size,
                                                               num_workers=num_workers,
                                                               collate_fn=collate_fn)


    def integrity_check(self, eval_color_space, pipeline_color_space):
        assert eval_color_space == pipeline_color_space


    @torch.no_grad()
    def evaluate(self, pipeline, epoch=0, step=0, n_images_seen=0):
        pipeline.eval()
        collection = self.extract(pipeline)
        collection_flip = self.extract(pipeline, flip_images=True)
        if self.fabric.local_rank == 0:
            result = self.compute_metric(collection, collection_flip)
            self.log(result, epoch, step, n_images_seen)
        else:
            result = {}
        return result

    def extract(self, pipeline, flip_images=False):
        all_features = []
        all_index = []
        all_labels = []
        all_types = []
        all_cameras = []
        all_distances = []

        for batch_idx, batch in tqdm(enumerate(self.dataloader), total=len(self.dataloader),
                                     desc=f'SCFace {self.name}',
                                     disable=self.fabric.local_rank != 0):
            batch = self.complete_batch(batch)  # needed for last batch to be gather compatible

            if self.is_debug_run():
                if batch_idx > 10:
                    break

            images = batch['pixel_values']
            index = batch['index']
            labels = batch['label']
            types = batch['type']
            cameras = batch['camera']
            distances = batch['distance']

            if flip_images:
                images = torch.flip(images, dims=[3])
            features = pipeline(images)
            all_features.append(features.cpu().detach())
            all_index.append(index.cpu().detach())
            all_labels.append(labels.cpu().detach())
            all_types.extend(types)
            all_cameras.extend(cameras)
            all_distances.extend(distances)

        # aggregate across all gpus
        per_gpu_collection = {
            "index": torch.cat(all_index, dim=0),
            'features': torch.cat(all_features, dim=0),
            'label': torch.cat(all_labels, dim=0),
            'type': all_types,
            'camera': all_cameras,
            'distance': all_distances,
        }

        # cpu based gathering just in case we have a lot of data
        collection = self.gather_collection(method='cpu', per_gpu_collection=per_gpu_collection)
        return collection


    def compute_metric(self, collection, collection_flip):
        if self.is_debug_run():
            print('Debug run, skipping metric computation')
            return {'rank1_overall': 0.0}

        embeddings = (collection['features'] + collection_flip['features']).numpy()
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

        result = evaluate(
            features=embeddings,
            labels=collection['label'].numpy(),
            types=collection['type'],
            cameras=collection['camera'],
            distances=collection['distance'],
        )
        return result
