from .base import BasePipeline
from models.base import BaseModel
from torch import distributed
import torch.nn.functional as F
import torch
import torch.distributed as dist

@torch.no_grad()
def wrong_sample_fraction(features, centers, labels):
    feats = F.normalize(features, p=2, dim=-1)
    cents = F.normalize(centers, p=2, dim=-1)
    sims = torch.mm(feats, cents.T)                      # (B, C)

    B = feats.shape[0]
    true_sim = sims[torch.arange(B), labels]
    sims[torch.arange(B), labels] = -float('inf')
    max_neg = sims.max(dim=1).values                    # closest negative (k=1 definition)

    wrong = (true_sim <= max_neg)                        # wrong == NOT correct

    wrong_count = wrong.sum()
    total_count = torch.tensor(B, device=feats.device)

    # DDP: sum counts across all ranks so the fraction is global, not per-shard
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(wrong_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_count, op=dist.ReduceOp.SUM)

    return (wrong_count.float() / total_count.float()).item()

def head_decorr_loss(attn_weights: torch.Tensor, decor_weight=1) -> torch.Tensor:
    B, H, N, _ = attn_weights.shape
    heads = F.normalize(attn_weights.reshape(B, H, -1), p=2, dim=-1)  # (B, H, N*N)
    gram = torch.bmm(heads, heads.transpose(1, 2))                     # (B, H, H)
    eye = torch.eye(H, device=gram.device).unsqueeze(0)

    loss = (gram * (1 - eye)).pow(2).mean()
    #distributed.all_reduce(loss, op=distributed.ReduceOp.AVG)
    return loss * decor_weight

# Samples whose identity is hard to distinguish from others in the batch receive stronger head decorrelation pressure.
def head_decorr_loss_center_weighted(
    attn_weights: torch.Tensor,  # (B, H, N, N)
    features: torch.Tensor,      # (B, D) — l2-normalized embeddings
    centers: torch.Tensor,       # (B, D) — per-sample centers, zeros for unowned samples
    decor_weight=1,
) -> torch.Tensor:
    B, H, N, _ = attn_weights.shape

    # ------------------------------------------------------------------
    # 1. Identify valid rows — non-zero centers (owned by this GPU)
    # ------------------------------------------------------------------
    valid_mask = centers.norm(p=2, dim=1) > 1e-6 

    # ------------------------------------------------------------------
    # 2. Gather centers across all GPUs so every sample has its center
    # ------------------------------------------------------------------
    if distributed.is_available() and distributed.is_initialized():
        centers_all = [torch.zeros_like(centers)
                       for _ in range(distributed.get_world_size())]
        distributed.all_gather(centers_all, centers.detach())
        # Each GPU contributed its owned centers; sum fills all rows
        # (non-owned rows are zero on every GPU except the owner)
        centers_full = torch.stack(centers_all, dim=0).sum(dim=0)    # (B, D)
    else:
        centers_full = centers.detach()
    centers_full = F.normalize(centers_full, p=2, dim=-1)            # (B, D) safe norm

    # ------------------------------------------------------------------
    # 3. Confusability: mean cosine similarity to all other centers
    # ------------------------------------------------------------------
    center_sim    = torch.mm(centers_full, centers_full.T)           # (B, B)
    mask_diag     = 1 - torch.eye(B, device=centers.device)          # (B, B)
    confusability = (center_sim * mask_diag).sum(dim=1) / (B - 1)   # (B,) in [-1, 1]
    confusability = (confusability + 1) / 2                          # (B,) in [0, 1]
    weights       = confusability / (confusability.mean() + 1e-6)    # (B,) mean≈1

    # ------------------------------------------------------------------
    # 4. Per-sample decorr loss
    # ------------------------------------------------------------------
    heads = F.normalize(
        attn_weights.reshape(B, H, -1), p=2, dim=-1
    )                                                                 # (B, H, N²)
    gram  = torch.bmm(heads, heads.transpose(1, 2))                  # (B, H, H)
    eye   = torch.eye(H, device=gram.device).unsqueeze(0)
    per_sample_loss = (gram * (1 - eye)).pow(2).sum(dim=(1, 2))      # (B,)

    loss = (weights * per_sample_loss).mean()

    return loss * decor_weight


def head_decorr_loss_center_weighted_v2(
    attn_weights: torch.Tensor,  # (B, H, N, N)
    features: torch.Tensor,      # (B, D) — l2-normalized embeddings
    centers: torch.Tensor,       # (C, D) — ALL class centers
    labels: torch.Tensor,        # (B,) — class label for each sample
    decor_weight=1,
) -> torch.Tensor:
    B, H, N, _ = attn_weights.shape
    C = centers.shape[0]

    features = F.normalize(features, p=2, dim=-1)  # (B, D)
    centers = F.normalize(centers, p=2, dim=-1)    # (C, D)

    # Similarity of each sample to all class centers
    sample_to_all_centers = torch.mm(features, centers.T)  # (B, C)
    
    # Mask out own class based on actual labels
    mask_own_class = torch.ones(B, C, device=features.device)
    for i in range(B):
        mask_own_class[i, labels[i]] = 0  # Exclude own class
    
    confusability = (sample_to_all_centers * mask_own_class).sum(dim=1) / (C - 1)
    confusability = (confusability + 1) / 2  # [0, 1]
    weights = confusability / (confusability.mean() + 1e-6)

    # Per-sample decorr loss
    heads = F.normalize(attn_weights.reshape(B, H, -1), p=2, dim=-1)
    gram = torch.bmm(heads, heads.transpose(1, 2))
    eye = torch.eye(H, device=gram.device).unsqueeze(0)
    per_sample_loss = (gram * (1 - eye)).pow(2).sum(dim=(1, 2))

    loss = (weights * per_sample_loss).mean()
    return loss * decor_weight


def head_decorr_loss_center_weighted_v3(
    attn_weights: torch.Tensor,  # (B, H, N, N)
    features: torch.Tensor,      # (B, D) — l2-normalized embeddings
    centers: torch.Tensor,       # (C, D) — ALL class centers
    labels: torch.Tensor,        # (B,) — class label for each sample
    k: int = 1,                  # Top-K hardest confusing classes
    decor_weight=1,
    temperature = 2.0,
) -> torch.Tensor:
    B, H, N, _ = attn_weights.shape
    C = centers.shape[0]

    features = F.normalize(features, p=2, dim=-1)  # (B, D)
    centers = F.normalize(centers, p=2, dim=-1)    # (C, D)

    # Similarity of each sample to all class centers
    sample_to_all_centers = torch.mm(features, centers.T)  # (B, C)
    
    # Clone and mask out own class
    sample_to_all_centers_masked = sample_to_all_centers.clone()
    sample_to_all_centers_masked[torch.arange(B), labels] = -float('inf')
    
    # Get top-K highest similarities
    k_actual = min(k, C - 1)
    topk_sims = torch.topk(sample_to_all_centers_masked, k=k_actual, dim=1).values  # (B, k)
    
    # Confusability = mean of top-K similarities
    confusability = topk_sims.mean(dim=1)  # (B,)
    
    confusability = (confusability + 1) / 2  # [0, 1]
    weights = confusability / (confusability.mean() + 1e-6)

    # Add temperature
    weights = weights ** temperature

    # Per-sample decorr loss
    heads = F.normalize(attn_weights.reshape(B, H, -1), p=2, dim=-1)
    gram = torch.bmm(heads, heads.transpose(1, 2))
    eye = torch.eye(H, device=gram.device).unsqueeze(0)
    per_sample_loss = (gram * (1 - eye)).pow(2).mean(dim=(1, 2)) # .sum(dim=(1, 2))

    loss = (weights * per_sample_loss).mean()
    return loss * decor_weight


def head_decorr_loss_center_weighted_v3_exc(
    attn_weights: torch.Tensor,  # (B, H, N, N)
    features: torch.Tensor,      # (B, D) — l2-normalized embeddings
    centers: torch.Tensor,       # (C, D) — ALL class centers
    labels: torch.Tensor,        # (B,) — class label for each sample
    k: int = 1,                  # Top-K hardest confusing classes
    decor_weight=1,
    temperature=1.0,
) -> torch.Tensor:
    B, H, N, _ = attn_weights.shape
    C = centers.shape[0]

    # --- Weighting signal: fixed per-sample conditioning weight, no gradient. ---
    feats = F.normalize(features, p=2, dim=-1)  # (B, D)
    cents = F.normalize(centers, p=2, dim=-1)   # (C, D)

    sims = torch.mm(feats, cents.T)             # (B, C)

    # Similarity to the true class center (read before masking)
    true_sim = sims[torch.arange(B), labels]    # (B,)

    # Mask own class, take top-K negative centers (k=1 -> closest negative)
    sims[torch.arange(B), labels] = -float('inf')
    k_actual = min(k, C - 1)
    topk_sims = torch.topk(sims, k=k_actual, dim=1).values  # (B, k)
    confusability = topk_sims.mean(dim=1)                   # (B,)

    # Correctly-classified mask: true center still closest (excludes WRONG samples)
    correct = true_sim > confusability                      # (B,) bool

    # Map similarity from [-1,1] to [0,1], THEN zero out wrong samples
    h_tilde = (confusability + 1) / 2                       # (B,) in [0,1]
    h_tilde = h_tilde * correct.float()                     # wrong samples -> 0

    # Normalize by the batch mean over ALL B samples (zeros included)
    weights = h_tilde / (h_tilde.mean() + 1e-6)             # (B,)

    weights = weights ** temperature                        # temperature

    # --- Decorrelation objective: carries gradient to the backbone. ---
    heads = F.normalize(attn_weights.reshape(B, H, -1), p=2, dim=-1)
    gram = torch.bmm(heads, heads.transpose(1, 2))
    eye = torch.eye(H, device=gram.device).unsqueeze(0)
    per_sample_loss = (gram * (1 - eye)).pow(2).mean(dim=(1, 2))  # (B,)

    loss = (weights * per_sample_loss).mean()                    # divide by B
    return loss * decor_weight


def head_decorr_loss_center_weighted_v3_det(
    attn_weights: torch.Tensor,  # (B, H, N, N)
    features: torch.Tensor,      # (B, D) — l2-normalized embeddings
    centers: torch.Tensor,       # (C, D) — ALL class centers
    labels: torch.Tensor,        # (B,) — class label for each sample
    k: int = 1,                  # Top-K hardest confusing classes
    decor_weight=1,
    temperature = 2.0,
) -> torch.Tensor:
    B, H, N, _ = attn_weights.shape
    C = centers.shape[0]

    with torch.no_grad(): #! detach
        features = F.normalize(features, p=2, dim=-1)  # (B, D)
        centers = F.normalize(centers, p=2, dim=-1)    # (C, D)

        # Similarity of each sample to all class centers
        sample_to_all_centers = torch.mm(features, centers.T)  # (B, C)
        
        # Clone and mask out own class
        sample_to_all_centers_masked = sample_to_all_centers.clone()
        sample_to_all_centers_masked[torch.arange(B), labels] = -float('inf')
        
        # Get top-K highest similarities
        k_actual = min(k, C - 1)
        topk_sims = torch.topk(sample_to_all_centers_masked, k=k_actual, dim=1).values  # (B, k)
        
        # Confusability = mean of top-K similarities
        confusability = topk_sims.mean(dim=1)  # (B,)
        
        confusability = (confusability + 1) / 2  # [0, 1]
        weights = confusability / (confusability.mean() + 1e-6)

        # Add temperature
        weights = weights ** temperature

    # Per-sample decorr loss
    heads = F.normalize(attn_weights.reshape(B, H, -1), p=2, dim=-1)
    gram = torch.bmm(heads, heads.transpose(1, 2))
    eye = torch.eye(H, device=gram.device).unsqueeze(0)
    per_sample_loss = (gram * (1 - eye)).pow(2).mean(dim=(1, 2)) # .sum(dim=(1, 2))

    loss = (weights * per_sample_loss).mean()
    return loss * decor_weight



def head_decorr_loss_center_weighted_v4(
    attn_weights: torch.Tensor,  # (B, H, N, N)
    features: torch.Tensor,      # (B, D) — l2-normalized embeddings
    centers: torch.Tensor,       # (C, D) — ALL class centers
    labels: torch.Tensor,        # (B,) — class label for each sample
    k: int = 1,                  # Top-K hardest confusing classes
    decor_weight=1,
    temperature=2.0,
) -> torch.Tensor:
    B, H, N, _ = attn_weights.shape
    C = centers.shape[0]

    # --- Weighting signal: fixed per-sample conditioning weight, no gradient. ---
    with torch.no_grad():
        feats = F.normalize(features, p=2, dim=-1)  # (B, D)
        cents = F.normalize(centers, p=2, dim=-1)   # (C, D)

        sims = torch.mm(feats, cents.T)             # (B, C)

        # Similarity to the true class center (read before masking)
        true_sim = sims[torch.arange(B), labels]    # (B,)

        # Mask own class, take top-K negative centers (k=1 -> closest negative)
        sims[torch.arange(B), labels] = -float('inf')
        k_actual = min(k, C - 1)
        topk_sims = torch.topk(sims, k=k_actual, dim=1).values  # (B, k)
        confusability = topk_sims.mean(dim=1)                   # (B,)

        # Correctly-classified mask: true center still closest (excludes WRONG samples)
        correct = true_sim > confusability                      # (B,) bool

        # Map similarity from [-1,1] to [0,1], THEN zero out wrong samples
        h_tilde = (confusability + 1) / 2                       # (B,) in [0,1]
        h_tilde = h_tilde * correct.float()                     # wrong samples -> 0

        # Normalize by the batch mean over ALL B samples (zeros included)
        weights = h_tilde / (h_tilde.mean() + 1e-6)             # (B,)

        weights = weights ** temperature                        # temperature
    # weights is detached, shape (B,), exactly 0 for wrong samples

    # --- Decorrelation objective: carries gradient to the backbone. ---
    heads = F.normalize(attn_weights.reshape(B, H, -1), p=2, dim=-1)
    gram = torch.bmm(heads, heads.transpose(1, 2))
    eye = torch.eye(H, device=gram.device).unsqueeze(0)
    per_sample_loss = (gram * (1 - eye)).pow(2).mean(dim=(1, 2))  # (B,)

    loss = (weights * per_sample_loss).mean()                    # divide by B
    return loss * decor_weight


def head_decorr_loss_weighted(attn_weights, features, centers, decor_weight=1):
    attn_weights = attn_weights.float()
    features = features.float()
    centers = centers.float()

    cos_sim = (features.detach() * centers.detach()).sum(dim=-1).clamp(-1, 1)
    hardness = 1 - cos_sim                           # (B,) in [0, 2]
    weights = hardness / hardness.sum()              # sums to 1

    heads = F.normalize(attn_weights.reshape(attn_weights.size(0), attn_weights.size(1), -1), p=2, dim=-1)
    gram = torch.bmm(heads, heads.transpose(1, 2))
    eye = torch.eye(heads.size(1), device=gram.device).unsqueeze(0)
    per_sample_loss = (gram * (1 - eye)).pow(2).sum(dim=(1, 2))  # (B,)
    
    loss = (weights * per_sample_loss).sum()
    #distributed.all_reduce(loss, op=distributed.ReduceOp.AVG)
    return loss * decor_weight

def gather_all_centers(classifier):
    """Gather all class centers from all GPUs in distributed setting."""
    partial_fc = classifier.module.partial_fc if hasattr(classifier, "module") else classifier.partial_fc
    
    centers_local = partial_fc.weight.data  # (num_local, D)
    
    if distributed.is_available() and distributed.is_initialized():
        world_size = distributed.get_world_size()
        centers_list = [torch.zeros_like(centers_local) for _ in range(world_size)]
        distributed.all_gather(centers_list, centers_local)
        centers_all = torch.cat(centers_list, dim=0)  # Concatenate all: (num_classes, D)
    else:
        centers_all = centers_local
    
    return centers_all

class TrainKeypointModelClsPipeline(BasePipeline):

    def __init__(self,
                 model:BaseModel,
                 classifier:BaseModel,
                 optimizer,
                 lr_scheduler,
                 loss_type,
                 decor_weight,):
        super(TrainKeypointModelClsPipeline, self).__init__()

        self.model = model
        self.classifier = classifier
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.loss_type = loss_type
        self.decor_weight = decor_weight

    @property
    def module_names_list(self):
        return ['model', 'classifier', 'optimizer', 'lr_scheduler']

    def integrity_check(self, dataset):
        # color space check
        dataset_color_space = dataset.color_space
        assert dataset_color_space == self.model.config.color_space
        self.color_space = dataset_color_space
        self.make_train_transform()

    def make_train_transform(self):
        return self.model.make_train_transform()

    def __call__(self, batch):
        decorr_loss = 0.0
        if len(batch) == 7:
            sample1, targets, ldmk1, theta1, sample2, ldmk2, theta2 = batch
        else:
            raise ValueError('not supported batch format')
        if sample2.ndim == 1:
            inputs = sample1
            ldmks = ldmk1
        else:
            inputs = torch.cat([sample1, sample2], dim=0)
            ldmks = torch.cat([ldmk1, ldmk2], dim=0)
            targets = torch.cat([targets, targets], dim=0)

        feats = self.model(inputs, ldmks)

        # adaface
        loss = self.classifier(feats, targets.to(self.classifier.device))

        ########### 
        # decor loss
        model = self.model.module if hasattr(self.model, "module") else self.model
        classifier = self.classifier.module if hasattr(self.classifier, "module") else self.classifier
        if self.loss_type == "decor":
            decorr_loss = sum(
                head_decorr_loss(a)
                for a in model.net.decorr_attn_maps
            )
        elif self.loss_type == "decor_w":
            centers = classifier.partial_fc.centers_tmp
            decorr_loss = sum(
                head_decorr_loss_weighted(a, feats, centers) 
                for a in model.net.decorr_attn_maps
            )
        elif self.loss_type == "decor_c":
            centers = gather_all_centers(classifier)

            decorr_loss = sum(
                head_decorr_loss_center_weighted_v3(a, feats, centers, targets.to(feats.device), decor_weight=self.decor_weight)
                for a in model.net.decorr_attn_maps
            )
        elif self.loss_type == "decor_det":
            centers = gather_all_centers(classifier)

            decorr_loss = sum(
                head_decorr_loss_center_weighted_v3_det(a, feats, centers, targets.to(feats.device), decor_weight=self.decor_weight)
                for a in model.net.decorr_attn_maps
            )
        elif self.loss_type == "decor_exc":
            centers = gather_all_centers(classifier)

            decorr_loss = sum(
                head_decorr_loss_center_weighted_v3_exc(a, feats, centers, targets.to(feats.device), decor_weight=self.decor_weight)
                for a in model.net.decorr_attn_maps
            )
        elif self.loss_type == "decor_final":
            centers = gather_all_centers(classifier)

            decorr_loss = sum(
                head_decorr_loss_center_weighted_v4(a, feats, centers, targets.to(feats.device), decor_weight=self.decor_weight)
                for a in model.net.decorr_attn_maps
            )

        frac_wrong = None
        if self.loss_type in ("decor_c", "decor_det", "decor_exc", "decor_final"):
            frac_wrong = wrong_sample_fraction(feats, centers, targets.to(feats.device))

        if frac_wrong is not None and ((not dist.is_initialized()) or dist.get_rank() == 0):
            print(f"wrong_sample_frac={frac_wrong:.4f}")

        loss_total = loss + decorr_loss

        return loss_total

    def train(self):
        if not self.model.config.freeze:
            self.model.train()
        if not self.classifier.config.freeze:
            self.classifier.train()


    def eval(self):
        self.model.eval()
        self.classifier.eval()
