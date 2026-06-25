import math
import torch
import numpy as np
from torch.utils.data import Sampler
import torch.distributed as dist

class DistributedWeightedSampler(Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, q=0.5):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.q = q
        self.weights = self._calculate_weights()
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
    def _calculate_weights(self):
        if hasattr(self.dataset, 'targets'):
            targets = np.array(self.dataset.targets)
        elif hasattr(self.dataset, 'labels'):
            targets = np.array(self.dataset.labels)
        else:
            raise AttributeError("Dataset must have 'targets' or 'labels' attribute for weighted sampling.")
        class_counts = np.bincount(targets)
        class_counts = np.maximum(class_counts, 1)
        class_weights = 1. / np.power(class_counts, self.q)
        sample_weights = torch.from_numpy(class_weights[targets]).double()
        return sample_weights

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g)
        indices = indices.tolist()
        indices = indices[self.rank : self.total_size : self.num_replicas]

        assert len(indices) == self.num_samples
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch