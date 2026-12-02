"""Pure PyTorch compatibility fallback for AdaPoinTr inference.

Only the four operators used by the official model are implemented.  It keeps
identical tensor contracts and is intentionally isolated from genvggt360.
"""
import torch


def furthest_point_sample(xyz, npoint):
    b, n, _ = xyz.shape
    centroids = torch.empty((b, npoint), dtype=torch.long, device=xyz.device)
    distance = torch.full((b, n), float("inf"), device=xyz.device)
    farthest = torch.zeros((b,), dtype=torch.long, device=xyz.device)
    batch = torch.arange(b, device=xyz.device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)
        dist = ((xyz - centroid) ** 2).sum(-1)
        distance = torch.minimum(distance, dist)
        farthest = distance.max(-1).indices
    return centroids


def gather_operation(features, idx):
    return torch.gather(features, 2, idx[:, None].expand(-1, features.shape[1], -1))


def three_nn(unknown, known):
    distance = torch.cdist(unknown.float(), known.float())
    values, indices = torch.topk(distance, k=3, dim=-1, largest=False, sorted=True)
    return values.to(unknown.dtype), indices.int()


def three_interpolate(features, idx, weight):
    idx = idx.long()
    b, c, _ = features.shape
    n = idx.shape[1]
    expanded = features[:, :, None, :].expand(-1, -1, n, -1)
    gathered = torch.gather(expanded, 3, idx[:, None].expand(-1, c, -1, -1))
    return (gathered * weight[:, None]).sum(-1)
