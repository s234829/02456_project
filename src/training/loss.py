import torch
import torch.nn as nn
from torch.nn import functional as F


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, queries: torch.Tensor, documents: torch.Tensor):
        scores = torch.matmul(queries, documents.T)
        labels = torch.arange(scores.size(0), device=scores.device)
        return F.cross_entropy(scores, labels)
