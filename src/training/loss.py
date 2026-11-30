import torch
import torch.nn as nn


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, queries: torch.tensor, documents: torch.tensor):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between the query 

        Returns: A 1d torch tensor 
        """
        B = queries.shape[0]
        numerator = torch.exp(self.f(documents).T @ self.g(queries))
        denominator = torch.sum(torch.exp(self.f(documents).T @ self.g(queries)))

        return -torch.log(numerator/denominator)
        # raise NotImplementedError()

    # fast calculate:
    # def calculate_dpr_loss(matching_score,labels):
    #     return F.nll_loss(input=F.log_softmax(matching_score,dim=1),target=labels)