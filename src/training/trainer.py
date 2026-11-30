import torch
import torch.nn as nn
from src.training.loss import DPRLoss
from src.evaluation.metrics import Evaluate

class Trainer:
    def __init__(self):
        self.criterion = DPRLoss()

    def train(query_encoder: nn.Module, document_encoder: nn.Module):

        dataloader = torch.dataloader
        for batch in dataloader:
            with torch.no_grad():

                # for epoch in range(epochs):
                #     opt.zero_grad()
                #     loss.backward()
                #     opt.step()
                #     total += loss.item()
        # raise NotImplementedError()

    def validate(model,dataloader):
        model.eval()
        query_embeddings = []
        for batch in dataloader:
            with torch.no_grad():
                query_embedding, doc_embedding  = model(**batch)
            query_embeddings.append(query_embedding)

        query_embeddings = torch.cat(query_embeddings,dim=0)

        scores = Evaluate()

        return scores, loss
