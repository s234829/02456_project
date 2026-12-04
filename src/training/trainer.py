import torch
import torch.nn as nn
from src.training.loss import DPRLoss

class Trainer:
    def __init__(self):
        self.criterion = DPRLoss()

    def train(
        self,
        query_encoder: nn.Module,
        document_encoder: nn.Module,
        training_data,
        batch_size: int,
        epochs: int,
        learning_rate: float,
    ):
        optimizer = torch.optim.Adam(
            list(query_encoder.parameters())
            + list(document_encoder.parameters()),
            lr=learning_rate,
        )

        query_encoder.train()
        document_encoder.train()

        for epoch in range(epochs):
            total_loss = 0.0

            for start in range(0, training_data.num_rows, batch_size):
                batch = training_data[start:start + batch_size]

                queries = list(batch["question"])
                passages = [passage_list[0] for passage_list in batch["text"]]

                query_vectors = query_encoder(queries)
                document_vectors = document_encoder(passages)
                loss = self.criterion(query_vectors, document_vectors)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            print(f"DPR epoch {epoch + 1} loss: {total_loss}")

        return query_encoder, document_encoder
