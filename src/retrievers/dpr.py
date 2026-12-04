from src.retrievers.models.encoder import TransformerEncoder
from src.retrievers.base_retriever import Retriever
from src.data_utils.document import Document
import faiss
import torch


class DPR(Retriever):
    def __init__(self, cfg, documents, query_encoder=None, document_encoder=None):
        self.cfg = cfg
        self.__load_models(query_encoder, document_encoder)
        self.index_id_to_db_id = []
        self.index_documents = []
        self.index_faiss = self.__BuildIndex(documents)
    
    def __load_models(self, query_encoder, document_encoder):
        if query_encoder is None:
            query_encoder = TransformerEncoder()

        if document_encoder is None:
            document_encoder = TransformerEncoder()

        self.query_encoder = query_encoder
        self.document_encoder = document_encoder

    def __BuildIndex(self, documents):
        return self.__BuildIndex_faiss(documents)

    def __BuildIndex_faiss(self, documents):
        texts = []

        for passage_list, document_id_list in zip(
            documents["text"],
            documents["document_id"],
        ):
            for passage, document_id in zip(
                passage_list,
                document_id_list,
            ):
                texts.append(passage)
                self.index_id_to_db_id.append(document_id)
                self.index_documents.append(Document(passage, document_id))

        passage_vectors = []
        self.document_encoder.eval()

        for start in range(0, len(texts), self.cfg.training.batch_size):
            text_batch = texts[start:start + self.cfg.training.batch_size]

            with torch.no_grad():
                passage_vectors.append(self.document_encoder(text_batch))

        passage_vectors = torch.cat(passage_vectors)

        passage_vectors = (
            passage_vectors
            .detach()
            .cpu()
            .numpy()
            .astype("float32")
        )

        index_faiss = faiss.IndexFlatIP(passage_vectors.shape[1])
        index_faiss.add(passage_vectors)

        return index_faiss

    def CalculateScores(self, queries: list[str]):
        self.query_encoder.eval()
        with torch.no_grad():
            query_vectors = self.query_encoder(queries)

        query_vectors = (
            query_vectors
            .detach()
            .cpu()
            .numpy()
            .astype("float32")
        )

        scores, _ = self.index_faiss.search(
            query_vectors,
            min(self.cfg.top_k, self.index_faiss.ntotal),
        )

        return scores

    def Lookup(self, queries: list[str], k: int) -> list[list[Document]]:
        self.query_encoder.eval()
        retrieved_documents = []

        for start in range(0, len(queries), self.cfg.training.batch_size):
            query_batch = queries[start:start + self.cfg.training.batch_size]

            with torch.no_grad():
                query_vectors = self.query_encoder(query_batch)

            query_vectors = (
                query_vectors
                .detach()
                .cpu()
                .numpy()
                .astype("float32")
            )

            _, positions = self.index_faiss.search(
                query_vectors,
                min(k, self.index_faiss.ntotal),
            )

            retrieved_documents.extend(
                [
                    [self.index_documents[position] for position in query_positions]
                    for query_positions in positions
                ]
            )

        return retrieved_documents
