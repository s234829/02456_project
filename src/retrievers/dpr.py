from src.retrievers.models.encoder import TransformerEncoder
from src.retrievers.base_retriever import Retriever
# temp while encoderes are not coded 
from transformers import (
    DPRContextEncoder,
    DPRQuestionEncoder
)
import faiss

class DPR(Retriever):
    def __init__(self, cfg):
        self.cfg = cfg
        self.__load_models()
        self.__BuildIndex()
        self.__BuildIndex_faiss()
        self.index_id_to_db_id = []
    
    def __load_models(self):
        # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
        # query_encoder = TransformerEncoder(...)
        # document_encoder = TransformerEncoder(...)
        query_encoder = DPRContextEncoder()
        document_encoder = DPRQuestionEncoder()

        query_weights_path = self.cfg.model.get('query_encoder_weights_path', None)
        if self.cfg.model.get('query_encoder_weights_path', None):
            query_encoder.load_state_dict(query_weights_path)

        document_weights_path = self.cfg.model.get('document_encoder_weights_path', None)
        if self.cfg.model.get('query_encoder_weights_path', None):
            document_encoder.load_state_dict(document_weights_path)

        self.query_encoder = query_encoder
        self.document_encoder = document_encoder

    def __BuildIndex_faiss(self, documents: list[dict]):
        """
        @param dataset: The dataset for which an index containing embeddings should be built.
        """
        texts = []
        for doc in  documents["text"]:
            if len(doc) > 1:
                for passage in doc:
                    texts.append(passage)
            else:
                texts.append(doc)
        index_faiss = faiss.IndexFlatIP(texts.shape[1])
        index_faiss.add(texts)
        return index_faiss

    def CalculateScores(self, query: str):
        query_embedding = self.query_encoder(query)
        D, I = self.index_faiss.search(query_embedding, k=self.cfg.top_k)

        db_ids = [[self.index_id_to_db_id[i] for i in query_top_idxs] for query_top_idxs in I]
        result = [(db_ids[i], D[i]) for i in range(len(db_ids))]

        print(result, type(result))
        return result
        # raise NotImplementedError("Must overwrite")
