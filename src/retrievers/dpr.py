from src.retrievers.models.encoder import TransformerEncoder
from src.retrievers.base_retriever import Retriever
# temp while encoderes are not coded 
from transformers import (
    DPRQuestionEncoder,
    DPRContextEncoder,
    DPRQuestionEncoderTokenizer,
    DPRContextEncoderTokenizer
)
import faiss
import torch
import numpy as np
from pathlib import Path
import torch.nn.functional as F

class DPR(Retriever):
    def __init__(self, cfg):
        self.cfg = cfg
        self.__load_models()
        self.__BuildIndex()
        # self.__BuildIndex_faiss()
    
    def __load_models(self):
        # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
        # query_encoder = TransformerEncoder(...)
        # document_encoder = TransformerEncoder(...)

        query_encoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
        query_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
        document_encoder = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
        document_tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")

        query_weights_path = self.cfg.model.get('query_encoder_weights_path', None)
        if self.cfg.model.get('query_encoder_weights_path', None):
            query_encoder.load_state_dict(query_weights_path)

        document_weights_path = self.cfg.model.get('document_encoder_weights_path', None)
        if self.cfg.model.get('query_encoder_weights_path', None):
            document_encoder.load_state_dict(document_weights_path)

        self.query_encoder = query_encoder
        self.query_tokenizer = query_tokenizer
        self.query_encoder = query_encoder
        self.document_tokenizer = document_tokenizer

    def __BuildIndex_faiss(self, embeddings):
        """
        @param dataset: The dataset for which an index containing embeddings should be built.
        """
        index_faiss = faiss.IndexFlatIP(embeddings.shape[1])
        index_faiss.add(embeddings)
        return index_faiss

    def build_relevancies(self, queries, I, passage_ids):
        relevancies = []
        for idx, query in enumerate(queries):
            retrieved_ids = passage_ids[I[idx]]
            row = []
            for pid in retrieved_ids:
                row.append(pid in query.relevant_document_ids)
            relevancies.append(row)
        return relevancies

    # def CalculateScores(self, query: str):
    #     query_embedding = self.query_encoder(query)
    #     D, I = self.index_faiss.search(query_embedding, k=self.cfg.top_k)

    #     db_ids = [[self.index_id_to_db_id[i] for i in query_top_idxs] for query_top_idxs in I]
    #     result = [(db_ids[i], D[i]) for i in range(len(db_ids))]

    #     print(result, type(result))
    #     return result
    #     # raise NotImplementedError("Must overwrite")
    
    @torch.inference_mode()
    def text_to_embeddings(self, encoder, tokenizer, text, device, batch_size, path, file_name):
        path.mkdir(parents=True, exist_ok=True)
        file_path = path / file_name
        if file_path.exists():
            return np.load(file_path)
        else:
            if device.type != "cuda":
                raise RuntimeError("embed_texts is GPU-only — use the CPU variant")
            
            max_len = 512 # because of BERT limit
            batch_embeddings = []
            for i in range(0, len(text), batch_size):
                batch = text[i:i + batch_size]
                inputs = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=max_len).to(device)
                encoded_inputs = encoder(**inputs).pooler_output
                encorded_normalized = F.normalize(encoded_inputs.float(), p=2, dim=-1)
                batch_embeddings.append(encorded_normalized.cpu().numpy())
                
            embeddings = np.vstack(batch_embeddings).astype("float32")
            np.save(file_path, embeddings)
            return embeddings
