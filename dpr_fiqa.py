from transformers import (
    DPRQuestionEncoder,
    DPRContextEncoder,
    DPRQuestionEncoderTokenizer,
    DPRContextEncoderTokenizer
)
import torch
import faiss
import hydra
from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from src.retrievers.dpr import DPR
import numpy as np
from pathlib import Path
import torch.nn.functional as F

@torch.inference_mode()
def text_to_embeddings(encoder, tokenizer, text, device, batch_size, path, file_name):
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

def build_relevancies(queries, I, passage_ids):
    relevancies = []
    for idx, query in enumerate(queries):
        retrieved_ids = passage_ids[I[idx]]
        row = []
        for pid in retrieved_ids:
            row.append(pid in query.relevant_document_ids)
        relevancies.append(row)
    return relevancies


@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    ### Prepare queries
    train_queries = [Query(corpus.train['question'][idx], 
                           id=corpus.train['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           ) 
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx], 
                         id=corpus.val['query_id'][idx], 
                         relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                           ) 
                        for idx in range(corpus.val.num_rows)
                    ]
    
    test_queries =  [Query(corpus.test['question'][idx], 
                           id=corpus.test['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                           ) 
                        for idx in range(corpus.test.num_rows)
                    ]
    # print(train_queries[0].getQuery())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    batch_size = 128

    question_encoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base").to(device).eval()
    question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
    context_encoder = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base").to(device).eval()
    context_tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")

    train_queries_text = [query.getQuery() for query in train_queries]
    val_queries_text = [query.getQuery() for query in val_queries]
    test_queries_text = [query.getQuery() for query in test_queries]

    documents=corpus.all_documents

    passage_text = [passage for doc in documents["text"] for passage in doc]
    passage_ids = np.array([pid for doc_ids in documents["document_id"] for pid in doc_ids])
    # breakpoint()
    embeddings_dir = Path(cfg.base_path) / "embeddings_gpu"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    train_file_name = "train_queries.npy"
    val_file_name = "val_queries.npy"
    test_file_name = "test_queries.npy"

    passage_file_name = "passages.npy"

    # encoder, tokenizer, text, device, batch_size, path, file_name
    train_queries_embeddings = text_to_embeddings(question_encoder, question_tokenizer, train_queries_text, device, batch_size, embeddings_dir, train_file_name)
    print(f"train_query_embedding: complete. Shape is {train_queries_embeddings.shape}")

    val_queries_embeddings = text_to_embeddings(question_encoder, question_tokenizer, val_queries_text, device, batch_size, embeddings_dir, val_file_name)
    print(f"val_query_embedding: complete. Shape is {val_queries_embeddings.shape}")

    test_queries_embeddings = text_to_embeddings(question_encoder, question_tokenizer, test_queries_text, device, batch_size, embeddings_dir, test_file_name)
    print(f"test_query_embedding: complete. Shape is {test_queries_embeddings.shape}")

    del question_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    
    passage_embeddings = text_to_embeddings(context_encoder, context_tokenizer, passage_text, device, batch_size, embeddings_dir, passage_file_name)
    print(f"passage_embeddings: complete. Shape is {passage_embeddings.shape}")

    # breakpoint()

    index = faiss.IndexFlatIP(passage_embeddings.shape[1])
    index.add(passage_embeddings)

    # ---- Train ----
    D, I = index.search(train_queries_embeddings, k=cfg.top_k)
    train_relevancies = build_relevancies(train_queries, I, passage_ids)
    train_scores = Evaluate(train_relevancies, train_queries)
    print(f'Train results: {train_scores}')

    # ---- Val ----
    D, I = index.search(val_queries_embeddings, k=cfg.top_k)
    val_relevancies = build_relevancies(val_queries, I, passage_ids)
    val_scores = Evaluate(val_relevancies, val_queries)
    print(f'Val results: {val_scores}')

    # ---- Test ----
    D, I = index.search(test_queries_embeddings, k=cfg.top_k)
    test_relevancies = build_relevancies(test_queries, I, passage_ids)
    test_scores = Evaluate(test_relevancies, test_queries)
    print(f'Test results: {test_scores}')


if __name__ == '__main__':
    main()