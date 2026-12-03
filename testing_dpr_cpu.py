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
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    batch_size = 256
    train_queries_text = [query.getQuery() for query in train_queries]
    # train_queries_id = [query.id for query in train_queries]

    context_encoder = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base").eval()
    context_tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")

    max_len = 512 # because of BERT limit
    embeddings_dir = Path(cfg.base_path) / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    query_cache = embeddings_dir / "train_queries.npy"
    passage_cache = embeddings_dir / "passages.npy"

    if query_cache.exists():
        print(f"Loading cached query embeddings from {query_cache}")
        train_queries_embeddings = np.load(query_cache)
    else:
        question_encoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base").eval()
        question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")

        batch_embeddings = []
        for i in range(0, len(train_queries_text), batch_size):
            batch = train_queries_text[i:i + batch_size]
            inputs = question_tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=max_len)
            batch_embeddings.append(question_encoder(**inputs).pooler_output.detach().cpu().numpy())
        train_queries_embeddings = np.vstack(batch_embeddings).astype("float32")
        np.save(query_cache, train_queries_embeddings)

    print(f"query_embedding: complete. Shape is {train_queries_embeddings.shape}")
    documents=corpus.all_documents

    passage_text = [passage for doc in documents["text"] for passage in doc]

    if passage_cache.exists():
        print(f"Loading cached passage embeddings from {passage_cache}")
        passage_embeddings = np.load(passage_cache)
    else:
        context_encoder = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base").eval()
        context_tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")

        batch_embeddings = []
        for i in range(0, len(passage_text), batch_size):
            batch = passage_text[i:i + batch_size]
            inputs = context_tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=max_len)
            batch_embeddings.append(context_encoder(**inputs).pooler_output.detach().cpu().numpy())
        passage_embeddings = np.vstack(batch_embeddings).astype("float32")
        np.save(passage_cache, passage_embeddings)

    print(f"passage_embeddings: complete. Shape is {passage_embeddings.shape}")

    index = faiss.IndexFlatIP(passage_embeddings.shape[1])
    index.add(passage_embeddings)

    D, I = index.search(train_queries_embeddings, k=cfg.top_k)
    doc_ids = np.asarray(documents["documents_id"])

    relevant = [q.isDocumentRelevant(doc_ids[I[i]]) for i, q in enumerate(train_queries)]
    
    # print(f"Most relevant passage: {passage_text[I[0][0]]}")

    train_scores = Evaluate(relevant, train_queries)
    print(f'Train results: {train_scores}')


#     # val_scores = Evaluate(texts[I[0][0]], val_queries)
#     # test_scores = Evaluate(texts[I[0][0]], test_queries)


#     # print(f'Val results: {val_scores}')
#     # print(f'Test results: {test_scores}')


if __name__ == '__main__':
    main()