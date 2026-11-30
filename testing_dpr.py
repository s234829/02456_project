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


    question_encoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
    context_encoder = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
    question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
    context_tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")

    max_len = 512 # because of BERT limit

    train_queries_embeddings = []
    train_queries_id = []
    for query in test_queries:
        train_queries_text = query.getQuery()
        train_queries_id.append(query.id)
        inputs = question_tokenizer(train_queries_text, return_tensors="pt", truncation=True, max_length=max_len)
        query_embedding = question_encoder(**inputs).pooler_output.detach().numpy()
        train_queries_embeddings.append(query_embedding)

    print("query_embedding: complete")
    documents=corpus.all_documents

    passage_text = []
    passage_embeddings = []
    for idx, doc in  enumerate(documents["text"]):
        if idx == 10:
            break
        for passage in doc:
            passage_text.append(passage)
            inputs = context_tokenizer(passage, return_tensors="pt", truncation=True, max_length=max_len) 
            embedding = context_encoder(**inputs).pooler_output.detach().numpy() 
            # print("Query embedding shape:", query_embedding.shape)  # Expected: (1, 768)
            passage_embeddings.append(embedding)

    passage_embeddings = torch.tensor(passage_embeddings).squeeze().numpy()  
    print("Passage tensor shape after squeeze:", passage_embeddings.shape)
    index = faiss.IndexFlatIP(passage_embeddings.shape[1])
    index.add(passage_embeddings)

    relevancies = []
    query_relevancies = []
    for query_embeded, id in zip(query_embedding, train_queries_id):
        query = train_queries[int(id)]
        D, I = index.search(query_embeded, k=cfg.top_k)
        doc_id = documents["documents_id"]
        print(doc_id)

        if query.isDocumentRelevant(documents["documents_id"][I]):
            query_relevancies.append(True)
        else:
            query_relevancies.append(False)
        relevancies.append(query_relevancies)

    # print(f"Most relevant passage: {passage_text[I[0][0]]}")

    train_scores = Evaluate(passage_text[I[0][0]], test_queries)
    # val_scores = Evaluate(texts[I[0][0]], val_queries)
    # test_scores = Evaluate(texts[I[0][0]], test_queries)

    print(f'Train results: {train_scores}')
    # print(f'Val results: {val_scores}')
    # print(f'Test results: {test_scores}')


if __name__ == '__main__':
    main()