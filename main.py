import json
from pathlib import Path

import faiss
import hydra
import torch
from datasets import concatenate_datasets
from hydra.core.hydra_config import HydraConfig

from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.retrievers.models.encoder import TransformerEncoder
from src.retrievers.tf_idf import TFIDF
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.training.trainer import Trainer


def make_queries(dataset, relevant_ids):
    return [
        Query(
            dataset["question"][index],
            dataset["query_id"][index],
            relevant_ids[dataset["query_id"][index]],
        )
        for index in range(dataset.num_rows)
    ]


def evaluate(name, retriever, queries, top_k):
    relevancies = retrieveQueryAndGetRelevancies(retriever, queries, top_k)
    scores = Evaluate(relevancies, queries)
    print(f"{name}: {scores}")
    return scores


def run_dataset(cfg):
    corpus = Corpus(cfg.dataset.name, f"{cfg.base_path}/retrieval_data")
    device = torch.device(cfg.device)

    training_data = corpus.train
    test_data = corpus.test if corpus.test is not None else corpus.val
    documents = corpus.all_documents

    if cfg.training.train_rows is not None:
        training_data = training_data.select(range(cfg.training.train_rows))

    if cfg.training.test_rows is not None:
        test_data = test_data.select(range(cfg.training.test_rows))

    if cfg.training.train_rows is not None or cfg.training.test_rows is not None:
        documents = concatenate_datasets([training_data, test_data])
    test_queries = make_queries(test_data, corpus.relevant_ids)

    query_encoder = TransformerEncoder(
        n_layers=cfg.model.n_layers,
        n_heads=cfg.model.n_heads,
        embedding_dim=cfg.model.emb_dim,
        feed_forward_dim=cfg.model.feed_forward_dim,
    ).to(device)

    document_encoder = TransformerEncoder(
        n_layers=cfg.model.n_layers,
        n_heads=cfg.model.n_heads,
        embedding_dim=cfg.model.emb_dim,
        feed_forward_dim=cfg.model.feed_forward_dim,
    ).to(device)

    trainer = Trainer()
    query_encoder, document_encoder = trainer.train(
        query_encoder,
        document_encoder,
        training_data,
        cfg.training.batch_size,
        cfg.training.epochs,
        cfg.training.learning_rate,
    )

    dpr = DPR(cfg, documents, query_encoder, document_encoder)
    tf_idf = TFIDF(documents)
    bm25 = BM25(documents)

    results = {
        "TF-IDF": evaluate("TF-IDF", tf_idf, test_queries, cfg.top_k),
        "BM25": evaluate("BM25", bm25, test_queries, cfg.top_k),
        "DPR": evaluate("DPR", dpr, test_queries, cfg.top_k),
    }

    output_directory = Path(HydraConfig.get().runtime.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    torch.save(query_encoder.state_dict(), output_directory / "query_encoder.pt")
    torch.save(document_encoder.state_dict(), output_directory / "document_encoder.pt")
    faiss.write_index(dpr.index_faiss, str(output_directory / "passages.faiss"))

    with open(output_directory / "index_id_to_db_id.json", "w") as file:
        json.dump(dpr.index_id_to_db_id, file)

    with open(output_directory / "results.json", "w") as file:
        json.dump(results, file, indent=2)

    return results


@hydra.main(config_path="config", config_name="retrieval_experiment", version_base=None)
def main(cfg):
    print(f"Running {cfg.dataset.name} on {cfg.device}")
    run_dataset(cfg)


if __name__ == "__main__":
    main()
