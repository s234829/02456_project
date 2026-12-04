import hydra
import json
from pathlib import Path
from hydra.core.hydra_config import HydraConfig
from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from src.retrievers.bm25 import BM25

@hydra.main(config_path='config', config_name='bm25_experiment', version_base=None)
def main(cfg):
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    evaluation_data = corpus.test if corpus.test is not None else corpus.val

    queries = [
        Query(
            evaluation_data['question'][index],
            evaluation_data['query_id'][index],
            corpus.relevant_ids[evaluation_data['query_id'][index]],
        )
        for index in range(evaluation_data.num_rows)
    ]

    bm25 = BM25(
        documents=corpus.all_documents,
        k1=cfg.bm25.k1,
        b=cfg.bm25.b,
    )

    relevancies = retrieveQueryAndGetRelevancies(bm25, queries, k=cfg.top_k)
    results = Evaluate(relevancies, queries)

    print(f'BM25 {cfg.dataset.name}: {results}')

    output_directory = Path(HydraConfig.get().runtime.output_dir)
    with open(output_directory / 'results.json', 'w') as file:
        json.dump(results, file, indent=2)

if __name__ == '__main__':
    main()
