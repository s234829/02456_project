from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    tp = sum(relevancies)
    fn = query.getNumberOfRelevantDocuments() - tp
    return tp / (fn + tp)

def calculatePrecision(relevancies: list[bool], query: Query):
    tp = sum(relevancies)
    fp = len(relevancies) - tp
    return tp / (tp + fp)

def calculateMRR(relevancies: list[bool]):
    # Find rank of first relevant result
    if True in relevancies:
        rank = relevancies.index(True) + 1
        return 1/rank
    else:
        return 0

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None,
              'precision': None,
              'MRR': None}
    n_queries = len(queries)
    total_recall = 0
    total_precision = 0
    total_MRR = 0
    
    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i], queries[i]) 
        total_MRR += calculateMRR(relevancies[i])

    scores['recall'] = total_recall / n_queries
    scores['precision'] = total_precision / n_queries
    scores['MRR'] = total_MRR / n_queries
    return scores
