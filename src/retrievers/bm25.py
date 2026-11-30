from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document
import numpy as np
from collections import Counter

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        if type(self) == BM25:
            self.bm25_matrix = self.GetDocumentsBM25Vectors(self.k1,self.b)
    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())
    
    # TODO: Add methods for computing self.bm25_matrix

    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        n_documents = len(self.index.GetDocuments())
        DF = self.GetDocumentFrequencies()
        IDF = dict()
        for term in DF:
            IDF[term] = np.log((n_documents+1) / (float(DF[term])+0.5))
        return IDF
        # raise NotImplementedError()

    def GetDocumentsBM25Vectors(self, k1, b):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        BM_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)
        D_lengths, D_avg = self.GetDocumentLengths()


        # TODO: Add tf-idf code
        IDF = self.GetInverseDocumentFrequencies()

        for i in range(n_documents):
            doc = self.index.GetDocuments()[i]
            term_counts = self.GetDocumentTermCounts(doc)
            if term_counts == Counter():
                continue
            for term, count in term_counts.items():
                term_idx = self.term_to_index[term]
                tf = (count*(k1+1))/(count+k1*(1-b+b*D_lengths[doc]/D_avg))
                BM_matrix[i,term_idx] = tf* IDF[term]

        
        return BM_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores