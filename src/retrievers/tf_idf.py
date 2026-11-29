from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix
from collections import Counter, defaultdict
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import re

class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """
        text_only = re.sub(r'[^a-zA-Z0-9\s]', '', text) # removes everything that is not a letter or a number
        words = text_only.split() # splits based on spaces
        
        filtered_words = [word for word in words if word.lower() not in ENGLISH_STOP_WORDS]
        return filtered_words
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        query_processed = self.PreprocessText(query)
        unique_words = set(lst for lst in query_processed)
        return list(unique_words)
        # raise NotImplementedError()

    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        doc_processed = self.PreprocessText(document.GetText())
        unique = set(doc_processed)

        return list(unique)
        # raise NotImplementedError()
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        # Use map function for more efficient processing
        processed_texts = map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts)
        return corpus_vocabulary

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """
        DF = defaultdict(int)
        # for term in self.corpus_vocabulary:
        #     for doc in self.index.GetDocuments():
        #         doc_terms = self.GetDocumentVocabulary(doc)
        #         if term in doc_terms:
        #             DF[term] += 1

        for doc in self.index.GetDocuments():
            doc_terms = self.GetDocumentVocabulary(doc)

            for term in doc_terms:
                DF[term] += 1
        print("Done with DF")
        return DF
        return DF
        # raise NotImplementedError()
       
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        n_documents = len(self.index.GetDocuments())
        DF = self.GetDocumentFrequencies()
        IDF = dict()
        for term in DF:
            IDF[term] = np.log(n_documents / float(DF[term]))
        return IDF
        # raise NotImplementedError()
    
    
    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        processed_text = self.PreprocessText(document.GetText())
        counted = Counter(processed_text)
        # raise NotImplementedError()
        return counted

    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        # TODO: Add tf-idf code
        IDF = self.GetInverseDocumentFrequencies()

        for i in range(n_documents):
            doc = self.index.GetDocuments()[i]
            term_counts = self.GetDocumentTermCounts(doc)
            if term_counts == Counter():
                continue
            f_max = max(term_counts.values())
            for term, count in term_counts.items():
                term_idx = self.term_to_index[term]
                tf = count/f_max
                # TF[term_idx][i] = term_counts[term_idx]/f_max

                tfidf_matrix[i, term_idx] = tf* IDF[term]
        
        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        processed_queries = []
        for query in queries:
            processed_queries.append(query)
    
        for idx_query, query in enumerate(processed_queries):
            query_terms = self.GetQueryVocabulary(query)
            for idx, term in enumerate(self.corpus_vocabulary):
                if term in query_terms:
                    # Each query only counts once for the terms (is this correct?)
                    query_vector[idx_query, idx] += 1
                
        return query_vector.tocsr()

    #@time_func
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores


if __name__ == "__main__":
    TFIDF([{'text': ["score", "what what is this", "this is a boring teacher"],
                                  'document_id': [0,1,2]}])
    