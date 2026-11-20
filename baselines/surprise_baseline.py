import pandas as pd
from scipy.sparse import csr_matrix

class SurpriseCFBaseline:
    """Wrapper for scikit-surprise benchmark baseline."""
    
    def __init__(self, k_neighbors: int = 20):
        self.k_neighbors = k_neighbors
        
    def fit_and_evaluate(self, R_train: csr_matrix, R_test: csr_matrix):
        try:
            from surprise import Dataset, Reader, KNNBasic, accuracy
            
            # Convert train CSR to DataFrame
            coo_train = R_train.tocoo()
            df_train = pd.DataFrame({
                'user': coo_train.row,
                'item': coo_train.col,
                'rating': coo_train.data
            })
            
            coo_test = R_test.tocoo()
            df_test = pd.DataFrame({
                'user': coo_test.row,
                'item': coo_test.col,
                'rating': coo_test.data
            })
            
            reader = Reader(rating_scale=(1, 5))
            trainset = Dataset.load_from_df(df_train[['user', 'item', 'rating']], reader).build_full_trainset()
            testset = list(zip(df_test['user'], df_test['item'], df_test['rating']))
            
            sim_options = {'name': 'cosine', 'user_based': False}
            algo = KNNBasic(k=self.k_neighbors, sim_options=sim_options, verbose=False)
            algo.fit(trainset)
            
            predictions = algo.test(testset)
            rmse_score = accuracy.rmse(predictions, verbose=False)
            mae_score = accuracy.mae(predictions, verbose=False)
            
            return rmse_score, mae_score
        except ImportError:
            print("scikit-surprise library not installed. Skipping Surprise baseline.")
            return None, None
