import numpy as np
from sklearn.linear_model import SGDRegressor
import warnings
warnings.filterwarnings('ignore')

class NaiveForecaster:
    def fit(self, X, y): pass
    def predict(self, X):
        p = X.cpu().numpy()[:, -1, :]
        s = p.sum(axis=1, keepdims=True)
        return np.where(s > 0, p / s, 1.0 / p.shape[1])

class SMAForecaster:
    def __init__(self, window=8):
        self.window = window
    def fit(self, X, y): pass
    def predict(self, X):
        p = np.mean(X.cpu().numpy()[:, -self.window:, :], axis=1)
        s = p.sum(axis=1, keepdims=True)
        return np.where(s > 0, p / s, 1.0 / p.shape[1])
    

class RegressionForecaster:
    def __init__(self):
        self.models = []
    def fit(self, X, y):
        X_np = X.cpu().numpy()
        y_np = y.cpu().numpy()
        num_genres = y_np.shape[1]
        self.models = []
        
        # Сплющиваем 3D тензор (samples, seq_len, genres) в 2D (samples, seq_len*genres)
        X_flat = X_np.reshape(X_np.shape[0], -1) 
        
        for k in range(num_genres):
            # Используем SGDRegressor (обучается итеративно, не ест память)
            model = SGDRegressor(max_iter=1000, tol=1e-3, random_state=42)
            model.fit(X_flat, y_np[:, k])
            self.models.append(model)
            
    def predict(self, X):
        X_np = X.cpu().numpy()
        X_flat = X_np.reshape(X_np.shape[0], -1)
        preds = [model.predict(X_flat) for model in self.models]
        return np.column_stack(preds)