"""KNN Regression module. Scaling stops large-valued features dominating distance."""
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def build_knn(k):
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))
