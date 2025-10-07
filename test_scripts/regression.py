
### regression.py
from sklearn.linear_model import LinearRegression

def run_linear_regression(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model, model.coef_, model.intercept_
