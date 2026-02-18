import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

data = pd.read_csv("dataset.csv")

X = data[['size']]
y = data['price']

model = DecisionTreeRegressor()
model.fit(X, y)

pred = model.predict(X)

print("R2 Score:", r2_score(y, pred))
