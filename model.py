import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle as pkl

housing = fetch_california_housing()
dataset = pd.DataFrame(housing.data, columns=housing.feature_names)
dataset['Price'] = housing.target  
#print(dataset.columns)

X = dataset.drop('Price',axis=1) 
y = dataset['Price']  

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

regression = LinearRegression()
regression.fit(X_train, y_train)

reg_pred = regression.predict(X_test)
score = r2_score(y_test, reg_pred)
print(f"the score is {score}")

pkl.dump(scaler, open('scaler.pkl', 'wb'))
pkl.dump(regression, open('regmodel.pkl', 'wb'))