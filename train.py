import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression


df= pd.read_csv("C:/Users/ADITYA/OneDrive/Desktop/GCD/ML_Ops/data.csv")

x= df[['hours']]
y= df['marks']

model= LinearRegression()

model.fit(x,y)

joblib.dump(model,"model.pkl")

print("Model Trained Successfully..!")