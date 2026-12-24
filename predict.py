import joblib
import pandas as pd


model= joblib.load("model.pkl")

new_data= pd.DataFrame({
    "hours":[9]
})

Result =model.predict(new_data)

print("Predicted Marks",Result[0])