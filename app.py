# Install required libraries
!pip install scikit-learn pandas numpy

import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression

# -------------------------
# 1️⃣ Create Sample Dataset
# -------------------------
data = {
    "area": [1000, 1500, 1800, 2400, 3000],
    "bedrooms": [2, 3, 3, 4, 5],
    "age": [10, 5, 8, 2, 1],
    "price": [200000, 300000, 350000, 500000, 650000]
}

df = pd.DataFrame(data)

X = df[["area", "bedrooms", "age"]]
y = df["price"]

# -------------------------
# 2️⃣ Train Model
# -------------------------
model = LinearRegression()
model.fit(X, y)

# Save model using pickle (NO joblib issue)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

# -------------------------
# 3️⃣ Create Streamlit App
# -------------------------
app_code = """
import streamlit as st
import pickle
import numpy as np

st.title("🏠 House Price Prediction")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

area = st.number_input("Enter Area (sq ft)", min_value=0)
bedrooms = st.number_input("Enter Bedrooms", min_value=0)
age = st.number_input("Enter House Age", min_value=0)

if st.button("Predict Price"):
    prediction = model.predict(np.array([[area, bedrooms, age]]))
    st.success(f"Estimated House Price: ${prediction[0]:,.2f}")
"""

with open("app.py", "w") as f:
    f.write(app_code)

# -------------------------
# 4️⃣ Create Requirements File
# -------------------------
requirements = """streamlit
scikit-learn
pandas
numpy
"""

with open("requirements.txt", "w") as f:
    f.write(requirements)

print("✅ model.pkl, app.py, requirements.txt created successfully!")
