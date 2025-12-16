import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# -------------------------------
# App Title
# -------------------------------
st.set_page_config(page_title="House Price Predictor", layout="centered")
st.title("🏠 House Price Prediction App")
st.write("A simple ML app using Linear Regression")

# -------------------------------
# Create Dataset (Dummy Data)
# -------------------------------
data = {
    "Area (sqft)": [500, 800, 1000, 1200, 1500, 1800, 2000],
    "Bedrooms": [1, 2, 2, 3, 3, 4, 4],
    "Bathrooms": [1, 1, 2, 2, 3, 3, 4],
    "Price (Lakhs)": [20, 35, 45, 60, 80, 100, 120]
}

df = pd.DataFrame(data)

X = df[["Area (sqft)", "Bedrooms", "Bathrooms"]]
y = df["Price (Lakhs)"]

# -------------------------------
# Train Model
# -------------------------------
model = LinearRegression()
model.fit(X, y)

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("Enter House Details")

area = st.sidebar.slider("Area (sqft)", 300, 3000, 1000)
bedrooms = st.sidebar.selectbox("Bedrooms", [1, 2, 3, 4, 5])
bathrooms = st.sidebar.selectbox("Bathrooms", [1, 2, 3, 4])

# -------------------------------
# Prediction
# -------------------------------
input_data = np.array([[area, bedrooms, bathrooms]])
prediction = model.predict(input_data)

# -------------------------------
# Output
# -------------------------------
st.subheader("📊 Prediction Result")
st.success(f"Estimated House Price: ₹ {prediction[0]:.2f} Lakhs")

# -------------------------------
# Show Training Data
# -------------------------------
with st.expander("📂 View Training Data"):
    st.dataframe(df)

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Scikit-Learn")
