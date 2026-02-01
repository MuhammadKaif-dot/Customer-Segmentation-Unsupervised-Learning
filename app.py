import streamlit as st
import pandas as pd
import numpy as np
import joblib

kmeans = joblib.load("KMeans_model.pkl")
scalar = joblib.load("scalar.pkl")

st.title("Customer Segmentation App")
st.write("Enter Customer Deatils to Predict the Segment")

age = st.number_input("Age",min_value=18 , max_value=100,value=35)
income = st.number_input("Income",min_value=0,max_value=200000,value=50000)
total_spending = st.number_input("Total Spending (sum of purchases)",min_value=0,max_value=5000,value=1000)
num_web_purchases = st.number_input("Number of Web Purchases", min_value=0,max_value=100,value=10)
num_store_purchases = st.number_input("Number of Store Purchases",min_value=0,max_value=100,value=10)
num_web_visits = st.number_input("Number of Web Visit per Month",min_value=0,max_value=50,value=3)
recency = st.number_input("Recency (Day Since Last Purchase)",min_value=0,max_value=365,value=30)

input_data = pd.DataFrame({
    "Age" : [age],
    'Income' : [income],
    "Total_Spending" : [total_spending],
    'Recency' : [recency],
    'NumWebPurchases' : [num_web_purchases],
    'NumStorePurchases' : [num_store_purchases],
    'NumWebVisitsMonth' : [num_web_visits],
})
input_scaled = scalar.transform(input_data)


cluster_info = {
    0: "Young, low-income customers who shop occasionally but bought something recently.",
    1: "Middle-aged, low spending customers who haven’t shopped recently, may need reminders.",
    2: "High-income, big spenders who buy often, mostly in-store, less online.",
    3: "Older, active customers who spend a lot and buy both online and in-store frequently."
}
if st.button("Predict Segment"):
    cluster = kmeans.predict(input_scaled)[0]
    st.success(f"Predicted Segment : Cluster {cluster}")
    st.info(cluster_info[cluster])
