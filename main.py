import os
import io
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://18.188.171.77:8000")
st.title("Predicciones – Regresión Lineal")

tab1, tab2 = st.tabs(["Una por una", "Por lote (Excel)"])

with tab1:
    with st.form("single"):
        x1 = st.text_input("Vehicle Type")
        x2 = st.number_input("Registration Year",
                             min_value=0, value=0, step=1)
        x3 = st.text_input("Gearbox")
        x4 = st.number_input("Power", min_value=0, value=0, step=1)
        x5 = st.text_input("Model")
        x6 = st.number_input("Mileage", min_value=0, value=0, step=1)
        x7 = st.number_input("Registration Month",
                             min_value=0, value=0, step=1, max_value=12)
        x8 = st.text_input("Fuel Type")
        x9 = st.text_input("Brand")
        x10 = st.toggle("Not Repaired")
        if st.form_submit_button("Predecir"):
            r = requests.post(f"{API_URL}/predict/",
                              json={
                                  "vehicle_type": x1,
                                  "registration_year": x2,
                                  "gearbox": x3,
                                  "power": x4,
                                  "model": x5,
                                  "mileage": x6,
                                  "registration_month": x7,
                                  "fuel_type": x8,
                                  "brand": x9,
                                  "not_repaired": x10,
            })
            st.metric("Predicción", round(r.json()["price"], 2))
            # st.write(f"Result {r.request.body}")
            # st.write(f"Result {r}")

with tab2:
    file = st.file_uploader("Sube tu Excel", type=["xlsx"])
    if file:
        df = pd.read_excel(file)
        st.dataframe(df.head())
        if st.button("Generar predicciones"):
            r = requests.post(f"{API_URL}/predict_batch",
                              json=df.to_dict(orient="records"))
            df["prediccion"] = r.json()["predictions"]
            st.dataframe(df)
            buf = io.BytesIO()
            df.to_excel(buf, index=False)
            st.download_button("Descargar Excel",
                               buf.getvalue(), "predicciones.xlsx")
