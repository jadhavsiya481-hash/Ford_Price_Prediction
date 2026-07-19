# Q1. Setup and Libraries

import streamlit as st
import pandas as pd
import joblib


# Q2. Loading Model

model = joblib.load("LR_model.pkl")
scaler = joblib.load("scaler.pkl")
encoded_columns = joblib.load("columns.pkl")


# Q3. Page Configuration

st.set_page_config(
    page_title="Ford Car Price Predictor",
    layout="centered"
)


# Q4. Title and Description

st.title("Ford Car Price Predictor")

st.write(
    "Enter the car details below to predict its selling price."
)


# Q5. Numerical Input Fields

year = st.number_input(
    "Manufacturing Year",
    min_value=1990,
    max_value=2025,
    value=2019
)
mileage = st.number_input(
    "Mileage",
    min_value=0,
    value=28029
)
tax = st.number_input(
    "Road Tax",
    min_value=0,
    value=160
)
mpg = st.number_input(
    "MPG",
    min_value=0.0,
    value=49.84
)
engineSize = st.number_input(
    "Engine Size",
    min_value=0.8,
    value=1.57
)


# Q6. Categorical Inputs

transmission = st.selectbox(
    "Transmission",
    ["Automatic", "Manual", "Semi-Auto"]
)

fuelType = st.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
)


# Q7. Car Model and Button

car_model = st.text_input(
    "Car Model",
    value="Fiesta"
)

predict = st.button("Predict Price")


# Q8. DataFrame & Encoding

if predict:

    input_df = pd.DataFrame({

        "model":[car_model],
        "year":[year],
        "transmission":[transmission],
        "mileage":[mileage],
        "fuelType":[fuelType],
        "tax":[tax],
        "mpg":[mpg],
        "engineSize":[engineSize]

    })

    input_df = pd.get_dummies(input_df)

    input_df = input_df.reindex(
        columns=encoded_columns,
        fill_value=0
    )


    # Q9. Scaling and Prediction

    numerical_columns = [
        "year",
        "mileage",
        "tax",
        "mpg",
        "engineSize"
    ]

    input_df[numerical_columns] = scaler.transform(
        input_df[numerical_columns]
    )

    prediction = model.predict(input_df)

    st.success(
        f"Estimated Car Price: £ {prediction[0]:,.2f}"
    )