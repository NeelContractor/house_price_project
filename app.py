import streamlit as st
import pickle
import json
import numpy as np
import pandas as pd

# --- Load model and metadata ---
with open('house_price_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model_columns.json', 'r') as f:
    cols = json.load(f)

with open('cat_options.json', 'r') as f:
    cat_options = json.load(f)

with open('num_stats.json', 'r') as f:
    num_stats = json.load(f)

# --- Page config ---
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 House Price Predictor")
st.markdown("Predict the sale price of a house based on its features.")
st.divider()

# --- Input form: show only the most important features ---
st.subheader("Enter House Details")

col1, col2, col3 = st.columns(3)

with col1:
    OverallQual = st.slider("Overall Quality (1-10)", 1, 10, 6)
    GrLivArea = st.number_input("Above Ground Living Area (sqft)", 
                                 min_value=300, max_value=6000, value=1500)
    YearBuilt = st.number_input("Year Built", 
                                 min_value=1872, max_value=2010, value=1990)

with col2:
    GarageCars = st.selectbox("Garage Size (cars)", [0, 1, 2, 3, 4], index=2)
    TotalBsmtSF = st.number_input("Total Basement Area (sqft)", 
                                   min_value=0, max_value=6000, value=900)
    FullBath = st.selectbox("Full Bathrooms", [0, 1, 2, 3], index=1)

with col3:
    Neighborhood = st.selectbox("Neighborhood", sorted(cat_options.get('Neighborhood', ['NAmes'])))
    HouseStyle = st.selectbox("House Style", sorted(cat_options.get('HouseStyle', ['1Story'])))
    KitchenQual = st.selectbox("Kitchen Quality", 
                                sorted(cat_options.get('KitchenQual', ['TA', 'Gd', 'Ex', 'Fa'])))

st.divider()

# --- Predict button ---
if st.button("🔮 Predict Price", use_container_width=True, type="primary"):

    # Build a full row with median values for all columns
    input_data = {}

    for col in cols['num_cols']:
        input_data[col] = num_stats[col]['median']

    for col in cols['cat_cols']:
        input_data[col] = cat_options[col][0] if cat_options[col] else 'None'

    # Override with user inputs
    input_data['OverallQual'] = OverallQual
    input_data['GrLivArea'] = GrLivArea
    input_data['YearBuilt'] = YearBuilt
    input_data['GarageCars'] = GarageCars
    input_data['TotalBsmtSF'] = TotalBsmtSF
    input_data['FullBath'] = FullBath
    input_data['Neighborhood'] = Neighborhood
    input_data['HouseStyle'] = HouseStyle
    input_data['KitchenQual'] = KitchenQual

    input_df = pd.DataFrame([input_data])

    # Predict
    log_price = model.predict(input_df)[0]
    price = np.expm1(log_price)

    # Display result
    st.success(f"### 💰 Estimated Sale Price: **${price:,.0f}**")

    low, high = price * 0.90, price * 1.10
    st.info(f"📊 Confidence Range: **${low:,.0f}** – **${high:,.0f}**")

    # Show feature summary
    st.subheader("What's Driving This Price?")
    summary_df = pd.DataFrame({
        'Feature': ['Overall Quality', 'Living Area', 'Year Built', 
                    'Garage Size', 'Basement Area', 'Full Baths'],
        'Your Input': [f"{OverallQual}/10", f"{GrLivArea} sqft", str(YearBuilt),
                       f"{GarageCars} cars", f"{TotalBsmtSF} sqft", str(FullBath)]
    })
    st.table(summary_df)