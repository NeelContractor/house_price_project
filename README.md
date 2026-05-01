# 🏠 House Price Prediction

A machine learning project that predicts residential house sale prices using the Kaggle Ames Housing dataset. Built with a full scikit-learn pipeline and deployed as an interactive Streamlit web app.

---

## 📊 Results

| Metric   | Score   |
| -------- | ------- |
| R² Score | 0.8929  |
| MAE      | $15,274 |
| RMSE     | $21,526 |

---

## 🛠️ Tech Stack

- **Python** — pandas, numpy, matplotlib, seaborn
- **Scikit-learn** — Pipelines, ColumnTransformer, Linear Regression
- **Streamlit** — Interactive web app for predictions

---

## 📁 Project Structure

```
house_price_project/
├── data/
│   ├── train.csv
│   └── test.csv
├── notebook.ipynb        # EDA + modeling walkthrough
├── app.py                # Streamlit web app
├── house_price_model.pkl # Trained model
├── model_columns.json    # Feature column names
├── cat_options.json      # Categorical feature options
└── num_stats.json        # Numerical feature statistics
```

---

## 🚀 Getting Started

**1. Clone the repo**

```bash
git clone https://github.com/your-username/house-price-prediction.git
cd house-price-prediction
```

**2. Install dependencies**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```

**3. Download the dataset**

Get `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) and place them in the `data/` folder.

**4. Run the notebook**

Open `notebook.ipynb` in Jupyter and run all cells to train the model and generate the required `.pkl` and `.json` files.

**5. Launch the web app**

```bash
streamlit run app.py
```

---

## 🔍 Approach

1. **EDA** — Univariate and bivariate analysis, correlation heatmap, outlier detection
2. **Preprocessing** — Median imputation for numerical, most-frequent for categorical, standard scaling, one-hot encoding — all inside a single `Pipeline`
3. **Target Transform** — Log-transformed `SalePrice` to reduce skewness from 1.88 → 0.12
4. **Outlier Removal** — Dropped 2 high-area, low-price anomalies identified visually
5. **Modeling** — Linear Regression via scikit-learn pipeline
6. **Deployment** — Streamlit app with live price prediction

---

## 📌 Dataset

[Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)  
1,460 residential homes in Ames, Iowa with 80 features.
