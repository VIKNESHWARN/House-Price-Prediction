# House Price Prediction | Linear Regression

![House price evaluation dashboard](outputs/house_price_dashboard.png)

End-to-end machine learning application for predicting a historical residential sale price from property features. This Week 4 AI/ML internship project includes data cleaning, exploratory data analysis, Linear Regression, model persistence, a Streamlit prediction interface, and a Google Colab notebook.

## Results

The model uses 11 features and is evaluated on a group-separated held-out test set. Results below were generated with Scikit-learn 1.7.0.

| Metric | Result |
|---|---:|
| Original sale records | 21,613 |
| Cleaned sale records | 21,596 |
| Training sales | 17,278 |
| Test sales | 4,318 |
| R² | 0.7964 |
| Mean absolute error (MAE) | $98,787.31 |
| Root mean squared error (RMSE) | $165,089.09 |
| Median-price baseline MAE | $221,863.79 |

**R²** measures how much of the observed variation in test prices is explained relative to the mean-price benchmark. It is not classification accuracy. The strongest permutation-importance features were living area, ZIP code and building grade. Feature importance indicates predictive usefulness, not causation.

The sample home (3 bedrooms, 2 baths, 2,000 sq ft living area, ZIP 98115, and the remaining default features) receives an estimated historical price of **$638,178**. See the complete default inputs in housing.py.

## Architecture

1. **Load:** Read real historical sale records with Pandas.
2. **Clean:** Handle invalid values, nonfinite values, duplicates, invalid dates/target, and missing feature values. Remove 17 records that violate the documented property bounds.
3. **Explore:** Generate descriptive statistics, correlations and price/area plots.
4. **Split:** Use GroupShuffleSplit to prevent repeated sales for the same property ID from appearing in both training and testing partitions.
5. **Preprocess:** Fit median imputation and standard scaling on numerical training features; use most-frequent imputation and one-hot encoding for ZIP code.
6. **Train:** Fit Scikit-learn LinearRegression. No product sale price is used as an input.
7. **Evaluate:** Calculate R², MAE and RMSE on unseen sales; compare to a training-median baseline. Use permutation importance on held-out features.
8. **Persist:** Save the trained pipeline with Joblib and a separate JSON metadata file.
9. **Predict:** Load the saved model (or rebuild when its runtime versions differ) and serve the prediction in Streamlit.

## Dataset

King County House Sales, Washington, USA, May 2014–May 2015. The price field is an actual sale price in USD. The public-domain (CC0) dataset was retrieved from a public CSV mirror of the Kaggle data. See [DATA_SOURCE.md](DATA_SOURCE.md) for the source and license record.

Inputs:

| Feature | Meaning |
|---|---|
| Bedrooms, bathrooms | Number of bedrooms and bathrooms |
| Living area | Finished living space in square feet |
| Lot area | Land size in square feet |
| Floors | Number of floors (half levels allowed) |
| Waterfront | Yes/No |
| View | Rating 0–4 |
| Condition | Rating 1–5 |
| Building grade | Construction/design quality, 1–13 |
| Year built | Original construction year |
| ZIP code | King County postal code represented in training data |

## Project files

```text
House-Price-Prediction/
├── app.py                       # Streamlit interface
├── train.py                     # Training/evaluation entrypoint
├── housing.py                   # Data cleaning, model and chart functions
├── House_Price_Prediction.ipynb # Colab/Jupyter notebook
├── requirements.txt
├── README.md
├── DATA_SOURCE.md
├── LINKEDIN_DRAFT.md
├── .streamlit/config.toml       # Optional Streamlit theme
├── data/housing.csv
├── model/
│   ├── house_price_model.joblib
│   └── model_metadata.json
├── outputs/
│   ├── house_price_dashboard.png
│   ├── housing_eda.png
│   ├── metrics.json
│   ├── evaluation_report.txt
│   ├── test_predictions.csv
│   ├── feature_importance.csv
│   ├── data_summary.csv
│   └── price_correlations.csv
└── tests/test_housing.py
```

## Run locally in VS Code (Python 3.10 or newer)

Extract the ZIP and open the inner project folder in VS Code. Run:

```powershell
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

The last command starts a local server; open the URL printed in the terminal (usually http://localhost:8501). Enter the property features and press **Predict house price**.

**Unlike Week 3, do not run `python app.py` directly.** Streamlit needs the streamlit run command.

The package pins Scikit-learn 1.7.0 for compatibility with Python 3.10. Package installers select compatible dependency versions. The bundled model was trained locally with Scikit-learn 1.7.0, NumPy 2.3.5 and Pandas 2.2.3. If the saved model versions or dataset hash differ from the running environment, the app trains a compatible model in memory rather than unpickling an incompatible model. Running train.py saves a new compatible model, outputs and metadata. Only load the trusted model generated by this project.

## Run in Google Colab

1. Open https://colab.research.google.com/ and choose **File → Upload notebook**.
2. Upload House_Price_Prediction.ipynb.
3. Upload the original House-Price-Prediction.zip to the Colab session root (/content) using the Files sidebar.
4. Select **Runtime → Run all**. The notebook extracts the dataset, executes the complete training pipeline, and shows charts and an example.
5. Edit the property dictionary near the end to make a new prediction.

The notebook trains with the libraries installed in that runtime. Minor differences are possible between versions. If a package is missing, install it in a separate Colab cell: `%pip install pandas numpy scikit-learn matplotlib joblib`. Streamlit UI is intended for local use or Community Cloud rather than Colab's notebook front end.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository named House-Price-Prediction.
2. Upload the extracted project contents, preserving the data, model and outputs folders. The repository root must contain app.py and requirements.txt.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app** and the existing app option.
5. Enter your repository, branch (usually main), and main file path **app.py**.
6. Select Python 3.11 or 3.12 in Advanced settings if required. Deploy and wait for the app URL.
7. Test the live form and include the public Streamlit URL in your GitHub and LinkedIn submission if desired.

Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

No public deployment has been performed; the account owner must connect GitHub and deploy the project.

## Evaluation and limitations

The grouped held-out test set has no repeated property IDs across train/test. All 4,318 test records, including high-priced outliers and 11 nonpositive predictions, are included in the metrics. The actual/predicted chart zooms to the 99th-percentile range and excludes negative predictions only for visibility; the chart labels this restriction. A nonpositive user prediction triggers a warning rather than presenting a meaningful sale price.

This simple additive linear model has substantial errors, especially for unusual homes. The data is local and historical, not a current valuation tool or an Indian housing-price model. Do not use the estimate as a property appraisal, investment decision, or guaranteed sale price.

Validation: the Python training workflow, model save/load, automatic version-mismatch fallback, data validation, and Streamlit form interaction were tested locally. The Colab computational workflow was executed in a local simulation of ZIP extraction. Community Cloud deployment remains untested.

This implementation was prepared with AI assistance for later study. No tutorial project code was copied. Review and run the project yourself and follow your internship's AI-assistance and submission rules.
