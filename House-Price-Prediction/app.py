"""Streamlit interface for historical King County house price estimates."""
from pathlib import Path
import streamlit as st

from housing import DEFAULT_HOME, LABELS, load_or_train, predict_price

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")


@st.cache_resource(show_spinner="Preparing the Linear Regression model...")
def get_model():
    return load_or_train(BASE / "data/housing.csv", BASE / "model")


model, metrics, status = get_model()
zip_codes = sorted(str(z) for z in model.named_steps["preprocess"]
                   .named_transformers_["category"].named_steps["onehot"].categories_[0])

st.title("House Price Prediction")
st.caption("Estimate historical sale prices in King County, Washington, USA.")
st.info("Educational model trained on 2014–2015 sales. Prices are in USD, not current market valuations.")
predict_tab, evaluation_tab = st.tabs(["Predict a price", "Model evaluation"])

with predict_tab:
    input_col, result_col = st.columns([1.45, 1], gap="large")
    with input_col:
        st.subheader("Property details")
        with st.form("house_form"):
            a, b = st.columns(2)
            with a:
                bedrooms = st.number_input("Bedrooms", 1, 15, 3, step=1)
                bathrooms = st.number_input("Bathrooms", 0.25, 8.0, 2.0, step=0.25)
                living = st.number_input("Living area (sq ft)", 100, 15000, 2000, step=50)
                lot = st.number_input("Lot area (sq ft)", 100, 2000000, 6500, step=100)
                floors = st.selectbox("Floors", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=2)
                year = st.number_input("Year built", 1900, 2015, 1990, step=1)
            with b:
                zipcode = st.selectbox("ZIP code", zip_codes, index=zip_codes.index("98115"))
                grade = st.slider("Building grade (1–13)", 1, 13, 8,
                                  help="Overall construction and design quality.")
                condition = st.selectbox("Condition (1–5)", [1,2,3,4,5], index=2)
                view = st.selectbox("View rating (0–4)", [0,1,2,3,4], index=0)
                waterfront = st.radio("Waterfront", ["No", "Yes"], horizontal=True)
            submitted = st.form_submit_button("Predict house price", type="primary")

        inputs = {"bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": living,
                  "sqft_lot": lot, "floors": floors, "waterfront": int(waterfront=="Yes"),
                  "view": view, "condition": condition, "grade": grade,
                  "yr_built": year, "zipcode": zipcode}
        if submitted:
            try:
                st.session_state["result"] = (predict_price(model, inputs), inputs.copy(), "Your estimate")
            except ValueError as error:
                st.error(str(error))

    with result_col:
        if "result" not in st.session_state:
            st.session_state["result"] = (predict_price(model, DEFAULT_HOME), DEFAULT_HOME.copy(), "Example estimate")
        price, chosen, label = st.session_state["result"]
        with st.container(border=True):
            st.subheader(label)
            if price <= 0:
                st.warning("This combination produces a nonpositive Linear Regression estimate. No usable sale price is available for these inputs.")
            else:
                st.metric("Estimated historical sale price (USD)", f"${price:,.0f}")
                st.caption(f"{chosen['bedrooms']} bedrooms · {chosen['bathrooms']:g} bathrooms · "
                           f"{chosen['sqft_living']:,} sq ft · ZIP {chosen['zipcode']}")
            st.divider()
            st.markdown("**How well does the model perform?**")
            c1, c2 = st.columns(2)
            c1.metric("Test R²", f"{metrics['r2']:.3f}")
            c2.metric("Test MAE", f"${metrics['mae']:,.0f}")
            st.caption("MAE is the mean absolute test error, not a guaranteed error bound.")
            st.write(f"Model status: {status}")
        st.caption("This model may produce unreliable results for unusual feature combinations. Do not use it as a real-world appraisal.")

with evaluation_tab:
    st.subheader("Held-out model evaluation")
    c1, c2, c3 = st.columns(3)
    c1.metric("R²", f"{metrics['r2']:.4f}")
    c2.metric("MAE", f"${metrics['mae']:,.2f}")
    c3.metric("RMSE", f"${metrics['rmse']:,.2f}")
    st.write(f"**Training sales:** {metrics['train_rows']:,}   |   **Test sales:** {metrics['test_rows']:,}")
    st.write(f"Baseline MAE: ${metrics['median_baseline_mae']:,.0f}. Nonpositive test estimates: {metrics['nonpositive_test_predictions']}.")
    if status == "Saved model loaded":
        st.image(str(BASE / "outputs/house_price_dashboard.png"), caption="Saved-model evaluation and example prediction")
        st.image(str(BASE / "outputs/housing_eda.png"), caption="Exploratory data analysis")
    else:
        st.caption("The displayed metrics come from the retrained model. Run python train.py to regenerate accompanying charts.")
    st.caption("Data: [King County House Sales](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction), historical sales; see DATA_SOURCE.md.")
