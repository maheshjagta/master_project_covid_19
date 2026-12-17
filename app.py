import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

st.set_page_config(page_title="COVID-19 Risk Prediction", page_icon="🦠", layout="wide")

RANDOM_STATE = 42
FEATURES = ["Cases", "Deaths", "Recovered", "Vaccine"]
REQUIRED_COLUMNS = ["Date", "Country", *FEATURES, "Risk"]

st.title("🦠 COVID-19 Risk Prediction")
st.caption("Machine Learning project | Logistic Regression, Decision Tree, Random Forest & Gradient Boosting")

st.sidebar.header("Upload dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload your cleaned COVID-19 CSV file", type=["csv"]
)

st.info(
    "Upload a CSV containing Date, Country, Cases, Deaths, Recovered, Vaccine and Risk columns. "
    "The Risk column should contain Yes/No values."
)

if uploaded_file is None:
    st.warning("Please upload your COVID-19 cleaned CSV file from the sidebar to start.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
if missing_columns:
    st.error("Missing required columns: " + ", ".join(missing_columns))
    st.write("Columns found in your file:", list(df.columns))
    st.stop()

df = df.copy()
for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["Risk"] = df["Risk"].astype(str).str.strip().str.lower().map(
    {"yes": 1, "no": 0}
)
df = df.dropna(subset=FEATURES + ["Risk"])
df = df[(df[FEATURES] >= 0).all(axis=1)]
df["Risk"] = df["Risk"].astype(int)

if df.empty:
    st.error("No usable rows remain after cleaning. Check missing values and Risk labels.")
    st.stop()

class_counts = df["Risk"].value_counts()
if len(class_counts) != 2 or class_counts.min() < 5:
    st.error("The dataset needs at least 5 rows in each Risk class (Yes and No) for 5-fold validation.")
    st.stop()

X = df[FEATURES]
y = df["Risk"]

st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Usable records", f"{len(df):,}")
c2.metric("No Risk records", f"{int((y == 0).sum()):,}")
c3.metric("Risk records", f"{int((y == 1).sum()):,}")
with st.expander("Preview cleaned dataset"):
    st.dataframe(df.head(20), use_container_width=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=40, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=3, random_state=RANDOM_STATE
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=80, max_depth=1, random_state=RANDOM_STATE
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []
fitted_models = {}

with st.spinner("Training and comparing machine learning models..."):
    for name, model in models.items():
        model.fit(X_train, y_train)
        test_acc = accuracy_score(y_test, model.predict(X_test))
        cv_acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
        results.append((name, test_acc, cv_acc))
        fitted_models[name] = model

res_df = pd.DataFrame(
    results, columns=["Model", "Test Accuracy", "5-Fold CV Accuracy"]
).sort_values("5-Fold CV Accuracy", ascending=False).reset_index(drop=True)

best_name = res_df.loc[0, "Model"]
best_model = fitted_models[best_name]
y_pred = best_model.predict(X_test)

st.subheader("Model comparison")
st.dataframe(
    res_df.style.format(
        {"Test Accuracy": "{:.2%}", "5-Fold CV Accuracy": "{:.2%}"}
    ),
    use_container_width=True,
)
m1, m2 = st.columns(2)
m1.metric("Best model", best_name)
m2.metric("Test accuracy", f"{accuracy_score(y_test, y_pred):.2%}")

st.subheader("Model evaluation")
report = classification_report(
    y_test, y_pred, labels=[0, 1], target_names=["No Risk", "Risk"],
    output_dict=True, zero_division=0
)
st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
fig, ax = plt.subplots()
ax.imshow(cm)
ax.set_title(f"Confusion Matrix - {best_name}")
ax.set_xlabel("Predicted label")
ax.set_ylabel("Actual label")
ax.set_xticks([0, 1], ["No Risk", "Risk"])
ax.set_yticks([0, 1], ["No Risk", "Risk"])
for (i, j), value in np.ndenumerate(cm):
    ax.text(j, i, str(value), ha="center", va="center")
st.pyplot(fig)
plt.close(fig)

st.subheader("Predict COVID-19 risk")
st.write("Enter the four input values below. The prediction is based on the best model selected above.")
with st.form("prediction_form"):
    a, b = st.columns(2)
    with a:
        cases = st.number_input("Cases", min_value=0.0, value=10000.0, step=100.0)
        deaths = st.number_input("Deaths", min_value=0.0, value=100.0, step=10.0)
    with b:
        recovered = st.number_input("Recovered", min_value=0.0, value=8000.0, step=100.0)
        vaccine = st.number_input("Vaccine", min_value=0.0, value=50.0, step=1.0)
    submitted = st.form_submit_button("Predict Risk")

if submitted:
    input_df = pd.DataFrame(
        [[cases, deaths, recovered, vaccine]], columns=FEATURES
    )
    prediction = int(best_model.predict(input_df)[0])
    if prediction == 1:
        st.error("Prediction: Risk (Yes)")
    else:
        st.success("Prediction: No Risk (No)")
    if hasattr(best_model, "predict_proba"):
        probability = float(best_model.predict_proba(input_df)[0][1])
        st.write(f"Model-estimated Risk probability: {probability:.2%}")

st.caption("Educational demonstration only. This model is not a medical diagnosis or public-health decision tool.")
