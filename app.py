import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Page Config
st.set_page_config(page_title="K-Means Clustering App", layout="wide")

st.title("K-Means Clustering")

# Load Model
model = joblib.load("model/kmeans_model.pkl")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        # Drop columns if present
        cols_to_drop = [
            "Column1",
            "Column2",
            "Column3",
            "Column4",
            "status_id",
            "status_published"
        ]

        existing_cols = [c for c in cols_to_drop if c in df.columns]
        df.drop(existing_cols, axis=1, inplace=True)

        # Encode status_type if present
        if "status_type" in df.columns:
            le = LabelEncoder()
            df["status_type"] = le.fit_transform(df["status_type"])

        # Scale Data
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(df)

        # Predict Clusters
        predictions = model.predict(scaled_data)

        result_df = df.copy()
        result_df["Cluster"] = predictions

        st.subheader("Clustered Data")
        st.dataframe(result_df)

        st.subheader("Cluster Distribution")
        st.bar_chart(result_df["Cluster"].value_counts())

        csv = result_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Results",
            data=csv,
            file_name="clustered_output.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Error: {e}")

else:
    st.info("Please upload a CSV file.")