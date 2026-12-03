
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Customer Segmentation Analysis",
    page_icon="👥",
    layout="wide"
)

st.title("👥 Customer Segmentation Analysis")
st.write("Analyze customer behaviour and identify customer groups using K-Means clustering.")

st.sidebar.header("Upload Customer Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        required_columns = [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]

        missing_columns = [
            col for col in required_columns if col not in df.columns
        ]

        if missing_columns:
            st.error(f"Missing required columns: {missing_columns}")

        elif df.empty:
            st.warning("The uploaded dataset is empty.")

        else:
            df = df.dropna(subset=required_columns).copy()

            st.success("Customer dataset uploaded successfully!")

            st.header("1. Customer Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Customers", len(df))
            col2.metric("Total Features", len(required_columns))
            col3.metric(
                "Missing Values",
                int(df[required_columns].isnull().sum().sum())
            )

            st.header("2. Data Preparation")

            X = df[required_columns]

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            st.success("Customer data prepared and scaled successfully!")

            st.header("3. K-Means Customer Clustering")

            number_of_clusters = st.slider(
                "Select Number of Clusters",
                min_value=2,
                max_value=8,
                value=4
            )

            kmeans = KMeans(
                n_clusters=number_of_clusters,
                init="k-means++",
                random_state=42,
                n_init=10
            )

            df["Customer_Cluster"] = kmeans.fit_predict(X_scaled)

            st.success("Customer clustering completed!")

            st.header("4. Customer Segment Distribution")

            cluster_counts = (
                df["Customer_Cluster"]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            cluster_counts.columns = ["Cluster", "Customers"]

            fig1 = px.bar(
                cluster_counts,
                x="Cluster",
                y="Customers",
                color="Cluster",
                title="Number of Customers in Each Cluster",
                text="Customers"
            )

            st.plotly_chart(fig1, use_container_width=True)

            st.header("5. Customer Segmentation Visualization")

            fig2 = px.scatter(
                df,
                x="Annual Income (k$)",
                y="Spending Score (1-100)",
                color=df["Customer_Cluster"].astype(str),
                hover_data=["Age"],
                title="Customer Segmentation Based on Income and Spending"
            )

            fig2.update_layout(
                legend_title="Customer Cluster"
            )

            st.plotly_chart(fig2, use_container_width=True)

            st.header("6. Cluster-wise Customer Analysis")

            summary = df.groupby("Customer_Cluster")[
                required_columns
            ].mean().round(2)

            st.dataframe(summary, use_container_width=True)

            st.header("7. Download Segmented Dataset")

            csv = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Customer Segmentation Results",
                data=csv,
                file_name="customer_segmentation_results.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"An error occurred: {e}")

else:
    st.info("Please upload your customer CSV dataset using the sidebar.")
