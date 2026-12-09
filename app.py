

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler

st.set_page_config(
    page_title="Student EDA Dasdhboard",
    page_icon="📕",
    layout="wide"


)
st.title("📕 Student EDA Dashboard")
st.write("Student  Performance Data Analysis")

upload_file=st.file_uploader(
    "upload your student csv file ",
    type=["csv"]

)

if upload_file is not None:
    df=pd.read_csv(upload_file)
    st.success("Dataset uploaded sucessfully")
    st.header("1. Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Duplicate Rows", df.duplicated().sum())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10))

    st.subheader("Dataset Information")
    st.write(df.describe(include="all"))

    # Missing Values
    st.header("2. Missing Value Analysis")

    st.dataframe(df.isnull().sum().to_frame("Missing Values"))

    # Basic Cleaning
    df = df.drop_duplicates().copy()

    numerical_features = [
        'Age',
        'Study_Hours',
        'Attendance',
        'Previous_Score',
        'Assignment_Score',
        'Final_Score'
    ]

    numerical_features = [
        col for col in numerical_features if col in df.columns
    ]

    for col in numerical_features:
        df[col] = df[col].fillna(df[col].median())

    categorical_features = [
        col for col in [
            "Gender",
            "Internet_Access",
            "Learning_Method",
            "Parental_Education"
        ] if col in df.columns
    ]

    for col in categorical_features:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])

    # Visualizations
    st.header("3. Data Visualizations")

    if "Final_Score" in df.columns:

        fig, ax = plt.subplots()
        sns.histplot(df["Final_Score"], kde=True, ax=ax)
        ax.set_title("Final Score Distribution")
        st.pyplot(fig)
        plt.close(fig)

    if "Study_Hours" in df.columns and "Final_Score" in df.columns:

        fig, ax = plt.subplots()
        sns.scatterplot(
            data=df,
            x="Study_Hours",
            y="Final_Score",
            ax=ax
        )
        ax.set_title("Study Hours vs Final Score")
        st.pyplot(fig)
        plt.close(fig)

    if numerical_features:

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.boxplot(data=df[numerical_features], ax=ax)
        ax.set_title("Numerical Features - Boxplot")
        st.pyplot(fig)
        plt.close(fig)

    # Correlation
    st.header("4. Correlation Analysis")

    correlation = df[numerical_features].corr()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

    # Encoding
    st.header("5. Categorical Encoding")

    encoded_df = pd.get_dummies(
        df,
        columns=categorical_features,
        dtype=int
    )

    st.dataframe(encoded_df.head())

    # Scaling
    st.header("6. Feature Scaling")

    if numerical_features:

        standard_scaler = StandardScaler()

        standard_df = encoded_df.copy()

        standard_df[numerical_features] = standard_scaler.fit_transform(
            encoded_df[numerical_features]
        )

        st.subheader("Standard Scaling")
        st.dataframe(standard_df.head())

        minmax_scaler = MinMaxScaler()

        minmax_df = encoded_df.copy()

        minmax_df[numerical_features] = minmax_scaler.fit_transform(
            encoded_df[numerical_features]
        )

        st.subheader("Min-Max Scaling")
        st.dataframe(minmax_df.head())

        st.write("Minimum values:")
        st.write(minmax_df[numerical_features].min())

        st.write("Maximum values:")
        st.write(minmax_df[numerical_features].max())

    # Downloads
    st.header("7. Download Processed Datasets")

    st.download_button(
        "Download Cleaned Dataset",
        df.to_csv(index=False),
        "cleaned_dataset.csv",
        "text/csv"
    )

    st.download_button(
        "Download Encoded Dataset",
        encoded_df.to_csv(index=False),
        "encoded_dataset.csv",
        "text/csv"
    )

    if numerical_features:

        st.download_button(
            "Download Standard Scaled Dataset",
            standard_df.to_csv(index=False),
            "standard_scaled_dataset.csv",
            "text/csv"
        )

        st.download_button(
            "Download Min-Max Scaled Dataset",
            minmax_df.to_csv(index=False),
            "minmax_scaled_dataset.csv",
            "text/csv"
        )

else:
    st.info("Please upload your student CSV dataset to begin.")