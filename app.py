
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide"
)

# --------------------------------------------------
# LOAD SAVED FILES
# --------------------------------------------------

@st.cache_resource
def load_models():

    kmeans = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    segment_mapping = joblib.load("segment_mapping.pkl")

    # Load smaller recommendation file
    recommendations = joblib.load("product_recommendations.pkl")

    return kmeans, scaler, segment_mapping, recommendations


try:
    kmeans, scaler, segment_mapping, recommendations = load_models()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.info(
        "Check that all required pickle files are present "
        "in the same folder as app.py."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🛍️ Shopper Spectrum")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Customer Segmentation",
        "Product Recommendation"
    ]
)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.title("🛍️ Shopper Spectrum")

    st.subheader(
        "Customer Segmentation and Product Recommendations "
        "in E-Commerce"
    )

    st.write("""
    Shopper Spectrum is a machine learning-based e-commerce
    analytics application.

    It helps businesses understand customer purchasing behaviour
    and recommend similar products.
    """)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("👥 Customer Segmentation")

        st.write("""
        - Uses RFM analysis.
        - Applies KMeans clustering.
        - Identifies four customer segments.
        - Helps businesses understand customer behaviour.
        """)

    with col2:

        st.subheader("🛒 Product Recommendation")

        st.write("""
        - Uses item-based collaborative filtering.
        - Finds similar products.
        - Displays the top five recommendations.
        """)

    st.divider()

    st.success("Welcome to Shopper Spectrum!")


# --------------------------------------------------
# CUSTOMER SEGMENTATION
# --------------------------------------------------

elif page == "Customer Segmentation":

    st.title("👥 Customer Segmentation")

    st.write(
        "Enter customer details to predict the customer segment."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Recency (Days)",
            min_value=0,
            value=30
        )

    with col2:
        frequency = st.number_input(
            "Frequency (Transactions)",
            min_value=1,
            value=5
        )

    with col3:
        monetary = st.number_input(
            "Monetary (Total Spending)",
            min_value=0.0,
            value=1000.0,
            step=100.0
        )

    if st.button("Predict Customer Segment"):

        input_data = pd.DataFrame(
            [[recency, frequency, monetary]],
            columns=["Recency", "Frequency", "Monetary"]
        )

        # Apply the same transformation used during training
        input_log = np.log1p(input_data)

        # Scale input data
        input_scaled = scaler.transform(input_log)

        # Predict cluster
        cluster = int(kmeans.predict(input_scaled)[0])

        # Get customer segment
        segment = segment_mapping[cluster]

        st.divider()

        st.subheader("Prediction Result")

        st.metric("Cluster Number", cluster)

        st.success(f"Customer Segment: {segment}")

        if segment == "High-Value":

            st.write(
                "This customer has high purchasing value. "
                "Provide loyalty rewards and exclusive offers."
            )

        elif segment == "Regular":

            st.write(
                "This customer purchases regularly. "
                "Encourage repeat purchases with special offers."
            )

        elif segment == "Occasional":

            st.write(
                "This customer purchases occasionally. "
                "Use promotions to increase engagement."
            )

        elif segment == "At-Risk":

            st.write(
                "This customer may be inactive. "
                "Consider sending re-engagement offers."
            )


# --------------------------------------------------
# PRODUCT RECOMMENDATION
# --------------------------------------------------

elif page == "Product Recommendation":

    st.title("🛒 Product Recommendation System")

    st.write(
        "Enter a product name to find the top five similar products."
    )

    product_name = st.text_input(
        "Enter Product Name",
        placeholder="Example: WHITE HANGING HEART T-LIGHT HOLDER"
    )

    if st.button("Get Recommendations"):

        if not product_name.strip():

            st.warning("Please enter a product name.")

        else:

            # Search for exact product match
            matching_product = next(
                (
                    p for p in recommendations.keys()
                    if product_name.strip().lower() == str(p).lower()
                ),
                None
            )

            # Search for partial product match if exact match not found
            if matching_product is None:

                matching_products = [
                    p for p in recommendations.keys()
                    if product_name.strip().lower() in str(p).lower()
                ]

                if matching_products:
                    matching_product = matching_products[0]

            # Display recommendations
            if matching_product is not None:

                results = recommendations[matching_product]

                st.success(
                    f"Recommendations for: {matching_product}"
                )

                st.subheader("Top 5 Similar Products")

                for i, (product, score) in enumerate(
                    results[:5],
                    start=1
                ):

                    st.write(f"**{i}. {product}**")

                    st.progress(
                        max(0.0, min(1.0, float(score)))
                    )

                    st.caption(
                        f"Similarity Score: {float(score):.4f}"
                    )

            else:

                st.warning(
                    "Product not found. Please try another product name."
                )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Shopper Spectrum | AI & Data Science Project"
)
