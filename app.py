import streamlit as st
import numpy as np
import joblib
from PIL import Image


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MNIST Digit Recognition",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


try:
    model = load_model()

except Exception as e:
    st.error("❌ Unable to load the trained model.")
    st.error(f"Error: {e}")
    st.stop()


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* ---------- Main background ---------- */

    .stApp {
        background:
            radial-gradient(
                circle at 10% 20%,
                rgba(99, 102, 241, 0.10),
                transparent 28%
            ),
            radial-gradient(
                circle at 90% 20%,
                rgba(56, 189, 248, 0.08),
                transparent 28%
            ),
            #0e1117;
    }


    /* ---------- Main content width ---------- */

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }


    /* ---------- Main title ---------- */

    .main-title {
        text-align: center;
        font-size: 44px;
        font-weight: 800;
        margin-bottom: 5px;
    }


    /* ---------- Subtitle ---------- */

    .subtitle {
        text-align: center;
        color: #a8b0c0;
        font-size: 17px;
        margin-bottom: 15px;
    }


    /* ---------- Decorative digits ---------- */

    .digit-banner {
        text-align: center;
        color: rgba(255, 255, 255, 0.08);
        font-size: 25px;
        letter-spacing: 18px;
        margin-bottom: 25px;
    }


    /* ---------- Section title ---------- */

    .section-title {
        font-size: 27px;
        font-weight: 750;
        margin-top: 25px;
        margin-bottom: 15px;
    }


    /* ---------- Prediction digit ---------- */

    .big-digit {
        font-size: 105px;
        font-weight: 900;
        text-align: center;
        line-height: 1;
        margin: 10px 0;
    }


    /* ---------- Small muted text ---------- */

    .muted {
        color: #a8b0c0;
        text-align: center;
    }


    /* ---------- Footer ---------- */

    .footer {
        text-align: center;
        color: #7f8899;
        font-size: 14px;
        margin-top: 40px;
        padding-bottom: 20px;
    }


    /* ---------- Predict button ---------- */

    .stButton > button {
        width: 100%;
        height: 52px;
        border-radius: 12px;
        border: none;

        font-size: 17px;
        font-weight: 700;

        background:
            linear-gradient(
                90deg,
                #6366f1,
                #3b82f6
            );

        color: white;
    }


    .stButton > button:hover {
        transform: translateY(-2px);

        box-shadow:
            0 8px 25px rgba(99, 102, 241, 0.35);
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🔢 MNIST Digit Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Handwritten Digit Classification using K-Nearest Neighbors'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="digit-banner">'
    '0 1 2 3 4 5 6 7 8 9'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("🧠 About the Project")

    st.write(
        """
        This application uses a trained
        **K-Nearest Neighbors (KNN)** machine learning
        model to recognize handwritten digits.
        """
    )

    st.divider()

    st.subheader("📊 Model Details")

    st.write("**Algorithm:** K-Nearest Neighbors")

    st.write("**Image Size:** 28 × 28 pixels")

    st.write("**Features:** 784 pixel values")

    st.write("**Training Images:** 8,000")

    st.write("**Testing Images:** 2,001")

    st.write("**Test Accuracy:** 95.40%")

    st.divider()

    st.subheader("⚙️ Processing Pipeline")

    st.write(
        """
        🖼️ Upload Image

        ↓

        ⚫ Convert to Grayscale

        ↓

        📐 Resize to 28 × 28

        ↓

        🔢 Flatten to 784 Features

        ↓

        📊 Normalize Pixels

        ↓

        🧠 KNN Prediction
        """
    )


# =========================================================
# UPLOAD SECTION
# =========================================================

st.markdown(
    '<div class="section-title">📤 Upload Your Handwritten Digit</div>',
    unsafe_allow_html=True
)

st.info(
    "Upload a PNG, JPG, or JPEG image containing a handwritten digit from 0 to 9."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"],
    label_visibility="collapsed"
)


# =========================================================
# IF IMAGE IS UPLOADED
# =========================================================

if uploaded_file is not None:

    # -----------------------------------------------------
    # READ IMAGE
    # -----------------------------------------------------

    image = Image.open(uploaded_file)

    # Convert original image to grayscale
    image_gray = image.convert("L")

    # Resize to 28 x 28
    image_resized = image_gray.resize((28, 28))

    # Convert to NumPy array
    image_array = np.array(image_resized)


    # -----------------------------------------------------
    # SAME BRIGHTNESS PREPROCESSING AS NOTEBOOK
    # -----------------------------------------------------

    if image_array.mean() > 127:
        image_array = 255 - image_array


    # Create processed PIL image for display
    processed_image = Image.fromarray(image_array.astype(np.uint8))


    # =====================================================
    # IMAGE PROCESSING SECTION
    # =====================================================

    st.markdown(
        '<div class="section-title">🖼️ Image Processing</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    # -----------------------------------------------------
    # ORIGINAL
    # -----------------------------------------------------

    with col1:

        with st.container(border=True):

            st.subheader("📷 Original")

            st.image(
                image,
                use_container_width=True
            )

    # -----------------------------------------------------
    # GRAYSCALE
    # -----------------------------------------------------

    with col2:

        with st.container(border=True):

            st.subheader("⚫ Grayscale")

            st.image(
                image_gray,
                use_container_width=True
            )

    # -----------------------------------------------------
    # PROCESSED 28 x 28
    # -----------------------------------------------------

    with col3:

        with st.container(border=True):

            st.subheader("🔍 Processed Input")

            st.image(
                processed_image,
                use_container_width=True
            )

            st.caption("28 × 28 pixels")


    # =====================================================
    # PREPARE DATA FOR MODEL
    # =====================================================

    # 28 × 28 image
    #        ↓
    # Flatten
    #        ↓
    # 784 features

    input_data = image_array.reshape(1, 784)

    # Normalize pixels
    # 0–255 → 0–1

    input_data = input_data / 255.0


    # =====================================================
    # PREDICT BUTTON
    # =====================================================

    st.markdown("<br>", unsafe_allow_html=True)

    predict_button = st.button(
        "🎯 Predict Digit"
    )


    # =====================================================
    # PREDICTION
    # =====================================================

    if predict_button:

        with st.spinner("🧠 KNN model is analyzing the image..."):

            prediction = model.predict(input_data)

            predicted_digit = int(prediction[0])


        # =================================================
        # PREDICTION RESULT
        # =================================================

        st.markdown(
            '<div class="section-title">🎯 Prediction Result</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(2)


        # -------------------------------------------------
        # PREDICTED DIGIT CARD
        # -------------------------------------------------

        with result_col1:

            with st.container(border=True):

                st.markdown(
                    "<p style='text-align:center; color:#a8b0c0;'>"
                    "Predicted Digit"
                    "</p>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="big-digit">{predicted_digit}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    "<p class='muted'>"
                    "KNN Classification Result"
                    "</p>",
                    unsafe_allow_html=True
                )


        # -------------------------------------------------
        # MODEL INFORMATION CARD
        # -------------------------------------------------

        with result_col2:

            with st.container(border=True):

                st.subheader("🧠 Model")

                st.write("K-Nearest Neighbors (KNN)")

                st.divider()

                st.subheader("📊 Test Accuracy")

                st.write("### 95.40%")


        # =================================================
        # SUCCESS MESSAGE
        # =================================================

        st.success(
            f"✅ The model predicted the handwritten digit as **{predicted_digit}**."
        )


        # =================================================
        # TECHNICAL DETAILS
        # =================================================

        st.markdown(
            '<div class="section-title">⚙️ Prediction Pipeline</div>',
            unsafe_allow_html=True
        )

        info_col1, info_col2, info_col3 = st.columns(3)


        # -------------------------------------------------
        # IMAGE SIZE
        # -------------------------------------------------

        with info_col1:

            with st.container(border=True):

                st.subheader("📐 Image Size")

                st.write("28 × 28 pixels")

                st.caption("Input image dimensions")


        # -------------------------------------------------
        # FEATURES
        # -------------------------------------------------

        with info_col2:

            with st.container(border=True):

                st.subheader("🔢 Features")

                st.write("784 pixel values")

                st.caption("28 × 28 = 784")


        # -------------------------------------------------
        # ALGORITHM
        # -------------------------------------------------

        with info_col3:

            with st.container(border=True):

                st.subheader("🧠 Algorithm")

                st.write("K-Nearest Neighbors")

                st.caption("Classification model")


# =========================================================
# INITIAL PAGE
# =========================================================

else:

    st.markdown(
        '<div class="section-title">✨ How It Works</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)


    # -----------------------------------------------------
    # STEP 1
    # -----------------------------------------------------

    with col1:

        with st.container(border=True):

            st.subheader("📤 1. Upload")

            st.write(
                "Upload an image containing a handwritten digit."
            )


    # -----------------------------------------------------
    # STEP 2
    # -----------------------------------------------------

    with col2:

        with st.container(border=True):

            st.subheader("⚙️ 2. Process")

            st.write(
                "Convert the image to grayscale and resize it to 28 × 28."
            )


    # -----------------------------------------------------
    # STEP 3
    # -----------------------------------------------------

    with col3:

        with st.container(border=True):

            st.subheader("🔢 3. Transform")

            st.write(
                "Flatten the image into 784 normalized pixel features."
            )


    # -----------------------------------------------------
    # STEP 4
    # -----------------------------------------------------

    with col4:

        with st.container(border=True):

            st.subheader("🎯 4. Predict")

            st.write(
                "The trained KNN model predicts the handwritten digit."
            )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">

    🔢 MNIST Digit Recognition
    &nbsp; | &nbsp;
    🤖 KNN Machine Learning
    &nbsp; | &nbsp;
    📊 95.40% Test Accuracy

    </div>
    """,
    unsafe_allow_html=True
)