
import json
from pathlib import Path

import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. PROJECT PATHS
# =========================================================

BASE = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE / "intelligent_segmentation" /
    "improved_unet" / "road_lane_unet_improved.keras"
)

CLASS_METRICS_PATH = (
    BASE / "intelligent_segmentation" /
    "improved_unet" / "improved_unet_class_metrics.csv"
)

UNET_SUMMARY_PATH = (
    BASE / "intelligent_segmentation" /
    "improved_unet" / "improved_unet_summary.csv"
)

ANALYTICS_PATH = BASE / "intelligent_analytics"

RF_METRICS_PATH = ANALYTICS_PATH / "model_performance.csv"

FEATURE_IMPORTANCE_PATH = (
    ANALYTICS_PATH / "feature_importance.csv"
)

VAL_IMAGE_DIR = BASE / "val2017"

VAL_ANNOTATION_PATH = (
    BASE / "annotations" / "instances_val2017.json"
)


# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Road Lane Intelligence",
    page_icon="🚗",
    layout="wide"
)


# =========================================================
# 3. DARK THEME
# =========================================================

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #172337;
}

h1, h2, h3 {
    color: #60A5FA;
}

div[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 18px;
    border-radius: 12px;
}

.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. CLASS INFORMATION
# =========================================================

CLASS_NAMES = [
    "Background",
    "Divider Line",
    "Dotted Line",
    "Double Line",
    "Random Line",
    "Road Sign Line",
    "Solid Line"
]

COLORS = [
    (0, 0, 0),
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255)
]


# =========================================================
# 5. LOAD TRAINED U-NET MODEL
# =========================================================

@st.cache_resource
def load_unet():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"U-Net model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# =========================================================
# 6. IMAGE PROCESSING HELPER FUNCTIONS
# =========================================================

def make_prediction(image):

    model = load_unet()

    height, width = image.shape[:2]

    resized = cv2.resize(
        image,
        (256, 256)
    )

    input_image = (
        resized.astype(np.float32) / 255.0
    )

    prediction = model.predict(
        np.expand_dims(input_image, axis=0),
        verbose=0
    )

    mask = np.argmax(
        prediction[0],
        axis=-1
    ).astype(np.uint8)

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    return mask


def create_colored_mask(mask):

    colored = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8
    )

    for class_id, color in enumerate(COLORS):
        colored[mask == class_id] = color

    return colored


def show_image(title, image):

    st.subheader(title)

    display_image = np.asarray(image)

    if np.issubdtype(
        display_image.dtype,
        np.floating
    ):

        display_image = np.nan_to_num(
            display_image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        display_image = cv2.normalize(
            display_image,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

    elif display_image.dtype != np.uint8:

        display_image = np.clip(
            display_image,
            0,
            255
        ).astype(np.uint8)

    st.image(
        display_image,
        use_column_width=True
    )


# =========================================================
# 7. VALIDATION HELPER FUNCTIONS
# =========================================================

@st.cache_data
def load_validation_data():

    if not VAL_ANNOTATION_PATH.exists():
        raise FileNotFoundError(
            "Validation annotation JSON not found."
        )

    with open(
        VAL_ANNOTATION_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def create_ground_truth_mask(image_info, annotations):

    height = image_info["height"]
    width = image_info["width"]
    image_id = image_info["id"]

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for ann in annotations:

        if ann["image_id"] != image_id:
            continue

        category_id = int(ann["category_id"])

        if not 1 <= category_id <= 6:
            continue

        segmentation = ann.get(
            "segmentation", []
        )

        if not isinstance(segmentation, list):
            continue

        for polygon in segmentation:

            if len(polygon) < 6:
                continue

            points = np.array(
                polygon,
                dtype=np.float32
            ).reshape(-1, 2)

            points = np.round(
                points
            ).astype(np.int32)

            cv2.fillPoly(
                mask,
                [points],
                category_id
            )

    return mask


def calculate_validation_metrics(gt, pred):

    pixel_accuracy = np.mean(gt == pred)

    iou_values = []
    dice_values = []

    rows = []

    for class_id in range(1, 7):

        gt_class = gt == class_id
        pred_class = pred == class_id

        intersection = np.logical_and(
            gt_class,
            pred_class
        ).sum()

        union = np.logical_or(
            gt_class,
            pred_class
        ).sum()

        if union == 0:
            continue

        iou = intersection / union

        dice_denominator = (
            gt_class.sum() + pred_class.sum()
        )

        dice = (
            2 * intersection / dice_denominator
            if dice_denominator > 0
            else 0
        )

        iou_values.append(iou)
        dice_values.append(dice)

        rows.append({
            "Class": CLASS_NAMES[class_id],
            "Ground Truth Pixels": int(gt_class.sum()),
            "Predicted Pixels": int(pred_class.sum()),
            "IoU": round(float(iou), 4),
            "Dice Score": round(float(dice), 4)
        })

    mean_iou = (
        np.mean(iou_values)
        if iou_values else 0
    )

    mean_dice = (
        np.mean(dice_values)
        if dice_values else 0
    )

    return (
        pixel_accuracy,
        mean_iou,
        mean_dice,
        pd.DataFrame(rows)
    )


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🚗 Road Lane AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Image Upload",
        "Image Processing",
        "Histogram Analysis",
        "Frequency Analysis",
        "Classical Segmentation",
        "U-Net Segmentation",
        "Model Validation",
        "Model Evaluation"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "AI-Based Intelligent Image Processing "
    "and Analysis System"
)


# =========================================================
# 9. DASHBOARD OVERVIEW
# =========================================================

if page == "Dashboard Overview":

    st.title("🚗 Road Lane Intelligence Dashboard")

    st.write(
        "An intelligent image processing and deep learning "
        "system for road lane segmentation and analysis."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Dataset Images", "1,133")
    c2.metric("Segmentation Classes", "7")
    c3.metric("Improved U-Net Dice", "71.89%")

    st.markdown("---")

    st.subheader("Project Modules")

    modules = [
        "Image Upload and Visualization",
        "Image Enhancement and Filtering",
        "Histogram Analysis",
        "Frequency Domain Analysis",
        "Classical Image Segmentation",
        "Deep Learning U-Net Segmentation",
        "Ground Truth Model Validation",
        "Model Performance Evaluation"
    ]

    for item in modules:
        st.write("✔️", item)

    st.markdown("---")

    st.subheader("Improved U-Net Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("Pixel Accuracy", "99.03%")
    c2.metric("Mean Foreground IoU", "57.71%")
    c3.metric("Mean Foreground Dice", "71.89%")

    st.info(
        "Upload a road image to explore image processing "
        "and intelligent lane segmentation."
    )


# =========================================================
# 10. IMAGE UPLOAD
# =========================================================

elif page == "Image Upload":

    st.title("📷 Upload Road Image")

    uploaded_file = st.file_uploader(
        "Choose a road image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.frombuffer(
            uploaded_file.getvalue(),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Unable to read this image.")

        else:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            st.session_state["road_image"] = image

            st.session_state.pop(
                "prediction_mask",
                None
            )

            st.success(
                "Image uploaded successfully!"
            )

            c1, c2 = st.columns(2)

            with c1:

                show_image(
                    "Uploaded Road Image",
                    image
                )

            with c2:

                st.subheader("Image Information")

                st.write("Height:", image.shape[0])
                st.write("Width:", image.shape[1])
                st.write("Channels:", image.shape[2])

    elif "road_image" in st.session_state:

        st.info(
            "Previously uploaded image is available."
        )

        show_image(
            "Current Uploaded Image",
            st.session_state["road_image"]
        )

    else:

        st.info("Upload an image to get started.")


# =========================================================
# 11. IMAGE-BASED MODULES
# =========================================================

elif page in [
    "Image Processing",
    "Histogram Analysis",
    "Frequency Analysis",
    "Classical Segmentation",
    "U-Net Segmentation"
]:

    if "road_image" not in st.session_state:

        st.title(page)

        st.warning(
            "Please upload an image first using Image Upload."
        )

    else:

        image = st.session_state["road_image"]

        # -------------------------------------------------
        # 11A. IMAGE PROCESSING
        # -------------------------------------------------

        if page == "Image Processing":

            st.title("Image Processing and Enhancement")

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2GRAY
            )

            gaussian = cv2.GaussianBlur(
                image,
                (5, 5),
                0
            )

            median = cv2.medianBlur(
                image,
                5
            )

            sharpen_kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])

            sharpened = cv2.filter2D(
                image,
                -1,
                sharpen_kernel
            )

            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8)
            )

            enhanced = clahe.apply(gray)

            c1, c2 = st.columns(2)

            with c1:

                show_image("Original Image", image)
                show_image("Grayscale Image", gray)
                show_image("Gaussian Filtering", gaussian)

            with c2:

                show_image("Median Filtering", median)
                show_image("Sharpened Image", sharpened)
                show_image("CLAHE Enhancement", enhanced)


        # -------------------------------------------------
        # 11B. HISTOGRAM ANALYSIS
        # -------------------------------------------------

        elif page == "Histogram Analysis":

            st.title("📊 Histogram Analysis")

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2GRAY
            )

            st.subheader("Grayscale Histogram")

            fig, ax = plt.subplots(figsize=(10, 4))

            ax.hist(
                gray.ravel(),
                bins=256,
                range=(0, 256)
            )

            ax.set_title("Grayscale Intensity Histogram")
            ax.set_xlabel("Pixel Intensity")
            ax.set_ylabel("Frequency")

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("RGB Histogram")

            fig, ax = plt.subplots(figsize=(10, 4))

            for channel, color, label in [
                (0, "red", "Red"),
                (1, "green", "Green"),
                (2, "blue", "Blue")
            ]:

                hist = cv2.calcHist(
                    [image],
                    [channel],
                    None,
                    [256],
                    [0, 256]
                )

                ax.plot(
                    hist,
                    color=color,
                    label=label
                )

            ax.set_title("RGB Channel Distribution")
            ax.set_xlabel("Pixel Intensity")
            ax.set_ylabel("Frequency")
            ax.legend()

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Histogram Equalization")

            equalized = cv2.equalizeHist(gray)

            c1, c2 = st.columns(2)

            with c1:
                show_image("Original Grayscale", gray)

            with c2:
                show_image("Equalized Image", equalized)


        # -------------------------------------------------
        # 11C. FREQUENCY DOMAIN ANALYSIS
        # -------------------------------------------------

        elif page == "Frequency Analysis":

            st.title("🌐 Frequency Domain Analysis")

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2GRAY
            )

            dft = np.fft.fft2(gray)

            shifted = np.fft.fftshift(dft)

            magnitude = 20 * np.log(
                np.abs(shifted) + 1
            )

            magnitude = cv2.normalize(
                magnitude,
                None,
                0,
                255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

            rows, cols = gray.shape

            crow, ccol = rows // 2, cols // 2

            radius = max(
                1,
                min(rows, cols) // 8
            )

            mask = np.zeros(
                (rows, cols),
                np.uint8
            )

            cv2.circle(
                mask,
                (ccol, crow),
                radius,
                1,
                -1
            )

            low_frequency = shifted * mask

            low_image = np.abs(
                np.fft.ifft2(
                    np.fft.ifftshift(low_frequency)
                )
            )

            high_frequency = shifted * (1 - mask)

            high_image = np.abs(
                np.fft.ifft2(
                    np.fft.ifftshift(high_frequency)
                )
            )

            st.subheader("Frequency Domain Results")

            c1, c2 = st.columns(2)

            with c1:

                show_image("Original Grayscale", gray)
                show_image("Frequency Spectrum", magnitude)

            with c2:

                show_image("Low-Pass Filter", low_image)
                show_image("High-Pass Filter", high_image)


        # -------------------------------------------------
        # 11D. CLASSICAL SEGMENTATION
        # -------------------------------------------------

        elif page == "Classical Segmentation":

            st.title("Classical Image Segmentation")

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2GRAY
            )

            st.subheader("Thresholding Techniques")

            threshold_value = st.slider(
                "Select Threshold Value",
                0,
                255,
                128
            )

            _, binary = cv2.threshold(
                gray,
                threshold_value,
                255,
                cv2.THRESH_BINARY
            )

            _, otsu = cv2.threshold(
                gray,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            adaptive = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11,
                2
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                show_image("Binary Thresholding", binary)

            with c2:
                show_image("Otsu Thresholding", otsu)

            with c3:
                show_image("Adaptive Thresholding", adaptive)

            st.markdown("---")

            st.subheader("Edge Detection")

            edges = cv2.Canny(
                gray,
                100,
                200
            )

            show_image("Canny Edge Detection", edges)

            st.markdown("---")

            st.subheader("Morphological Operations")

            kernel = np.ones(
                (3, 3),
                np.uint8
            )

            eroded = cv2.erode(
                binary,
                kernel,
                iterations=1
            )

            dilated = cv2.dilate(
                binary,
                kernel,
                iterations=1
            )

            opened = cv2.morphologyEx(
                binary,
                cv2.MORPH_OPEN,
                kernel
            )

            closed = cv2.morphologyEx(
                binary,
                cv2.MORPH_CLOSE,
                kernel
            )

            c1, c2 = st.columns(2)

            with c1:

                show_image("Erosion", eroded)
                show_image("Opening", opened)

            with c2:

                show_image("Dilation", dilated)
                show_image("Closing", closed)


        # -------------------------------------------------
        # 11E. U-NET SEGMENTATION
        # -------------------------------------------------

        elif page == "U-Net Segmentation":

            st.title("🤖 Intelligent Road Lane Segmentation")

            st.write(
                "Use the trained improved U-Net model "
                "to identify road lane categories."
            )

            if st.button("Run Lane Segmentation"):

                try:

                    with st.spinner(
                        "Processing image..."
                    ):

                        mask = make_prediction(image)

                        st.session_state[
                            "prediction_mask"
                        ] = mask

                    st.success(
                        "Segmentation completed successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"Segmentation error: {e}"
                    )

            if "prediction_mask" in st.session_state:

                mask = st.session_state[
                    "prediction_mask"
                ]

                colored_mask = create_colored_mask(mask)

                overlay = cv2.addWeighted(
                    image,
                    0.65,
                    colored_mask,
                    0.35,
                    0
                )

                c1, c2, c3 = st.columns(3)

                with c1:

                    show_image(
                        "Original Image",
                        image
                    )

                with c2:

                    show_image(
                        "Predicted Segmentation",
                        colored_mask
                    )

                with c3:

                    show_image(
                        "Segmentation Overlay",
                        overlay
                    )

                st.subheader("Detected Classes")

                detected_classes = np.unique(mask)

                for class_id in detected_classes:

                    st.write(
                        "✔️",
                        CLASS_NAMES[int(class_id)]
                    )

                mask_bytes = cv2.imencode(
                    ".png",
                    mask
                )[1].tobytes()

                st.download_button(
                    "Download Segmentation Mask",
                    data=mask_bytes,
                    file_name="road_lane_mask.png",
                    mime="image/png"
                )


# =========================================================
# 12. MODEL VALIDATION
# =========================================================

elif page == "Model Validation":

    st.title("📈 U-Net Model Validation")

    st.write(
        "Compare U-Net predictions with the actual "
        "COCO ground-truth segmentation masks."
    )

    try:

        if not VAL_IMAGE_DIR.exists():

            st.error(
                "Validation image folder not found."
            )

        else:

            data = load_validation_data()

            images = data["images"]
            annotations = data["annotations"]

            image_options = {
                item["file_name"]: item
                for item in images
                if (
                    VAL_IMAGE_DIR / item["file_name"]
                ).exists()
            }

            if not image_options:

                st.warning(
                    "No validation images were found."
                )

            else:

                selected_name = st.selectbox(
                    "Select a validation image",
                    list(image_options.keys())
                )

                if st.button("Validate Selected Image"):

                    image_info = image_options[selected_name]

                    image_path = (
                        VAL_IMAGE_DIR / selected_name
                    )

                    bgr = cv2.imread(
                        str(image_path)
                    )

                    if bgr is None:

                        st.error(
                            "Could not load selected image."
                        )

                    else:

                        original = cv2.cvtColor(
                            bgr,
                            cv2.COLOR_BGR2RGB
                        )

                        gt_mask = create_ground_truth_mask(
                            image_info,
                            annotations
                        )

                        with st.spinner(
                            "Generating U-Net prediction..."
                        ):

                            prediction = make_prediction(
                                original
                            )

                        if prediction.shape != gt_mask.shape:

                            prediction = cv2.resize(
                                prediction,
                                (
                                    gt_mask.shape[1],
                                    gt_mask.shape[0]
                                ),
                                interpolation=cv2.INTER_NEAREST
                            )

                        accuracy, mean_iou, mean_dice, class_table = (
                            calculate_validation_metrics(
                                gt_mask,
                                prediction
                            )
                        )

                        gt_color = create_colored_mask(
                            gt_mask
                        )

                        pred_color = create_colored_mask(
                            prediction
                        )

                        overlay = cv2.addWeighted(
                            original,
                            0.6,
                            pred_color,
                            0.4,
                            0
                        )

                        st.subheader("Validation Results")

                        c1, c2, c3 = st.columns(3)

                        c1.metric(
                            "Pixel Accuracy",
                            f"{accuracy * 100:.2f}%"
                        )

                        c2.metric(
                            "Mean Foreground IoU",
                            f"{mean_iou * 100:.2f}%"
                        )

                        c3.metric(
                            "Mean Foreground Dice",
                            f"{mean_dice * 100:.2f}%"
                        )

                        st.markdown("---")

                        st.subheader(
                            "Ground Truth vs Prediction"
                        )

                        c1, c2 = st.columns(2)

                        with c1:

                            show_image(
                                "Original Image",
                                original
                            )

                            show_image(
                                "Ground Truth Mask",
                                gt_color
                            )

                        with c2:

                            show_image(
                                "Predicted Mask",
                                pred_color
                            )

                            show_image(
                                "Prediction Overlay",
                                overlay
                            )

                        st.markdown("---")

                        st.subheader(
                            "Class-wise Validation Metrics"
                        )

                        st.dataframe(
                            class_table,
                            use_container_width=True
                        )

                        st.download_button(
                            "Download Validation Metrics",
                            data=class_table.to_csv(
                                index=False
                            ),
                            file_name="validation_metrics.csv",
                            mime="text/csv"
                        )

                        mask_bytes = cv2.imencode(
                            ".png",
                            prediction
                        )[1].tobytes()

                        st.download_button(
                            "Download Predicted Mask",
                            data=mask_bytes,
                            file_name="validated_prediction.png",
                            mime="image/png"
                        )

                        st.caption(
                            "Metrics above are calculated for "
                            "the selected validation image only."
                        )

    except Exception as e:

        st.error(
            f"Validation error: {e}"
        )


# =========================================================
# 13. MODEL PERFORMANCE EVALUATION
# =========================================================

elif page == "Model Evaluation":

    st.title("📊 Model Performance Evaluation")

    # Improved U-Net summary

    if UNET_SUMMARY_PATH.exists():

        summary = pd.read_csv(
            UNET_SUMMARY_PATH
        )

        st.subheader("Improved U-Net Results")

        st.dataframe(
            summary,
            use_container_width=True
        )

    else:

        st.warning(
            "U-Net summary CSV not found."
        )

    # Class-wise U-Net metrics

    if CLASS_METRICS_PATH.exists():

        class_metrics = pd.read_csv(
            CLASS_METRICS_PATH
        )

        st.subheader(
            "Class-wise Segmentation Metrics"
        )

        st.dataframe(
            class_metrics,
            use_container_width=True
        )

    else:

        st.warning(
            "Class metrics CSV not found."
        )

    st.markdown("---")

    # Random Forest metrics

    if RF_METRICS_PATH.exists():

        rf_metrics = pd.read_csv(
            RF_METRICS_PATH
        )

        st.subheader(
            "Random Forest Performance"
        )

        st.dataframe(
            rf_metrics,
            use_container_width=True
        )

    else:

        st.warning(
            "Random Forest metrics CSV not found."
        )

    # Feature importance

    if FEATURE_IMPORTANCE_PATH.exists():

        feature_data = pd.read_csv(
            FEATURE_IMPORTANCE_PATH
        )

        st.subheader(
            "Random Forest Feature Importance"
        )

        st.dataframe(
            feature_data,
            use_container_width=True
        )

        if len(feature_data.columns) >= 2:

            numeric_values = pd.to_numeric(
                feature_data.iloc[:, 1],
                errors="coerce"
            )

            valid = numeric_values.notna()

            if valid.any():

                fig, ax = plt.subplots(
                    figsize=(9, 5)
                )

                ax.barh(
                    feature_data.loc[
                        valid
                    ].iloc[:, 0].astype(str),
                    numeric_values[valid]
                )

                ax.set_title(
                    "Random Forest Feature Importance"
                )

                ax.set_xlabel("Importance")

                ax.invert_yaxis()

                st.pyplot(fig)
                plt.close(fig)

    else:

        st.warning(
            "Feature importance CSV not found."
        )


# =========================================================
# 14. FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "AI-Based Intelligent Image Processing and Analysis System"
)
