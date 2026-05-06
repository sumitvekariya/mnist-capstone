import streamlit as st
from PIL import Image

import numpy as np
from streamlit_drawable_canvas import st_canvas

from inference import load_model, predict_image, preprocess_image
from db import log_prediction


@st.cache_resource
def get_model():
    """
    Returns a trained model.
    """
    return load_model("mnist_model.pth")


def main():
    """
    Main function to run the Streamlit app.
    """
    st.title("MNIST Digit Classifier (Step 4)")
    st.write("Draw a digit below, predict it, and log the result to PostgreSQL.")

    st.divider()

    # Resettable canvas (increment key to force a fresh blank canvas).
    if "canvas_key" not in st.session_state:
        st.session_state.canvas_key = 0

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.subheader("Draw your digit")
        clear = st.button("Clear drawing", type="secondary")
        if clear:
            st.session_state.canvas_key += 1

        canvas_result = st_canvas(
            stroke_width=18,
            background_color="#000000",  # MNIST: digit is bright on dark background
            stroke_color="#FFFFFF",
            height=280,
            width=280,
            drawing_mode="freedraw",
            update_streamlit=True,
            key=f"mnist_canvas_{st.session_state.canvas_key}",
        )

    with col_right:
        st.subheader("True label (for feedback)")
        true_label = st.number_input("What digit is it? (0-9)", min_value=0, max_value=9, step=1, value=0)

        predict_btn = st.button("Predict", type="primary")

        model = get_model()

        if predict_btn:
            if canvas_result.image_data is None:
                st.warning("No drawing detected yet.")
            else:
                # `image_data` is an RGBA uint8 array (H, W, 4). Convert to L (grayscale).
                rgba = canvas_result.image_data
                gray = rgba[..., :3].astype(np.uint8)  # drop alpha
                img_arr = (gray.mean(axis=2)).astype(np.uint8)  # simple grayscale
                img = Image.fromarray(img_arr, mode="L")

                # Heuristic: avoid predicting on an empty canvas.
                if img_arr.max() < 10:
                    st.warning("Canvas looks empty. Draw a digit first.")
                else:
                    st.image(img.resize((150, 150)), caption="Canvas (processed)", width=150)

                    img_28 = preprocess_image(img)
                    st.image(img_28, caption="28x28 fed into the model", width=150)

                    pred, conf, probs = predict_image(model, img)

                    st.subheader("Prediction")
                    st.write(f"Predicted digit: **{pred}**")
                    st.write(f"Confidence: **{conf:.3f}**")
                    st.caption(f"True label you entered: {int(true_label)}")

                    try:
                        ts = log_prediction(predicted_digit=pred, true_label=int(true_label))
                        st.success(f"Logged to PostgreSQL at {ts}.")
                    except Exception as e:
                        st.error(
                            "Prediction computed, but logging to PostgreSQL failed. "
                            "Ensure Postgres is running and PG* environment variables are set."
                        )
                        st.exception(e)


if __name__ == "__main__":
    main()