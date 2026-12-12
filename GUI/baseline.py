import numpy as np
import tensorflow as tf


class BaselineModel:
    LABELS = {0: "Negative", 1: "Positive"}

    def __init__(self, model_path: str = "../Simple/models/lstm_model.keras"):
        self.model = tf.keras.models.load_model(model_path)

    def predict(self, review: str, aspect: str = "") -> dict:
        review = review.strip()
        aspect = aspect.strip()

        model_input = f"{review} [SEP] {aspect}" if aspect else review
        input_tensor = tf.constant([model_input], dtype=tf.string)

        proba = self.model.predict(input_tensor, verbose=0)[0]
        pred_idx = int(np.argmax(proba))

        return {
            "polarity": self.LABELS[pred_idx],
            "confidence": round(float(proba[pred_idx]) * 100, 2),
            "probabilities": {
                "Negative": round(float(proba[0]) * 100, 2),
                "Positive": round(float(proba[1]) * 100, 2),
            },
        }