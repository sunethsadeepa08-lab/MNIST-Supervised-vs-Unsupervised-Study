import gradio as gr
import cv2
import numpy as np
import tensorflow as tf
import joblib
from tensorflow.keras.datasets import mnist

# Load saved models
cnn_loaded = tf.keras.models.load_model('saved_models/mnist_cnn_model.keras')
pca_loaded = joblib.load('saved_models/mnist_pca50.pkl')
km_loaded = joblib.load('saved_models/mnist_kmeans_pca50.pkl')

# Load MNIST test set to compute cluster centroids & dominant digits
_, (X_test, y_test) = mnist.load_data()
X_test = X_test.astype('float32') / 255.0
X_test_pca50 = pca_loaded.transform(X_test.reshape(-1, 784))
km_labels = km_loaded.predict(X_test_pca50)

cluster_centroids = {}
cluster_dominant_digit = {}
for c in range(10):
    imgs_in_c = X_test[km_labels == c]
    cluster_centroids[c] = np.mean(imgs_in_c, axis=0)
    counts = np.bincount(y_test[km_labels == c])
    cluster_dominant_digit[c] = int(np.argmax(counts))

def preprocess_sketch(sketch_data):
    if sketch_data is None:
        return None
    img = sketch_data['composite'] if isinstance(sketch_data, dict) else sketch_data
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY if img.shape[2] == 4 else cv2.COLOR_RGB2GRAY)
    else:
        gray = img.copy()
    if np.mean(gray) > 127:
        gray = 255 - gray
    coords = cv2.findNonZero(gray)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        digit = gray[y:y+h, x:x+w]
        if w > h:
            new_w, new_h = 20, max(1, int(round(h * (20.0 / w))))
        else:
            new_h, new_w = 20, max(1, int(round(w * (20.0 / h))))
        digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((28, 28), dtype=np.uint8)
        pad_x, pad_y = (28 - new_w) // 2, (28 - new_h) // 2
        canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = digit_resized
    else:
        canvas = cv2.resize(gray, (28, 28))
    return canvas.astype('float32') / 255.0

def predict_and_cluster(sketch_data):
    processed = preprocess_sketch(sketch_data)
    if processed is None or np.max(processed) == 0:
        return {}, "Please draw a digit (0-9) on the sketchpad!", None, None
    probs = cnn_loaded.predict(processed.reshape(1, 28, 28, 1), verbose=0)[0]
    prob_dict = {f"Digit {i}": float(probs[i]) for i in range(10)}
    pred_digit = int(np.argmax(probs))

    pca_vec = pca_loaded.transform(processed.reshape(1, 784))
    assigned_cluster = int(km_loaded.predict(pca_vec)[0])
    dom_digit = cluster_dominant_digit[assigned_cluster]

    cluster_info = (
        f"### Unsupervised Clustering Result (PCA-50 + k-Means)\n"
        f"- **Assigned Cluster ID:** `Cluster {assigned_cluster}`\n"
        f"- **Dominant Digit in Cluster {assigned_cluster}:** `{dom_digit}`\n"
        f"- **Supervised CNN Prediction:** `{pred_digit}` ({probs[pred_digit]*100:.1f}% confidence)"
    )
    proc_disp = cv2.resize((processed * 255).astype(np.uint8), (140, 140), interpolation=cv2.INTER_NEAREST)
    cent_disp = cv2.resize((cluster_centroids[assigned_cluster] * 255).astype(np.uint8), (140, 140), interpolation=cv2.INTER_NEAREST)
    return prob_dict, cluster_info, proc_disp, cent_disp

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# EE5130: Supervised vs. Unsupervised Handwritten Digit Explorer")
    gr.Markdown("Draw any digit (`0`–`9`) on the left pad and click **Analyze Digit**.")
    with gr.Row():
        with gr.Column(scale=1):
            sketch = gr.Sketchpad(label="Draw a Digit (0-9)", type="numpy", image_mode="L")
            btn = gr.Button("Analyze Digit", variant="primary")
        with gr.Column(scale=1):
            label_out = gr.Label(num_top_classes=3, label="Supervised CNN Predictions")
            cluster_text = gr.Markdown("### Unsupervised Clustering Result\n*Waiting for input...*")
        with gr.Column(scale=1):
            proc_img_out = gr.Image(label="Preprocessed 28x28 Input", image_mode="L")
            cent_img_out = gr.Image(label="Assigned Cluster Mean Image (Centroid)", image_mode="L")
    btn.click(fn=predict_and_cluster, inputs=sketch, outputs=[label_out, cluster_text, proc_img_out, cent_img_out])

if __name__ == "__main__":
    demo.launch()
