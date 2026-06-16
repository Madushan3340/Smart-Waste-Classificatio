import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️", layout="centered")
st.title("♻️ Smart Waste Classification System")
st.write("Upload an image of waste to instantly classify it into one of 8 categories using AI.")

# ==========================================
# 2. LOAD MODEL & CLASS NAMES
# ==========================================
# st.cache_resource ensures the model only loads once, keeping the app fast
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('waste_classifier_model.keras')

model = load_model()

# Load the class names mapping
with open('class_names.json', 'r') as f:
    class_dict = json.load(f)
    # Convert dictionary values to a list in the correct order
    class_names = [class_dict[str(i)] for i in range(len(class_dict))]

# ==========================================
# 3. FILE UPLOADER UI
# ==========================================
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    st.write("Processing image...")
    
    # ==========================================
# 4. PREPROCESS & PREDICT
    # ==========================================
    # Resize image to match MobileNetV2 input shape (224, 224)
    # Convert to RGB in case a PNG with an alpha channel (RGBA) is uploaded
    img_resized = image.convert('RGB').resize((224, 224))
    
    # Convert image to numpy array and add batch dimension
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Apply MobileNetV2 specific preprocessing
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    # Get predictions
    predictions = model.predict(img_array)[0] # Extract the first batch result
    
    # Identify the highest probability
    max_index = np.argmax(predictions)
    predicted_class = class_names[max_index]
    confidence = predictions[max_index] * 100
    
    # ==========================================
    # 5. DISPLAY RESULTS
    # ==========================================
    st.divider()
    st.subheader(f"🧠 Prediction: **{predicted_class}**")
    st.progress(int(confidence))
    st.write(f"**Confidence:** {confidence:.2f}%")
    
    # Display probabilities for all classes using a neat dictionary and Streamlit bar chart
    st.divider()
    st.subheader("📊 Probabilities for All Classes")
    
    # Create a dictionary of all classes and their probabilities
    prob_dict = {class_names[i]: float(predictions[i] * 100) for i in range(len(class_names))}
    
    # Sort dictionary by probability for better visualization
    sorted_probs = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))
    
    # Display as a bar chart (Streamlit handles dictionaries automatically)
    st.bar_chart(sorted_probs)