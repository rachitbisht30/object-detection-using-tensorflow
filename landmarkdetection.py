# Generated from: landmarkdetection.ipynb
# Converted at: 2026-02-07T13:50:14.167Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import LabelEncoder
from PIL import Image

# Set the path to your images folder
IMAGE_FOLDER = "./img/"

# Get all image files in the folder
image_files = [f for f in os.listdir(IMAGE_FOLDER) if f.endswith(('.jpg', '.jpeg', '.png'))]
print(f"Found {len(image_files)} images: {image_files}")

# Create a simple dataframe
image_data = []
for img_file in image_files:
    # Extract a simple label from filename (first word before any special characters)
    label = img_file.split('_')[0].split('.')[0]
    image_data.append({"filename": img_file, "label": label})

df = pd.DataFrame(image_data)
print("Image data:")
print(df)

# Encode labels
label_encoder = LabelEncoder()
df['label_encoded'] = label_encoder.fit_transform(df['label'])

# Display sample images
plt.figure(figsize=(15, 5))
for i, (idx, row) in enumerate(df.iterrows()):
    img_path = os.path.join(IMAGE_FOLDER, row['filename'])
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    plt.subplot(1, len(df), i+1)
    plt.imshow(img_rgb)
    plt.title(f"{row['label']}\n{row['filename']}")
    plt.axis('off')

plt.tight_layout()
plt.show()

# Image dimensions
IMG_HEIGHT, IMG_WIDTH = 224, 224

# Function to load and preprocess images
def load_and_preprocess_image(image_path, label):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = tf.cast(img, tf.float32) / 255.0  # Normalize to [0,1]
    return img, label

# Prepare dataset
image_paths = [os.path.join(IMAGE_FOLDER, f) for f in df['filename']]
labels = df['label_encoded'].values

# With only 4 images, we'll use all for training and skip validation
train_dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
train_dataset = train_dataset.map(load_and_preprocess_image)
train_dataset = train_dataset.batch(4)  # Use all images in one batch

print(f"Training samples: {len(image_paths)}")

# Create a simple CNN model
def create_model(num_classes):
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# Create and compile model
num_classes = len(df['label'].unique())
model = create_model(num_classes)
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train the model
print("Training model...")
history = model.fit(
    train_dataset.repeat(10),  # Repeat the dataset to get more training steps
    epochs=20,
    steps_per_epoch=5,  # 5 steps per epoch
    verbose=1
)

# Make predictions
predictions = model.predict(train_dataset)
predicted_classes = np.argmax(predictions, axis=1)

# Display results
plt.figure(figsize=(15, 5))
for i, (idx, row) in enumerate(df.iterrows()):
    img_path = os.path.join(IMAGE_FOLDER, row['filename'])
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    true_label = row['label']
    pred_label = label_encoder.inverse_transform([predicted_classes[i]])[0]
    confidence = predictions[i][predicted_classes[i]]
    
    plt.subplot(1, len(df), i+1)
    plt.imshow(img_rgb)
    plt.title(f"True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}")
    plt.axis('off')

plt.tight_layout()
plt.show()

# Save the model
model.save('image_classifier.h5')
print("Model saved as image_classifier.h5")

# Save the label encoder
import joblib
joblib.dump(label_encoder, 'label_encoder.pkl')
print("Label encoder saved as label_encoder.pkl")

# Function to predict a new image
def predict_image(image_path):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = tf.cast(img, tf.float32) / 255.0
    img = tf.expand_dims(img, axis=0)  # Add batch dimension
    
    prediction = model.predict(img)
    pred_class = np.argmax(prediction[0])
    confidence = prediction[0][pred_class]
    label = label_encoder.inverse_transform([pred_class])[0]
    
    return label, confidence

# Test prediction on each image
print("\nIndividual predictions:")
for img_file in image_files:
    img_path = os.path.join(IMAGE_FOLDER, img_file)
    label, confidence = predict_image(img_path)
    print(f"{img_file}: {label} (confidence: {confidence:.2f})")