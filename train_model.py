"""
Train script for Cat vs Dog CNN classifier.
Run this LOCALLY (needs the Kaggle 'cat-and-dog' dataset extracted) to produce:
  cat_dog_model.keras
This file then gets committed to GitHub along with app.py.

Folder structure expected (after extracting the Kaggle zip):
  training_set/training_set/cats, training_set/training_set/dogs
  test_set/test_set/cats, test_set/test_set/dogs
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import BatchNormalization, Dropout, Dense, Conv2D, MaxPooling2D, Flatten
from keras.models import Sequential

# ---- 1. Load data ----
train_ds = keras.utils.image_dataset_from_directory(
    directory="training_set/training_set",
    labels="inferred",
    label_mode="int",
    batch_size=32,
    image_size=(256, 256),
)

validation_ds = keras.utils.image_dataset_from_directory(
    directory="test_set/test_set",
    labels="inferred",
    label_mode="int",
    batch_size=32,
    image_size=(256, 256),
)

# IMPORTANT: note down class order for app.py (0 = ?, 1 = ?)
print("Class names:", train_ds.class_names)  # e.g. ['cats', 'dogs']

# ---- 2. Normalize ----
def process(image, label):
    image = tf.cast(image / 255.0, tf.float32)
    return image, label

train_ds = train_ds.map(process)
validation_ds = validation_ds.map(process)

# ---- 3. Build CNN ----
model = Sequential()

model.add(Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu", input_shape=(256, 256, 3)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2), strides=2, padding="valid"))

model.add(Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2), strides=2, padding="valid"))

model.add(Conv2D(128, kernel_size=(3, 3), padding="same", activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2), strides=2, padding="valid"))

model.add(Conv2D(256, kernel_size=(3, 3), padding="same", activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2), strides=2, padding="valid"))

model.add(Flatten())
model.add(Dense(128, activation="relu"))
model.add(BatchNormalization())
model.add(Dropout(0.2))
model.add(Dense(1, activation="sigmoid"))

model.summary()

# ---- 4. Train ----
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(train_ds, epochs=10, validation_data=validation_ds, verbose=1)

# ---- 5. Save (use .keras format — recommended over .h5) ----
model.save("cat_dog_model.keras")
print("Saved: cat_dog_model.keras")
