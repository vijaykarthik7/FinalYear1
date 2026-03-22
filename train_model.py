import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report

# -------- PATH --------
train_dir = "dataset/train"
test_dir = "dataset/test"

# -------- SETTINGS --------
img_size = (64, 64)
batch_size = 32
epochs = 3

# -------- CHECK DATA --------
print("\nChecking dataset...\n")

for folder in [
    "dataset/train/drowsy", "dataset/train/non drowsy",
    "dataset/test/drowsy", "dataset/test/non drowsy"
]:
    print(folder, "->", len(os.listdir(folder)))

# -------- PREPROCESS --------
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.15,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)

test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)

print("\nClass indices:", train_data.class_indices)

# -------- MODEL --------
model = Sequential([
    Input(shape=(64, 64, 3)),

    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -------- EARLY STOP --------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=2,
    restore_best_weights=True
)

# -------- TRAIN --------
history = model.fit(
    train_data,
    epochs=epochs,
    validation_data=test_data,
    callbacks=[early_stop]
)

# -------- SAVE --------
model.save("drowsiness_model.h5")

# -------- ACCURACY GRAPH --------
plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Accuracy Graph")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# -------- CONFUSION MATRIX --------
y_pred = model.predict(test_data)
y_pred = (y_pred > 0.5).astype(int).reshape(-1)

cm = confusion_matrix(test_data.classes, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -------- CLASSIFICATION REPORT --------
print("\nClassification Report:\n")
print(classification_report(test_data.classes, y_pred))