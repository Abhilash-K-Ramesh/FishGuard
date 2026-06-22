import os
import numpy as np
import json
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# ===========================
# 1️⃣ Paths (Windows-safe)
# ===========================
BASE_DIR = r"C:\Users\USER\Downloads\FishGuard - Copy"

TRAIN_DIR = os.path.join(BASE_DIR, "dataset_final", "train")
VAL_DIR   = os.path.join(BASE_DIR, "dataset_final", "validation")
TEST_DIR  = os.path.join(BASE_DIR, "dataset_final", "test")
SAVE_DIR  = os.path.join(BASE_DIR, "saved_models")

os.makedirs(SAVE_DIR, exist_ok=True)

# Verify paths
for p in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    print("Checking:", p, "->", os.path.exists(p))
    if not os.path.exists(p):
        raise FileNotFoundError(f"Dataset path not found: {p}")

# ===========================
# 2️⃣ Image Data Generators (ResNet50)
# ===========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

CLASS_MAP_PATH = os.path.join("saved_models", "class_indices.json")

os.makedirs("saved_models", exist_ok=True)

with open(CLASS_MAP_PATH, "w") as f:
    json.dump(train_generator.class_indices, f, indent=4)

print("✅ Class mapping saved:")
print(train_generator.class_indices)

val_generator = val_test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_generator = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = train_generator.num_classes
print("Number of classes:", NUM_CLASSES)

# ===========================
# 3️⃣ Compute Class Weights (Strategy 1)
# ===========================
y_train = train_generator.classes

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(enumerate(class_weights))

print("\nClass Weights:")
for k, v in class_weights.items():
    print(f"Class {k}: {v:.2f}")

# ===========================
# 4️⃣ Build ResNet50 Model
# ===========================
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze base model
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===========================
# 5️⃣ Callbacks
# ===========================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath=os.path.join(SAVE_DIR, "resnet50_best.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ===========================
# 6️⃣ Train Model
# ===========================
EPOCHS = 25

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[early_stop, checkpoint]
)

# ===========================
# 7️⃣ Evaluate on Test Set
# ===========================
test_loss, test_acc = model.evaluate(test_generator)
print(f"\n✅ Test Accuracy: {test_acc:.4f}")
print(f"✅ Test Loss: {test_loss:.4f}")

# ===========================
# 8️⃣ Save Final Model
# ===========================
final_model_path = os.path.join(SAVE_DIR, "resnet50_fish_final.keras")
model.save(final_model_path)

print("\n🎉 Training complete!")
print(f"Best model saved at: {os.path.join(SAVE_DIR, 'resnet50_best.keras')}")
print(f"Final model saved at: {final_model_path}")
