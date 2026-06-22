import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input

# ===========================
# Paths
# ===========================
BASE_DIR = r"C:\Users\USER\Downloads\final project"

TRAIN_DIR = os.path.join(BASE_DIR, "dataset_final", "train")
VAL_DIR   = os.path.join(BASE_DIR, "dataset_final", "validation")
TEST_DIR  = os.path.join(BASE_DIR, "dataset_final", "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16   # smaller batch for CPU

# ===========================
# ImageDataGenerators
# ===========================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

val_test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

# ===========================
# Generators
# ===========================
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

validation_generator = val_test_datagen.flow_from_directory(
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

print("✅ Preprocessing ready")
print("Classes:", train_generator.class_indices)
