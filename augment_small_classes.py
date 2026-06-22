import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import numpy as np

# =========================
# 1. Configuration
# =========================
DATASET_PATH = "dataset_final/train" 
TARGET_COUNT = 1000  # Matches your already balanced classes

datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# =========================
# 2. Execution Logic
# =========================
classes = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]

# Sorting helps you see the progress from class_0 to class_21 clearly
classes.sort()

for fish_class in classes:
    class_path = os.path.join(DATASET_PATH, fish_class)
    current_images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    num_current = len(current_images)
    
    # This logic automatically skips your balanced classes (0-12)
    if num_current < TARGET_COUNT:
        print(f"🔄 Augmenting {fish_class}: {num_current} -> {TARGET_COUNT}")
        num_needed = TARGET_COUNT - num_current
        
        count = 0
        while count < num_needed:
            img_name = np.random.choice(current_images)
            img = load_img(os.path.join(class_path, img_name))
            x = img_to_array(img)
            x = x.reshape((1,) + x.shape)
            
            for batch in datagen.flow(x, batch_size=1, 
                                      save_to_dir=class_path, 
                                      save_prefix='aug', 
                                      save_format='png'):
                count += 1
                if count >= num_needed:
                    break
    else:
        # This will show for classes 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
        print(f"✅ {fish_class} already balanced ({num_current} images). Skipping.")

print("\n✨ Final Balance Complete! All 22 classes are now at 1,000 images.")