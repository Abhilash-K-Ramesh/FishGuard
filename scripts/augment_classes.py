import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from shutil import copyfile

SOURCE_DIR = "../dataset_final/train"
AUGMENTED_DIR = "../dataset_augmented/train"

TARGET_SIZE = 150
IMG_HEIGHT, IMG_WIDTH = 128, 128

datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.9, 1.1]
)

os.makedirs(AUGMENTED_DIR, exist_ok=True)

for class_name in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg','.png'))]
    current_count = len(images)

    save_class_path = os.path.join(AUGMENTED_DIR, class_name)
    os.makedirs(save_class_path, exist_ok=True)

    # Copy original images
    for img_file in images:
        src = os.path.join(class_path, img_file)
        dst = os.path.join(save_class_path, img_file)
        if not os.path.exists(dst):
            copyfile(src, dst)

    if current_count >= TARGET_SIZE:
        continue

    augment_count = TARGET_SIZE - current_count
    print(f"Augmenting {class_name}: {augment_count} images")

    i = 0
    while i < augment_count:
        for img_file in images:
            img_path = os.path.join(class_path, img_file)
            img = load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
            x = img_to_array(img).reshape((1,) + (IMG_HEIGHT, IMG_WIDTH, 3))
            for batch in datagen.flow(x, batch_size=1, save_to_dir=save_class_path,
                                      save_prefix='aug', save_format='jpg'):
                i += 1
                if i >= augment_count:
                    break
            if i >= augment_count:
                break

print("✅ Augmentation complete for all classes")
