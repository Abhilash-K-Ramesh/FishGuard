import tensorflow as tf
from tensorflow.keras import layers, models

def build_base_cnn(num_classes=22):
    """
    Implements a traditional Sequential CNN architecture.
    This model starts with random weights and lacks residual connections.
    """
    model = models.Sequential([
        # Layer 1: Initial Feature Extraction
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.MaxPooling2D((2, 2)),

        # Layer 2: Increasing Depth
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Layer 3: Complex Pattern Recognition
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Transition to Classification Head
        layers.Flatten(),

        # Fully Connected Layers
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5), # Regularization to prevent overfitting
        
        # Output Layer: Softmax for 22 classes
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Initialize and show summary for your PPT
base_model = build_base_cnn()
base_model.summary()