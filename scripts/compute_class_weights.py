import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from preprocess_and_load import train_generator

# Get class indices
class_indices = train_generator.class_indices
print("Class indices:", class_indices)

# Get labels for all training samples
labels = train_generator.classes

# Compute class weights
weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)

# Convert to dictionary
class_weights_dict = dict(enumerate(weights))

print("\nComputed Class Weights:")
for k, v in class_weights_dict.items():
    print(f"Class {k}: weight {v:.2f}")
