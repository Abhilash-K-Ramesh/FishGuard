from tensorflow.keras.models import load_model
from preprocess_and_load import test_generator

model = load_model("../saved_models/fish_cnn_model.h5")

test_loss, test_acc = model.evaluate(test_generator)
print("Test Accuracy:", test_acc)
