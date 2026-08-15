# FishGuard 🐠

FishGuard is a fish species identification app. Upload a photo of a fish and it tells you the species and its conservation status (Safe / Protected / Endangered), using a ResNet50 deep learning model trained on 22 fish species. Registered users get their scan history saved automatically.

## Features

- **Species identification** from an uploaded image, via a ResNet50-based image classifier
- **Confidence threshold** — predictions below 70% confidence are returned as "Unknown Species" instead of a low-confidence guess
- **Conservation status lookup** — each identified species is mapped to a status (Safe, Protected, or Endangered)
- **User accounts** — signup/login with hashed passwords and JWT-based sessions
- **Scan history** — logged-in users' past identifications are saved and retrievable

## Tech Stack

**Backend**
- FastAPI (Python)
- TensorFlow / Keras (ResNet50 transfer learning)
- SQLAlchemy + SQLite
- `passlib` (bcrypt) for password hashing, `python-jose` for JWT auth

**Frontend**
- React (`react-router-dom`)

**Model training**
- TensorFlow/Keras, scikit-learn (class weighting), Pillow, NumPy

## Project Structure

```
FishGuard/
├── app.py                     # FastAPI backend: auth, /predict, /history endpoints
├── database.py                 # SQLAlchemy models (User, ScanHistory) + DB setup
├── augment_small_classes.py    # Balances the dataset by augmenting under-represented classes
├── fisheslist.txt              # List of the 22 supported fish species
├── fishguard.db                # SQLite database (users + scan history)
├── requirements.txt            # Python dependencies
├── package.json                # Frontend dependency (react-router-dom)
├── assets/                     # Static assets (e.g. background image)
├── frontend/                   # React frontend
└── scripts/                    # Model development & training pipeline
    ├── base_cnn.py              # Baseline CNN trained from scratch (for comparison)
    ├── cnn_model.py              # ResNet50 transfer-learning model definition
    ├── preprocess_and_load.py    # Data loading & augmentation (ImageDataGenerator)
    ├── compute_class_weights.py  # Computes balanced class weights for imbalanced data
    ├── augment_classes.py        # Offline augmentation to balance dataset folders
    ├── train_model.py            # Full training run (ResNet50, early stopping, checkpoints)
    └── evaluate_model.py         # Evaluates a saved model on the test set
```

## How It Works

1. **Data preparation** — images for 22 fish species are organized into `dataset_final/train`, `validation`, and `test` folders. Under-represented classes are balanced by generating augmented images (rotation, shifts, zoom, flips) until every class reaches a target count (1,000 images/class).
2. **Model training** — a ResNet50 backbone pretrained on ImageNet is used for transfer learning: the base is frozen, and a custom head (`GlobalAveragePooling2D → Dense(512, relu) → Dropout(0.5) → Dense(softmax)`) is trained on top. Class weights are computed to further offset any remaining imbalance. Training uses early stopping and checkpointing, and the best model is saved as `saved_models/resnet50_fish_final.keras`.
3. **Serving predictions** — the FastAPI backend loads the trained model at startup. On `/predict`, an uploaded image is resized to 224×224, preprocessed with `resnet50.preprocess_input`, and passed through the model. If the top prediction's confidence is below 70%, the result is reported as "Unknown Species."
4. **Auth & history** — users sign up and log in via hashed passwords and JWTs. If a valid token is included with a prediction request, the scan (species, confidence, status, timestamp) is saved to that user's history in SQLite.

## Supported Species

Angel Fish, Blue Tang, Electric Yellow Cichlid, Yellow Tang, Green Zebra Fish, Black Sea Sprat, Gilt Head Bream, Horse Mackerel, Red Mullet, Red Sea Bream, Sea Bass, Shrimp, Spot-banded Butterflyfish, Striped Red Mullet, Trout, Clown Fish, Goldfish, Dwarf Gourami, Moorish Idol, Balloon Mollyfish, Ribboned Sweetlips, Four Stripe Damselfish

## Getting Started

### Backend

```bash
# Install dependencies
pip install -r requirements.txt

# Initialize the database (creates fishguard.db)
python database.py

# Run the API server
python app.py
```

The API will be available at `http://localhost:8000`.

### Frontend

```bash
cd frontend
npm install
npm start
```

### Training the model (optional)

If you want to retrain the model on your own dataset:

```bash
# Balance the dataset by augmenting under-represented classes
python augment_small_classes.py

# Train the ResNet50 model
python scripts/train_model.py

# Evaluate on the test set
python scripts/evaluate_model.py
```

> Note: `scripts/train_model.py` and `scripts/preprocess_and_load.py` currently use hardcoded local paths for the dataset — update `BASE_DIR` to match your own environment before running.

## API Endpoints

| Method | Endpoint    | Description                                             |
|--------|-------------|-----------------------------------------------------------|
| GET    | `/`         | Health check                                              |
| POST   | `/signup`   | Create a new user account                                 |
| POST   | `/login`    | Log in and receive a JWT access token                     |
| POST   | `/predict`  | Upload an image and get a species prediction              |
| GET    | `/history`  | Get a logged-in user's past scans (requires token)         |

## Notes

- The `SECRET_KEY` used for JWT signing in `app.py` is currently hardcoded for development — replace it with an environment variable before deploying.
- `fishguard.db` is included in the repo for convenience during development; consider excluding it from version control going forward.
- Conservation statuses are manually curated in `app.py` rather than pulled from a live data source (e.g. IUCN Red List API).
