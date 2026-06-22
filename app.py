from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from jose import JWTError, jwt
from datetime import datetime, timedelta
import uvicorn
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

# Import your database components
from database import SessionLocal, User, ScanHistory, get_password_hash, verify_password

# =========================
# 1. Configuration & Security
# =========================
app = FastAPI()

# JWT Config (Change SECRET_KEY for production)
SECRET_KEY = "FISHGUARD_DEEP_LEARNING_SECRET"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 120

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "FishGuard API is online"}

# Database Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# =========================
# 2. Model Loading [cite: 79-80]
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "resnet50_fish_final.keras")

if not os.path.exists(MODEL_PATH):
    print(f"❌ ERROR: Model file not found at {MODEL_PATH}")
    model = None
else:
    model = tf.keras.models.load_model(MODEL_PATH, safe_mode=False)
    print("✅ Local ResNet50 Model loaded successfully!")

# Data Mappings [cite: 106-126]
class_names = [
    'Angel Fish', 'Blue Tang', 'Electric Yellow Cichlid', 'Yellow Tang',
    'Green Zebra Fish','Black Sea Sprat', 'Gilt Head Bream', 'Horse Mackerel', 'Red Mullet', 
    'Red Sea Bream', 'Sea Bass', 'Shrimp',
    'Spot-banded Butterflyfish','Striped Red Mullet', 'Trout','Clown Fish',
    'Goldfish', 'Dwarf Gourami', 'Moorish Idol', 'Balloon Mollyfish',
    'Ribboned Sweetlips', 'Four Stripe Damselfish'
]

fish_status = {
    'Angel Fish': 'Safe', 'Blue Tang': 'Protected', 'Electric Yellow Cichlid': 'Safe',
    'Yellow Tang': 'Protected', 'Green Zebra Fish': 'Safe', 'Spot-banded Butterflyfish': 'Safe',
    'Clown Fish': 'Safe', 'Goldfish': 'Safe', 'Dwarf Gourami': 'Safe',
    'Moorish Idol': 'Endangered', 'Balloon Mollyfish': 'Safe',
    'Ribboned Sweetlips': 'Protected', 'Four Stripe Damselfish': 'Safe',
    'Black Sea Sprat': 'Safe', 'Gilt Head Bream': 'Safe', 'Horse Mackerel': 'Protected',
    'Red Mullet': 'Safe', 'Red Sea Bream': 'Protected', 'Sea Bass': 'Safe',
    'Shrimp': 'Safe', 'Striped Red Mullet': 'Safe', 'Trout': 'Safe'
}

# =========================
# 3. Authentication Endpoints [cite: 82-83]
# =========================

@app.post("/signup")
async def signup(user_data: dict, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user_data["email"]).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    hashed_pwd = get_password_hash(user_data["password"])
    new_user = User(email=user_data["email"], hashed_password=hashed_pwd)
    db.add(new_user)
    db.commit()
    return {"message": "Signup successful"}

@app.post("/login")
async def login(user_data: dict, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == user_data["email"]).first()
    if not user or not verify_password(user_data["password"], user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    
    token_data = {"sub": user.email, "id": user.id}
    token = jwt.encode(token_data, SECRET_KEY, algorithm=ALGORITHM)
    return {"access_token": token, "token_type": "bearer"}

# =========================
# 4. Identification & Persistence [cite: 65-73, 89-91]
# =========================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...), 
    token: str = None, # Make optional for now, or use Header()
    db: Session = Depends(get_db)
):
    if model is None:
        return {"error": "Model not loaded"}

    # 1. Preprocessing [cite: 66, 85-87]
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))
    img_array = np.array(image)
    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    # 2. Inference [cite: 48, 67-68]
    preds = model.predict(img_array)
    idx = np.argmax(preds)
    raw_confidence = float(preds[0][idx])
    
    # 3. Threshold Logic (70%) 
    THRESHOLD = 0.70 
    
    if raw_confidence < THRESHOLD:
        return {
            "species": "Unknown Species",
            "confidence": round(raw_confidence * 100, 2),
            "status": "N/A",
            "identified": False
        }

    species = class_names[idx]
    status_label = fish_status.get(species, "Unknown")
    display_conf = round(raw_confidence * 100, 2)

    # 4. Persistence (Save to User History if logged in) [cite: 72]
    if token:
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            user_id = payload.get("id")
            
            if user_id: # Ensure user_id exists before saving
                new_scan = ScanHistory(
                    species_name=species,
                    confidence=display_conf,
                    iucn_status=status_label,
                    user_id=int(user_id) # Convert to int for safety
                )
                db.add(new_scan)
                db.commit()
                print(f"✅ Scan saved for user {user_id}") # Debugging line
        except JWTError:
            print("❌ Invalid Token - Scan not saved")

    return {
        "species": species,
        "confidence": display_conf,
        "status": status_label,
        "identified": True
    }

@app.get("/history")
async def get_history(token: str, db: Session = Depends(get_db)):
    try:
        # Decode the token to find out which user is asking
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("id")
        
        # Fetch all scans for this user, newest first
        history = db.query(ScanHistory).filter(ScanHistory.user_id == user_id).order_by(ScanHistory.id.desc()).all()
        return history
    except JWTError:
        raise HTTPException(status_code=401, detail="Session expired. Please login again.")
    
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)