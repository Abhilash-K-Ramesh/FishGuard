from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, create_engine
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
from passlib.context import CryptContext

# 1. Database Configuration
# This creates a file named 'fishguard.db' in your project root
SQLALCHEMY_DATABASE_URL = "sqlite:///./fishguard.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# 2. Security Configuration for Password Hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# 3. User Table Model
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    
    # Relationship to link scans to a specific user
    scans = relationship("ScanHistory", back_populates="owner")

# 4. Scan History Table Model
class ScanHistory(Base):
    __tablename__ = "scan_history"

    id = Column(Integer, primary_key=True, index=True)
    species_name = Column(String, index=True)
    confidence = Column(Float)
    iucn_status = Column(String)
    timestamp = Column(DateTime, default=datetime.utcnow)
    user_id = Column(Integer, ForeignKey("users.id"))

    owner = relationship("User", back_populates="scans")

# 5. Helper Functions for Auth
def get_password_hash(password):
    return pwd_context.hash(password)

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

# 6. Database Initialization
def init_db():
    Base.metadata.create_all(bind=engine)

if __name__ == "__main__":
    # Running this script directly will initialize the database file
    print("Initializing FishGuard Database...")
    init_db()
    print("Database 'fishguard.db' created successfully.")