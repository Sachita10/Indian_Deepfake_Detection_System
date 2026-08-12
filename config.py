import os
from urllib.parse import quote_plus
from dotenv import load_dotenv

load_dotenv()

MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = os.getenv("MYSQL_PORT", "3306")
MYSQL_DATABASE = os.getenv(
    "MYSQL_DATABASE",
    "indian_deepfake_detection"
)

MYSQL_USER = quote_plus(
    os.getenv("MYSQL_USER", "root")
)

MYSQL_PASSWORD = quote_plus(
    os.getenv("MYSQL_PASSWORD", "Raghav@11")
)

DATABASE_URI = (
    f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
)

class Config:
    SECRET_KEY = os.getenv(
        "FLASK_SECRET_KEY",
        "indian-deepfake-detection-secret-2026"
    )

    SQLALCHEMY_DATABASE_URI = DATABASE_URI
    SQLALCHEMY_TRACK_MODIFICATIONS = False