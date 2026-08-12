# ============================================================
# DATABASE MANAGEMENT MODULE (SQLAlchemy / MySQL ORM Helpers)
# Indian Deepfake Detection System
#
# Helper wrappers around SQLAlchemy User and Analysis models
# to maintain compatibility with Flask routes and views.
# ============================================================

import json
from typing import Any, Dict, List, Optional
from models import db, User, Analysis


from sqlalchemy import text, inspect


def ensure_analysis_columns() -> None:
    """
    Check if missing columns exist in the 'analyses' table and add them safely.
    """
    try:
        inspector = inspect(db.engine)
        if "analyses" in inspector.get_table_names():
            columns = [col["name"] for col in inspector.get_columns("analyses")]
            with db.engine.begin() as conn:
                if "architecture" not in columns:
                    conn.execute(text("ALTER TABLE analyses ADD COLUMN architecture VARCHAR(100) NULL"))
                if "selected_model" not in columns:
                    conn.execute(text("ALTER TABLE analyses ADD COLUMN selected_model VARCHAR(100) NULL"))
                if "training_sequence" not in columns:
                    conn.execute(text("ALTER TABLE analyses ADD COLUMN training_sequence TEXT NULL"))
                if "checkpoint_filename" not in columns:
                    conn.execute(text("ALTER TABLE analyses ADD COLUMN checkpoint_filename VARCHAR(255) NULL"))
    except Exception as e:
        print(f"[Database Schema Migration Note]: {e}")


def init_db() -> None:
    """
    Initialize SQLAlchemy database tables for users and analyses.
    Can be run within a Flask app context.
    """
    db.create_all()
    ensure_analysis_columns()


# ============================================================
# USER MANAGEMENT FUNCTIONS
# ============================================================

def create_user(
    username: str,
    email: str,
    password_hash: str,
    full_name: Optional[str] = None,
) -> Optional[int]:
    """
    Create a new user using SQLAlchemy ORM.
    Returns user_id if successful, or None if username/email already exists.
    """
    existing_user = User.query.filter(
        (User.username == username.strip()) | (User.email == email.strip().lower())
    ).first()
    if existing_user:
        return None

    try:
        user = User(
            full_name=full_name or username.strip(),
            username=username.strip(),
            email=email.strip().lower(),
            password_hash=password_hash,
        )
        db.session.add(user)
        db.session.commit()
        return user.id
    except Exception:
        db.session.rollback()
        return None


def get_user_by_username(username: str) -> Optional[Dict[str, Any]]:
    """
    Fetch user by username or email.
    Returns a dictionary representing the user record or None.
    """
    query_str = username.strip().lower()
    user = User.query.filter(
        (User.username == username.strip()) | (User.email == query_str)
    ).first()
    if not user:
        return None
    return {
        "id": user.id,
        "username": user.username or user.email,
        "email": user.email,
        "password_hash": user.password_hash,
        "full_name": user.full_name,
        "is_active": user.is_active,
    }


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """
    Fetch user by user_id.
    """
    user = db.session.get(User, user_id)
    if not user:
        return None
    return {
        "id": user.id,
        "username": user.username or user.email,
        "email": user.email,
        "password_hash": user.password_hash,
        "full_name": user.full_name,
        "is_active": user.is_active,
    }


# ============================================================
# ANALYSIS MANAGEMENT FUNCTIONS
# ============================================================

def save_analysis(
    analysis_id: str,
    user_id: int,
    input_type: str,
    filename: str,
    media_path: str,
    prediction: str,
    confidence: float,
    dataset_name: str,
    explainability: str,
    report_path: Optional[str],
    report_filename: Optional[str],
    result_data: Dict[str, Any],
    status: str = "completed",
) -> None:
    """
    Save a user analysis record and its complete result dictionary as JSON using SQLAlchemy ORM.
    """
    result_json = json.dumps(result_data, ensure_ascii=False)
    gradcam_path = result_data.get("gradcam_image") if isinstance(result_data, dict) else None

    architecture = result_data.get("architecture") if isinstance(result_data, dict) else None
    selected_model = result_data.get("selected_model") if isinstance(result_data, dict) else None
    training_sequence = result_data.get("training_sequence") if isinstance(result_data, dict) else None
    checkpoint_filename = result_data.get("checkpoint_filename") if isinstance(result_data, dict) else None

    analysis = Analysis(
        analysis_id=analysis_id,
        user_id=user_id,
        original_filename=filename,
        stored_filename=report_filename,
        media_type=input_type,
        prediction=prediction,
        confidence=float(confidence),
        upload_path=media_path,
        gradcam_path=gradcam_path,
        report_path=report_path,
        status=status,
        architecture=architecture,
        selected_model=selected_model,
        training_sequence=training_sequence,
        checkpoint_filename=checkpoint_filename,
        result_json=result_json,
    )
    try:
        db.session.add(analysis)
        db.session.commit()
    except Exception as err:
        db.session.rollback()
        print(f"[Database Error] Failed to save analysis record {analysis_id}: {err}")


def get_user_analyses(user_id: int) -> List[Dict[str, Any]]:
    """
    Fetch all analysis records belonging to a user, sorted by most recent first.
    """
    analyses = (
        Analysis.query.filter_by(user_id=user_id)
        .order_by(Analysis.created_at.desc())
        .all()
    )
    result_list = []
    for a in analyses:
        result_list.append({
            "id": a.analysis_id,
            "user_id": a.user_id,
            "input_type": a.media_type,
            "filename": a.original_filename,
            "media_path": a.upload_path,
            "prediction": a.prediction,
            "confidence": a.confidence,
            "dataset_name": "Indian Dataset + HAV Dataset",
            "explainability": "Grad-CAM + Forensic Report",
            "report_path": a.report_path,
            "report_filename": a.stored_filename,
            "created_at": a.created_at.strftime("%Y-%m-%d %H:%M:%S") if a.created_at else "",
            "status": a.status,
        })
    return result_list


def get_analysis_by_id(analysis_id: str, user_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """
    Fetch a single analysis record by its UUID analysis_id, optionally enforcing user ownership.
    """
    query = Analysis.query.filter_by(analysis_id=analysis_id)
    if user_id is not None:
        query = query.filter_by(user_id=user_id)
    a = query.first()
    if not a:
        return None

    data = {
        "id": a.analysis_id,
        "user_id": a.user_id,
        "input_type": a.media_type,
        "filename": a.original_filename,
        "media_path": a.upload_path,
        "prediction": a.prediction,
        "confidence": a.confidence,
        "dataset_name": "Indian Dataset + HAV Dataset",
        "explainability": "Grad-CAM + Forensic Report",
        "report_path": a.report_path,
        "report_filename": a.stored_filename,
        "created_at": a.created_at.strftime("%Y-%m-%d %H:%M:%S") if a.created_at else "",
        "status": a.status,
    }
    if a.result_json:
        try:
            data["result_dict"] = json.loads(a.result_json)
        except Exception:
            data["result_dict"] = {}
    else:
        data["result_dict"] = {}
    return data


def delete_analysis(analysis_id: str, user_id: int) -> bool:
    """
    Delete an analysis record if owned by the user.
    """
    a = Analysis.query.filter_by(analysis_id=analysis_id, user_id=user_id).first()
    if not a:
        return False
    db.session.delete(a)
    db.session.commit()
    return True
