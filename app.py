from functools import wraps
from flask import (
    Flask,
    render_template,
    request,
    send_from_directory,
    abort,
    session,
    redirect,
    url_for,
    flash,
)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

import os
import uuid
import queue
import threading
from pathlib import Path

from utils.preprocess import preprocess_efficientnet, preprocess_xception

from utils.predictor import (
    predict_with_model,
    get_model,
    get_model_info,
    MODEL_CONFIG,
)

from utils.gradcam import generate_gradcam
from utils.video_processor import process_video
from utils.report_generator import generate_report
from utils.region_analyzer import analyze_regions
from utils.forensic_reason import generate_forensic_reason
from utils.db import (
    init_db,
    create_user,
    get_user_by_username,
    get_user_by_id,
    save_analysis,
    get_user_analyses,
    get_analysis_by_id,
    delete_analysis,
)


from flask_migrate import Migrate
from models import db, User
from flask_login import (
    LoginManager,
    login_user,
    logout_user,
    login_required,
    current_user,
)

# ============================================================
# FLASK APPLICATION
# ============================================================


app = Flask(__name__)

app.config.from_object("config.Config")

db.init_app(app)
migrate = Migrate(app, db)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to continue."
login_manager.login_message_category = "warning"


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


with app.app_context():
    try:
        init_db()
    except Exception as e:
        print(f"[Database Note] Could not auto-initialize DB: {e}")


@app.before_request
def require_login_for_protected_routes():
    public_endpoints = {
        "login",
        "register",
        "about",
        "methodology",
        "static"
    }

    if not current_user.is_authenticated:
        if request.path.startswith(("/static/uploads/", "/static/gradcam/", "/static/reports/", "/static/frames/")):
            return redirect(url_for("login"))

        if (
            request.endpoint
            and request.endpoint not in public_endpoints
        ):
            return redirect(url_for("login"))


@app.after_request
def add_no_cache_headers(response):
    if request.endpoint in {
        "home",
        "predict",
        "analysis_result",
        "view_analysis",
        "my_analyses",
        "download_report",
        "serve_analysis_file",
        "serve_uploaded_media",
        "serve_gradcam_media",
        "serve_frame_media",
        "delete_analysis_route",
    } or (current_user.is_authenticated and request.endpoint != "static"):
        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate, max-age=0, private"
        )
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"

    return response


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

UPLOAD_FOLDER = Path("static/uploads")
REPORT_FOLDER = Path("static/reports")

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["REPORT_FOLDER"] = str(REPORT_FOLDER)

# Optional upload-size limit: 500 MB
app.config["MAX_CONTENT_LENGTH"] = (
    500 * 1024 * 1024
)

UPLOAD_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)
REPORT_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SUPPORTED FILE TYPES
# ============================================================

ALLOWED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def get_file_extension(
    filename: str,
) -> str:
    """
    Return the lowercase extension of a filename.
    """

    return Path(filename).suffix.lower()


def is_allowed_file(
    filename: str,
) -> bool:
    """
    Check whether an uploaded file uses a supported extension.
    """

    extension = get_file_extension(
        filename
    )

    return (
        extension in ALLOWED_IMAGE_EXTENSIONS
        or
        extension in ALLOWED_VIDEO_EXTENSIONS
    )


def to_web_path(
    filesystem_path,
):
    """
    Convert a local static file path to a browser-accessible path.

    Example:
        static/uploads/example.jpg
    becomes:
        /static/uploads/example.jpg
    """

    if not filesystem_path:
        return None

    normalized_path = str(
        filesystem_path
    ).replace(
        os.sep,
        "/",
    )

    if normalized_path.startswith("/"):
        return normalized_path

    return "/" + normalized_path


def prediction_from_probabilities(
    probabilities,
) -> dict:
    """
    Convert model probabilities into a standard result dictionary.

    Expected class order:
        class 0 = FAKE
        class 1 = REAL
    """

    fake_probability = float(
        probabilities[0]
    ) * 100.0

    real_probability = float(
        probabilities[1]
    ) * 100.0

    if fake_probability >= real_probability:

        prediction = "FAKE"
        confidence = fake_probability

    else:

        prediction = "REAL"
        confidence = real_probability

    return {
        "prediction": prediction,
        "confidence": confidence,
        "fake_prob": fake_probability,
        "real_prob": real_probability,
    }


# ============================================================
# VALID MODEL SELECTION VALUES
# ============================================================

VALID_ARCHITECTURES = {"efficientnet_b4", "xception"}
VALID_MODEL_KEYS = {"base", "model1", "model2", "model3", "model4"}

DEFAULT_ARCHITECTURE = "efficientnet_b4"
DEFAULT_SELECTED_MODEL = "model1"


def build_image_executive_summary(
    prediction: str,
    confidence: float,
    base_prediction: str,
    architecture_display_name: str = "EfficientNet-B4",
    selected_model_display_name: str = "Model 1",
    training_sequence: str = "",
) -> str:
    """
    Generate a concise summary for an image result.
    """

    model_label = f"{architecture_display_name}, {selected_model_display_name}"

    if prediction == "FAKE":

        verdict_text = (
            f"The {model_label} model detected "
            "visual patterns associated with manipulated media."
        )

    else:

        verdict_text = (
            f"The {model_label} model found the image "
            "more consistent with authentic media."
        )

    if base_prediction == prediction:

        comparison_text = (
            "The base and selected models "
            "produced the same final classification."
        )

    else:

        comparison_text = (
            "The base and selected models "
            "produced different classifications. The final system "
            "decision uses the selected fine-tuned model."
        )

    training_text = (
        f" Trained sequentially on: {training_sequence}."
        if training_sequence else ""
    )

    return (
        f"The uploaded image was analysed using {model_label}.{training_text} "
        f"The final prediction is {prediction} "
        f"with {confidence:.2f}% confidence. "
        f"{comparison_text}"
    )


def build_video_executive_summary(
    result: dict,
    architecture_display_name: str = "Xception",
    selected_model_display_name: str = "Model 1",
    training_sequence: str = "",
) -> str:
    """
    Generate a concise summary for a video result.
    """

    prediction = result["prediction"]
    confidence = float(
        result["confidence"]
    )

    fake_frames = int(
        result["fake_frames"]
    )

    real_frames = int(
        result["real_frames"]
    )

    total_frames = int(
        result["total_frames"]
    )

    base_prediction = result[
        "base_prediction"
    ]

    model_label = f"{architecture_display_name}, {selected_model_display_name}"

    if result["models_agree"]:

        comparison_text = (
            f"The base and selected {architecture_display_name} models produced "
            "the same overall video classification."
        )

    else:

        comparison_text = (
            f"The base and selected {architecture_display_name} models produced "
            "different overall classifications. The final system "
            "decision uses the selected fine-tuned model."
        )

    training_text = (
        f" Trained sequentially on: {training_sequence}."
        if training_sequence else ""
    )

    return (
        f"The uploaded video was analysed using {model_label}.{training_text} "
        f"{total_frames} sampled frames were analysed. "
        f"The video was classified as {prediction} "
        f"with {confidence:.2f}% confidence. "
        f"{fake_frames} sampled frames were classified as FAKE "
        f"and {real_frames} as REAL. "
        f"The base {architecture_display_name} prediction was {base_prediction}. "
        f"{comparison_text}"
    )


def build_video_forensic_explanation(
    result: dict,
    architecture_display_name: str = "Xception",
    selected_model_display_name: str = "Model 1",
) -> str:
    """
    Generate deterministic HTML forensic text for video analysis.
    """

    prediction = result["prediction"]
    confidence = float(
        result["confidence"]
    )

    fake_frames = int(
        result["fake_frames"]
    )

    real_frames = int(
        result["real_frames"]
    )

    total_frames = int(
        result["total_frames"]
    )

    fake_percentage = float(
        result["fake_frame_percentage"]
    )

    real_percentage = float(
        result["real_frame_percentage"]
    )

    consistency = float(
        result["frame_consistency"]
    )

    consistency_level = result[
        "consistency_level"
    ]

    base_prediction = result[
        "base_prediction"
    ]

    base_confidence = float(
        result["base_confidence"]
    )

    base_fake_frames = int(
        result["base_fake_frames"]
    )

    base_real_frames = int(
        result["base_real_frames"]
    )

    agreement = float(
        result["model_agreement_percentage"]
    )

    model_label = f"{architecture_display_name}, {selected_model_display_name}"

    if prediction == "FAKE":

        interpretation = (
            f"The selected {model_label} model detected manipulated-media patterns "
            "across the dominant portion of the sampled video frames."
        )

    else:

        interpretation = (
            f"The selected {model_label} model found the dominant portion of the "
            "sampled video frames more consistent with authentic media."
        )

    if consistency >= 75:

        consistency_explanation = (
            "The frame-level decision was relatively consistent "
            "throughout the analysed samples."
        )

    elif consistency >= 60:

        consistency_explanation = (
            "The analysed frames showed moderate variation in their "
            "individual classifications."
        )

    else:

        consistency_explanation = (
            "The analysed frames produced mixed classifications, "
            "so the final result should be interpreted carefully."
        )

    return (
        "<h1>Video Forensic Analysis Report</h1>"

        "<h2>Classification Result</h2>"
        f"<p>The selected fine-tuned {model_label} model classified "
        f"the uploaded video as <strong>{prediction}</strong> "
        f"with <strong>{confidence:.2f}% confidence</strong>.</p>"

        "<h2>Frame Analysis Summary</h2>"
        f"<p>A total of <strong>{total_frames}</strong> sampled "
        f"frames were analysed.</p>"
        "<ul>"
        f"<li><strong>FAKE frames:</strong> "
        f"{fake_frames} ({fake_percentage:.2f}%)</li>"
        f"<li><strong>REAL frames:</strong> "
        f"{real_frames} ({real_percentage:.2f}%)</li>"
        f"<li><strong>Frame consistency:</strong> "
        f"{consistency:.2f}% ({consistency_level})</li>"
        "</ul>"

        "<h2>Comparative Model Interpretation</h2>"
        f"<p>The base {architecture_display_name} model classified the video as "
        f"<strong>{base_prediction}</strong> with "
        f"<strong>{base_confidence:.2f}% confidence</strong>. "
        f"It classified {base_fake_frames} sampled frames as FAKE "
        f"and {base_real_frames} sampled frames as REAL.</p>"
        f"<p>The two models agreed on "
        f"<strong>{agreement:.2f}%</strong> of the analysed frames.</p>"

        "<h2>Forensic Interpretation</h2>"
        f"<p>{interpretation} {consistency_explanation}</p>"
        "<p>The final video verdict was calculated by aggregating "
        f"the frame-level predictions of the selected {model_label} model. "
        "The base model was evaluated separately for comparative "
        "analysis and did not replace the selected model's verdict.</p>"

        "<h2>Important Limitation</h2>"
        "<p>Video results may be affected by compression, motion blur, "
        "lighting changes, occlusion, face size, frame quality, "
        "sampling interval and the number of visible facial frames. "
        "Frame-based classification does not independently prove "
        "that a video is authentic or manipulated.</p>"
    )


# ============================================================
# AUTHENTICATION ROUTES
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("home"))

    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = get_user_by_username(username)
        if user and check_password_hash(user["password_hash"], password):
            user_obj = db.session.get(User, user["id"])
            if user_obj:
                login_user(user_obj)
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            next_url = request.args.get("next") or url_for("home")
            return redirect(next_url)
        else:
            error = "Invalid username or password. Please try again."

    return render_template("login.html", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("home"))

    error = None
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not email or not password:
            error = "All fields are required."
        elif len(password) < 6:
            error = "Password must be at least 6 characters long."
        elif password != confirm_password:
            error = "Passwords do not match."
        else:
            password_hash = generate_password_hash(password)
            user_id = create_user(username, email, password_hash, full_name=full_name or username)
            if user_id is None:
                error = "Username or email is already registered."
            else:
                user_obj = db.session.get(User, user_id)
                if user_obj:
                    login_user(user_obj)
                session["user_id"] = user_id
                session["username"] = username
                return redirect(url_for("home"))

    return render_template("register.html", error=error)


@app.route("/logout")
def logout():
    logout_user()
    session.clear()
    return redirect(url_for("login"))


# ============================================================
# PUBLIC NAVIGATION ROUTES
# ============================================================

@app.route("/methodology")
def methodology():
    return render_template("methodology.html")


@app.route("/about")
def about():
    return render_template("about.html")


# ============================================================
# USER ANALYSIS HISTORY ROUTES
# ============================================================

@app.route("/my-analyses")
@login_required
def my_analyses():
    analyses = get_user_analyses(current_user.id)
    return render_template("my_analyses.html", analyses=analyses)


@app.route("/analysis/<analysis_id>")
@login_required
def view_analysis(analysis_id):
    analysis = get_analysis_by_id(analysis_id, user_id=current_user.id)
    if not analysis:
        abort(404)
    result_dict = analysis.get("result_dict", {})
    return render_template("index.html", **result_dict)


@app.route("/delete-analysis/<analysis_id>", methods=["POST", "DELETE"])
@login_required
def delete_analysis_route(analysis_id):
    delete_analysis(analysis_id, current_user.id)
    return redirect(url_for("my_analyses"))


# ============================================================
# HOME ROUTE
# ============================================================

@app.route("/")
@login_required
def home():
    """
    Display the upload page.
    """

    return render_template(
        "index.html",
        report_filename=None,
    )


# ============================================================
# PROTECTED MEDIA & REPORT SERVING ROUTES
# ============================================================

@app.route("/media/uploads/<path:filename>")
@login_required
def serve_uploaded_media(filename):
    return send_from_directory("static/uploads", filename)


@app.route("/media/gradcam/<path:filename>")
@login_required
def serve_gradcam_media(filename):
    return send_from_directory("static/gradcam", filename)


@app.route("/media/frames/<path:filename>")
@login_required
def serve_frame_media(filename):
    return send_from_directory("static/frames", filename)


@app.route("/download-report/<path:filename>")
@login_required
def download_report(filename):
    from models import Analysis
    record = Analysis.query.filter_by(stored_filename=filename).first()
    if record and record.user_id != current_user.id:
        abort(403)

    report_directory = Path(app.config["REPORT_FOLDER"]).resolve()
    requested_file = (report_directory / filename).resolve()

    if report_directory not in requested_file.parents:
        abort(403)

    if not requested_file.exists() or not requested_file.is_file():
        print(
            "Requested PDF does not exist:",
            requested_file,
        )
        abort(404)

    print(
        "Downloading PDF report:",
        requested_file,
    )

    response = send_from_directory(
        directory=str(report_directory),
        path=requested_file.name,
        as_attachment=True,
        download_name=requested_file.name,
        mimetype="application/pdf",
    )
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = f'attachment; filename="{requested_file.name}"'
    return response





# ============================================================
# GRAD-CAM FIFO QUEUE
# ============================================================

gradcam_queue = queue.Queue()
request_statuses = {}

def process_queue_worker(app):
    with app.app_context():
        while True:
            task = gradcam_queue.get()
            req_id = task['req_id']
            filepath = task['filepath']
            original_filename = task['original_filename']
            user_id = task['user_id']
            event = task['event']
            architecture = task.get('architecture', DEFAULT_ARCHITECTURE)
            selected_model = task.get('selected_model', DEFAULT_SELECTED_MODEL)
            task_media_web_path = task.get('media_web_path')

            request_statuses[req_id]['status'] = 'Processing'

            try:
                # Resolve display info
                arch_info = MODEL_CONFIG[architecture]
                model_info = arch_info["models"][selected_model]
                base_info = arch_info["models"]["base"]

                architecture_display_name = arch_info["display_name"]
                selected_model_display_name = model_info["display_name"]
                training_sequence = model_info["training_description"]
                checkpoint_filename = Path(model_info["checkpoint"]).name
                base_model_display_name = f"Base {architecture_display_name} (FaceForensics++)"
                base_training_sequence = base_info["training_description"]

                print(
                    f"[Worker] architecture={architecture}, selected_model={selected_model}, "
                    f"checkpoint={checkpoint_filename}, device={next(get_model(architecture, selected_model).parameters()).device}"
                )

                # 1. Preprocessing (architecture-specific)
                try:
                    if architecture == "efficientnet_b4":
                        image_tensor = preprocess_efficientnet(str(filepath))
                    else:
                        image_tensor = preprocess_xception(str(filepath))
                except Exception as error:
                    print("Image preprocessing failed:", error)
                    request_statuses[req_id]['status'] = 'Failed'
                    request_statuses[req_id]['error'] = "The image could not be processed. Please upload a valid image file."
                    continue

                # 2. Selected Model prediction
                try:
                    proposed_probabilities = predict_with_model(architecture, selected_model, image_tensor)
                    proposed_result = prediction_from_probabilities(proposed_probabilities)
                except Exception as error:
                    print(f"Selected model prediction failed ({architecture}, {selected_model}):", error)
                    request_statuses[req_id]['status'] = 'Failed'
                    request_statuses[req_id]['error'] = f"The selected {architecture_display_name} model could not generate a prediction."
                    continue

                label = proposed_result["prediction"]
                confidence = proposed_result["confidence"]
                fake_prob = proposed_result["fake_prob"]
                real_prob = proposed_result["real_prob"]

                # 3. Base Model prediction (same architecture)
                try:
                    if selected_model == "base":
                        # Same as selected — reuse result, no duplicate inference
                        base_prediction = label
                        base_confidence = confidence
                        base_fake_prob = fake_prob
                        base_real_prob = real_prob
                    else:
                        base_probabilities = predict_with_model(architecture, "base", image_tensor)
                        base_result = prediction_from_probabilities(base_probabilities)
                        base_prediction = base_result["prediction"]
                        base_confidence = base_result["confidence"]
                        base_fake_prob = base_result["fake_prob"]
                        base_real_prob = base_result["real_prob"]
                except Exception as error:
                    print("Base model prediction failed:", error)
                    base_prediction = "Unavailable"
                    base_confidence = 0.0
                    base_fake_prob = 0.0
                    base_real_prob = 0.0

                # 4. Grad-CAM from SELECTED model
                try:
                    gradcam_out_path = f"static/gradcam/gradcam_{req_id}.jpg"
                    (gradcam_path, heatmap) = generate_gradcam(
                        get_model(architecture, selected_model),
                        image_tensor,
                        str(filepath),
                        output_path=gradcam_out_path
                    )
                except Exception as error:
                    print("Grad-CAM generation failed:", error)
                    gradcam_path = None
                    heatmap = None

                # 5. Region Analysis
                region_results = {}
                if heatmap is not None:
                    try:
                        region_results = analyze_regions(image_path=str(filepath), heatmap=heatmap)
                        region_results = dict(sorted(
                            region_results.items(),
                            key=lambda item: float(item[1].get("score", 0.0)),
                            reverse=True
                        ))
                    except Exception as error:
                        print("Facial-region analysis failed:", error)
                        region_results = {}

                # 6. Forensic Reason
                try:
                    forensic_reason = generate_forensic_reason(
                        prediction=label,
                        confidence=confidence,
                        region_results=region_results,
                    )
                except Exception as error:
                    print("Forensic explanation failed:", error)
                    forensic_reason = (
                        "<h1>Image Forensic Analysis Report</h1>"
                        "<h2>Classification Result</h2>"
                        f"<p>The selected {architecture_display_name}, {selected_model_display_name} model classified "
                        f"the uploaded image as <strong>{label}</strong> "
                        f"with <strong>{confidence:.2f}% confidence</strong>.</p>"
                        "<h2>Explanation Status</h2>"
                        "<p>A detailed facial-region explanation could not be generated for this image.</p>"
                    )

                # 7. Exec Summary (with model context)
                executive_summary = build_image_executive_summary(
                    prediction=label,
                    confidence=confidence,
                    base_prediction=base_prediction,
                    architecture_display_name=architecture_display_name,
                    selected_model_display_name=selected_model_display_name,
                    training_sequence=training_sequence,
                )

                # Base vs selected note for comparison
                base_is_same_as_selected = (selected_model == "base")

                proposed_model_label = f"{architecture_display_name} — {selected_model_display_name} ({training_sequence})"
                base_model_label = f"{architecture_display_name} — Base Model ({base_training_sequence})"

                # 8. Report Gen
                try:
                    report_path = generate_report(
                        prediction=label, confidence=confidence, fake_prob=fake_prob, real_prob=real_prob,
                        image_path=str(filepath), input_type="Image",
                        model_name=proposed_model_label,
                        proposed_model_name=proposed_model_label,
                        base_model_name=base_model_label,
                        base_prediction=base_prediction, base_confidence=base_confidence,
                        base_fake_prob=base_fake_prob, base_real_prob=base_real_prob,
                        forensic_reason=forensic_reason, gradcam_path=gradcam_path,
                        region_scores=region_results, dataset_name=training_sequence,
                        original_filename=original_filename,
                        architecture_display_name=architecture_display_name,
                        selected_model_display_name=selected_model_display_name,
                        training_sequence=training_sequence,
                        checkpoint_filename=checkpoint_filename,
                    )
                    if report_path:
                        report_file = Path(report_path).resolve()
                        if report_file.exists() and report_file.is_file():
                            if report_file.stat().st_size == 0:
                                raise RuntimeError(f"Generated report is empty: {report_path}")
                except Exception as error:
                    print("IMAGE PDF REPORT GENERATION FAILED:", error)
                    report_path = None

                report_filename = None
                if report_path:
                    report_file = Path(report_path).resolve()
                    if report_file.exists() and report_file.is_file():
                        report_filename = report_file.name

                image_web_path = task_media_web_path or to_web_path(filepath)
                gradcam_web_path = to_web_path(gradcam_path) if gradcam_path else None

                template_kwargs = dict(
                    input_type="Image", is_video=False, image_name=original_filename,
                    media_path=image_web_path, prediction=label, confidence=round(confidence, 2),
                    fake_prob=round(fake_prob, 2), real_prob=round(real_prob, 2),
                    proposed_model_name=proposed_model_label,
                    base_model_name=base_model_label,
                    base_prediction=base_prediction,
                    base_confidence=round(base_confidence, 2),
                    base_fake_prob=round(base_fake_prob, 2),
                    base_real_prob=round(base_real_prob, 2),
                    image_path=image_web_path,
                    gradcam_path=gradcam_web_path,
                    executive_summary=executive_summary,
                    forensic_reason=forensic_reason,
                    region_results=region_results,
                    region_scores=region_results,
                    saved_frames=[], frame_details=[],
                    report_path=report_path, report_filename=report_filename,
                    trained_dataset=training_sequence,
                    explainability_method="Grad-CAM + Forensic Report",
                    base_dataset=base_training_sequence,
                    base_explainability="Standard prediction",
                    # Model selection metadata for result page
                    architecture=architecture,
                    architecture_display_name=architecture_display_name,
                    selected_model=selected_model,
                    selected_model_display_name=selected_model_display_name,
                    training_sequence=training_sequence,
                    checkpoint_filename=checkpoint_filename,
                    base_is_same_as_selected=base_is_same_as_selected,
                    existing_media_path=image_web_path,
                    existing_filename=original_filename,
                )

                # 9. Save Analysis
                try:
                    analysis_id = req_id
                    save_analysis(
                        analysis_id=analysis_id, user_id=user_id, input_type="Image",
                        filename=original_filename, media_path=image_web_path,
                        prediction=label, confidence=round(confidence, 2),
                        dataset_name=training_sequence,
                        explainability="Grad-CAM + Forensic Report",
                        report_path=str(report_path) if report_path else None,
                        report_filename=report_filename, result_data=template_kwargs,
                    )
                except Exception as err:
                    db.session.rollback()
                    print("Failed to save image analysis record:", err)

                # 10. Mark success
                request_statuses[req_id]['template_kwargs'] = template_kwargs
                request_statuses[req_id]['status'] = 'Completed'

            except Exception as e:
                import traceback
                traceback.print_exc()
                request_statuses[req_id]['status'] = 'Failed'
                request_statuses[req_id]['error'] = "An unexpected error occurred during processing."
            finally:
                event.set()
                gradcam_queue.task_done()

# ============================================================
# PREDICTION ROUTE
# ============================================================

@app.route(
    "/predict",
    methods=["POST"],
)
def predict():
    """
    Process an uploaded image or video.

    Image:
        Base EfficientNet-B4
        Proposed EfficientNet-B4
        Grad-CAM
        Facial-region analysis

    Video:
        Base Xception
        Proposed Xception
        Frame-level comparison
    """

    # ========================================================
    # VALIDATE AND RESOLVE MODEL SELECTION
    # ========================================================

    architecture = request.form.get("architecture", DEFAULT_ARCHITECTURE).strip()
    selected_model = request.form.get("selected_model", DEFAULT_SELECTED_MODEL).strip()

    if architecture not in VALID_ARCHITECTURES:
        architecture = DEFAULT_ARCHITECTURE

    if selected_model not in VALID_MODEL_KEYS:
        selected_model = DEFAULT_SELECTED_MODEL

    # Verify checkpoint exists before proceeding
    try:
        checkpoint_path = MODEL_CONFIG[architecture]["models"][selected_model]["checkpoint"]
        if not Path(checkpoint_path).exists():
            return render_template(
                "index.html",
                error=(
                    "The selected model weight file could not be found. "
                    "Please verify that the checkpoint exists in the model folder."
                ),
            )
    except KeyError:
        return render_template(
            "index.html",
            error="Invalid model selection. Please select a valid architecture and model.",
        )

    # ========================================================
    # RESOLVE UPLOADED FILE OR EXISTING MEDIA REFERENCE
    # ========================================================

    uploaded_file = request.files.get("file")
    existing_media_path = request.form.get("existing_media_path", "").strip()
    existing_filename = request.form.get("existing_filename", "").strip()

    filepath = None
    original_filename = None
    media_web_path = None

    if uploaded_file and uploaded_file.filename != "":
        # --- Case 1: brand-new file upload ---
        if not is_allowed_file(uploaded_file.filename):
            return render_template(
                "index.html",
                error="Unsupported file format. Please upload JPG, JPEG, PNG, WEBP, BMP, MP4, MOV, AVI, or MKV.",
            )
        original_filename = secure_filename(uploaded_file.filename)
        extension = get_file_extension(original_filename)
        unique_filename = f"{uuid.uuid4().hex}{extension}"
        filepath = UPLOAD_FOLDER / unique_filename

        try:
            uploaded_file.save(str(filepath))
        except OSError as error:
            print("File saving failed:", error)
            return render_template("index.html", error="The uploaded file could not be saved.")

        media_web_path = f"/static/uploads/{unique_filename}"

        # Persist in session for unlimited re-analyses
        session["active_media_url"] = media_web_path
        session["active_media_filename"] = original_filename
        session["active_media_unique_name"] = unique_filename

    elif existing_media_path:
        # --- Case 2: hidden-field reference from the previous result page ---
        clean_path = existing_media_path.lstrip("/")
        # Strip any leading "static/" so we can re-join cleanly
        relative_part = clean_path.replace("static/", "", 1) if clean_path.startswith("static/") else clean_path
        # Also handle the case where only "uploads/xxx" came through
        if not relative_part.startswith("uploads/"):
            relative_part = "uploads/" + relative_part.split("uploads/", 1)[-1] if "uploads/" in relative_part else relative_part
        potential_path = (UPLOAD_FOLDER.resolve() / Path(relative_part).name)
        upload_dir_resolved = UPLOAD_FOLDER.resolve()

        if upload_dir_resolved == potential_path.parent and potential_path.exists() and potential_path.is_file():
            filepath = potential_path
            original_filename = secure_filename(existing_filename or potential_path.name)
            extension = get_file_extension(original_filename)
            unique_filename = potential_path.name
            media_web_path = f"/static/uploads/{unique_filename}"

            # Keep session in sync
            session["active_media_url"] = media_web_path
            session["active_media_filename"] = original_filename
            session["active_media_unique_name"] = unique_filename
        else:
            return render_template(
                "index.html",
                error="The previously uploaded file is no longer available. Please select a file to upload.",
            )

    elif session.get("active_media_unique_name"):
        # --- Case 3: session fallback (hidden field was empty but session still has the media) ---
        unique_filename = session["active_media_unique_name"]
        potential_path = UPLOAD_FOLDER.resolve() / unique_filename

        if potential_path.exists() and potential_path.is_file():
            filepath = potential_path
            original_filename = secure_filename(session.get("active_media_filename", unique_filename))
            extension = get_file_extension(original_filename)
            media_web_path = session.get("active_media_url", f"/static/uploads/{unique_filename}")
        else:
            # Stale session entry — clear it
            session.pop("active_media_url", None)
            session.pop("active_media_filename", None)
            session.pop("active_media_unique_name", None)
            return render_template(
                "index.html",
                error="The previously uploaded file is no longer available. Please select a file to upload.",
            )

    else:
        return render_template("index.html", error="No file selected or uploaded.")

    app.logger.info(
        "Prediction request: new_file=%s existing_media_id=%s session_media=%s "
        "architecture=%s model=%s media_web_path=%s",
        bool(uploaded_file and uploaded_file.filename),
        existing_media_path or "(none)",
        session.get("active_media_unique_name", "(none)"),
        architecture,
        selected_model,
        media_web_path,
    )

    # ========================================================
    # VIDEO PREDICTION
    # ========================================================

    if extension in ALLOWED_VIDEO_EXTENSIONS:

        try:

            result = process_video(
                str(filepath),
                architecture=architecture,
                selected_model=selected_model,
            )

        except Exception as error:

            print(
                "Video processing failed:",
                error,
            )

            return render_template(
                "index.html",
                error=(
                    "The video could not be processed. "
                    "Please verify that it is a valid "
                    "and readable video file."
                ),
            )

        # ----------------------------------------------------
        # PROPOSED XCEPTION RESULT
        # ----------------------------------------------------

        label = result[
            "prediction"
        ]

        confidence = float(
            result["confidence"]
        )

        fake_prob = float(
            result["fake_prob"]
        )

        real_prob = float(
            result["real_prob"]
        )

        fake_frames = int(
            result["fake_frames"]
        )

        real_frames = int(
            result["real_frames"]
        )

        total_frames = int(
            result["total_frames"]
        )

        # ----------------------------------------------------
        # BASE XCEPTION RESULT
        # ----------------------------------------------------

        base_prediction = result[
            "base_prediction"
        ]

        base_confidence = float(
            result["base_confidence"]
        )

        base_fake_prob = float(
            result["base_fake_prob"]
        )

        base_real_prob = float(
            result["base_real_prob"]
        )

        base_fake_frames = int(
            result["base_fake_frames"]
        )

        base_real_frames = int(
            result["base_real_frames"]
        )

        # ----------------------------------------------------
        # RESOLVE MODEL SELECTION INFO
        # ----------------------------------------------------

        arch_info = MODEL_CONFIG[architecture]
        model_info = arch_info["models"][selected_model]
        base_info = arch_info["models"]["base"]

        architecture_display_name = arch_info["display_name"]
        selected_model_display_name = model_info["display_name"]
        training_sequence = model_info["training_description"]
        checkpoint_filename = Path(model_info["checkpoint"]).name
        base_model_display_name = f"Base {architecture_display_name} (FaceForensics++)"
        base_training_sequence = base_info["training_description"]
        base_is_same_as_selected = (selected_model == "base")

        proposed_model_label = f"{architecture_display_name} — {selected_model_display_name} ({training_sequence})"
        base_model_label = f"{architecture_display_name} — Base Model ({base_training_sequence})"

        # ----------------------------------------------------
        # VIDEO EXPLANATIONS
        # ----------------------------------------------------

        executive_summary = (
            build_video_executive_summary(
                result,
                architecture_display_name=architecture_display_name,
                selected_model_display_name=selected_model_display_name,
                training_sequence=training_sequence,
            )
        )

        forensic_reason = (
            build_video_forensic_explanation(
                result,
                architecture_display_name=architecture_display_name,
                selected_model_display_name=selected_model_display_name,
            )
        )

        # ----------------------------------------------------
        # VIDEO PDF REPORT
        # ----------------------------------------------------

        try:

            representative_frame = None
            if result.get("saved_frames"):
                relative_frame = result["saved_frames"][0].lstrip("/")
                representative_frame = str(Path(app.config["UPLOAD_FOLDER"]).parent.parent / relative_frame)

            print("\n[VIDEO] Starting PDF report generation")
            print(f"[VIDEO] Uploaded video path: {filepath}")
            print(f"[VIDEO] Representative frame: {representative_frame}")
            print(f"[VIDEO] Report output folder: {app.config['REPORT_FOLDER']}")

            report_path = generate_report(
                prediction=label,
                confidence=confidence,
                fake_prob=fake_prob,
                real_prob=real_prob,

                image_path=representative_frame,
                gradcam_path=None,
                forensic_reason=forensic_reason,
                region_scores=None,

                model_name=proposed_model_label,
                dataset_name=training_sequence,
                input_type="Video",
                proposed_model_name=proposed_model_label,
                base_model_name=base_model_label,
                base_prediction=base_prediction,
                base_confidence=base_confidence,
                base_fake_prob=base_fake_prob,
                base_real_prob=base_real_prob,

                fake_frames=fake_frames,
                real_frames=real_frames,
                total_frames=total_frames,

                original_filename=original_filename,
                architecture_display_name=architecture_display_name,
                selected_model_display_name=selected_model_display_name,
                training_sequence=training_sequence,
                checkpoint_filename=checkpoint_filename,
            )

            if report_path:
                report_file = Path(report_path).resolve()
                if report_file.exists() and report_file.is_file():
                    if report_file.stat().st_size == 0:
                        raise RuntimeError(f"Generated report is empty: {report_path}")

        except Exception as error:

            print("\nVIDEO PDF REPORT GENERATION FAILED")
            print(f"Exception type: {type(error).__name__}")
            print(f"Exception message: {error}")
            import traceback
            traceback.print_exc()

            report_path = None

        print("Generated report path:", report_path)
        
        report_filename = None
        
        if report_path:
            report_file = Path(report_path).resolve()
            
            print("Resolved report path:", report_file)
            print("Report exists:", report_file.exists())
            print("Report is file:", report_file.is_file())
            
            if report_file.exists() and report_file.is_file():
                report_filename = report_file.name
                
        print("Report filename passed to template:", report_filename)

        # ----------------------------------------------------
        # VIDEO WEB PATH
        # ----------------------------------------------------

        video_web_path = media_web_path

        # ----------------------------------------------------
        # RETURN VIDEO RESULT
        # ----------------------------------------------------

        template_kwargs = dict(
            input_type="Video",
            is_video=True,
            image_name=original_filename,
            media_path=video_web_path,
            video_path=video_web_path,
            prediction=label,
            confidence=round(confidence, 2),
            fake_prob=round(fake_prob, 2),
            real_prob=round(real_prob, 2),
            proposed_model_name=proposed_model_label,
            base_model_name=base_model_label,
            base_prediction=base_prediction,
            base_confidence=round(base_confidence, 2),
            base_fake_prob=round(base_fake_prob, 2),
            base_real_prob=round(base_real_prob, 2),
            fake_frames=fake_frames,
            real_frames=real_frames,
            total_frames=total_frames,
            fake_frame_percentage=round(result["fake_frame_percentage"], 2),
            real_frame_percentage=round(result["real_frame_percentage"], 2),
            frame_consistency=round(result["frame_consistency"], 2),
            consistency_level=result["consistency_level"],
            base_fake_frames=base_fake_frames,
            base_real_frames=base_real_frames,
            base_total_frames=int(result["base_total_frames"]),
            base_fake_frame_percentage=round(result["base_fake_frame_percentage"], 2),
            base_real_frame_percentage=round(result["base_real_frame_percentage"], 2),
            base_frame_consistency=round(result["base_frame_consistency"], 2),
            base_consistency_level=result["base_consistency_level"],
            models_agree=result["models_agree"],
            model_agreement_percentage=round(result["model_agreement_percentage"], 2),
            agreeing_frames=int(result["agreeing_frames"]),
            disagreeing_frames=int(result["disagreeing_frames"]),
            source_total_frames=int(result["source_total_frames"]),
            source_fps=round(result["source_fps"], 2),
            duration_seconds=round(result["duration_seconds"], 2),
            frame_interval=int(result["frame_interval"]),
            analysed_frames=int(result["analysed_frames"]),
            saved_frames=result.get("saved_frames", []),
            frame_details=result.get("frame_details", []),
            executive_summary=executive_summary,
            forensic_reason=forensic_reason,
            image_path=None,
            gradcam_path=None,
            region_results={},
            report_path=report_path,
            report_filename=report_filename,
            trained_dataset=training_sequence,
            explainability_method="Frame-level Analysis + Forensic Report",
            base_dataset=base_training_sequence,
            base_explainability="Standard prediction",
            # Model selection metadata for result page
            architecture=architecture,
            architecture_display_name=architecture_display_name,
            selected_model=selected_model,
            selected_model_display_name=selected_model_display_name,
            training_sequence=training_sequence,
            checkpoint_filename=checkpoint_filename,
            base_is_same_as_selected=base_is_same_as_selected,
            existing_media_path=video_web_path,
            existing_filename=original_filename,
        )

        try:
            video_analysis_id = unique_filename.replace(extension, "")
            save_analysis(
                analysis_id=video_analysis_id,
                user_id=current_user.id,
                input_type="Video",
                filename=original_filename,
                media_path=video_web_path,
                prediction=label,
                confidence=round(confidence, 2),
                dataset_name=training_sequence,
                explainability="Frame-level Analysis + Forensic Report",
                report_path=str(report_path) if report_path else None,
                report_filename=report_filename,
                result_data=template_kwargs,
            )
        except Exception as err:
            db.session.rollback()
            print("Failed to save video analysis record:", err)

        return render_template("index.html", **template_kwargs)

    # ========================================================
    # IMAGE PREDICTION (Queued)
    # ========================================================

    req_id = unique_filename.replace(extension, "")
    event = threading.Event()
    
    request_statuses[req_id] = {
        'status': 'Waiting',
        'error': None,
        'template_kwargs': None
    }
    
    gradcam_queue.put({
        'req_id': req_id,
        'filepath': filepath,
        'original_filename': original_filename,
        'user_id': current_user.id,
        'event': event,
        'architecture': architecture,
        'selected_model': selected_model,
        'media_web_path': media_web_path,
    })
    
    # Block HTTP request until the worker signals completion
    event.wait()
    
    status = request_statuses[req_id]['status']
    if status == 'Failed':
        error_msg = request_statuses[req_id]['error']
        del request_statuses[req_id]
        return render_template(
            "index.html",
            error=error_msg,
            existing_media_path=session.get("active_media_url", ""),
            existing_filename=session.get("active_media_filename", ""),
        )
        
    template_kwargs = request_statuses[req_id]['template_kwargs']
    del request_statuses[req_id]
    
    return render_template("index.html", **template_kwargs)


# ============================================================
# UPLOAD SIZE ERROR
# ============================================================

@app.errorhandler(413)
def file_too_large(
    error,
):
    """
    Handle files larger than the configured upload limit.
    """

    return render_template(
        "index.html",
        error=(
            "The uploaded file is too large. "
            "The maximum supported size is 500 MB."
        ),
    ), 413


# Start background worker for Grad-CAM
threading.Thread(target=process_queue_worker, args=(app,), daemon=True).start()

# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True,
    )
