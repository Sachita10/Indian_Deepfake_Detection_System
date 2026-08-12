# ============================================================
# REPORT GENERATOR
# Indian Deepfake Detection System
#
# Generates a structured PDF forensic report using ReportLab.
#
# Report structure:
#   1. Cover Page
#   2. Executive Summary
#   3. Prediction Results
#   4. Comparative Model Analysis
#   5. Visual Analysis
#   6. Detailed Forensic Interpretation
#   7. Annexure A: Facial Region Statistics
#   8. Annexure B: Video Frame Statistics
#   9. Technical Information and Disclaimer
# ============================================================

from __future__ import annotations

import html
import os
import re
import uuid

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from reportlab.lib import colors
from reportlab.lib.enums import (
    TA_CENTER,
    TA_JUSTIFY,
    TA_LEFT,
)

from reportlab.lib.pagesizes import A4

from reportlab.lib.styles import (
    ParagraphStyle,
    getSampleStyleSheet,
)

from reportlab.lib.units import inch, mm

from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


# ============================================================
# OUTPUT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_FOLDER = BASE_DIR / "static" / "reports"

REPORT_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# COLOUR PALETTE
# ============================================================

BABY_PINK = colors.HexColor("#F8C8DC")
PALE_PINK = colors.HexColor("#FFF2F7")
LIGHT_PINK = colors.HexColor("#FDE7F0")
PRIMARY_PINK = colors.HexColor("#D94F8A")
DARK_PINK = colors.HexColor("#A93468")

DARK_TEXT = colors.HexColor("#2D1F28")
BODY_TEXT = colors.HexColor("#49353F")
MUTED_TEXT = colors.HexColor("#75616B")

LIGHT_BORDER = colors.HexColor("#EFD6E2")
TABLE_ALTERNATE = colors.HexColor("#FFF8FB")

REAL_GREEN = colors.HexColor("#25885D")
REAL_BACKGROUND = colors.HexColor("#EAF8F1")

FAKE_RED = colors.HexColor("#C83F58")
FAKE_BACKGROUND = colors.HexColor("#FFF0F2")

WARNING_ORANGE = colors.HexColor("#B7791F")
WARNING_BACKGROUND = colors.HexColor("#FFF8E6")

INFO_BLUE = colors.HexColor("#356FA8")
INFO_BACKGROUND = colors.HexColor("#EDF6FF")

WHITE = colors.white
BLACK = colors.black


# ============================================================
# GENERAL HELPER FUNCTIONS
# ============================================================

def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    """
    Safely convert a value into a float.
    """

    try:
        return float(value)

    except (TypeError, ValueError):
        return default


def safe_int(
    value: Any,
    default: int = 0,
) -> int:
    """
    Safely convert a value into an integer.
    """

    try:
        return int(value)

    except (TypeError, ValueError):
        return default


def normalise_prediction(
    prediction: Any,
) -> str:
    """
    Convert prediction into a standard uppercase label.
    """

    value = str(
        prediction or "Unavailable"
    ).strip().upper()

    if value in {"FAKE", "REAL"}:
        return value

    return "UNAVAILABLE"


def format_percentage(
    value: Any,
) -> str:
    """
    Format a numeric value as a percentage.
    """

    return f"{safe_float(value):.2f}%"


def format_decimal(
    value: Any,
    decimals: int = 3,
) -> str:
    """
    Format a numeric value as a decimal.
    """

    return f"{safe_float(value):.{decimals}f}"


def display_region_name(
    region_name: Any,
) -> str:
    """
    Convert internal region keys into readable names.

    Example:
        skin_texture -> Skin Texture
    """

    return (
        str(region_name)
        .replace("_", " ")
        .strip()
        .title()
    )


def file_exists(
    path: Optional[str],
) -> bool:
    """
    Return True only when a valid file path exists.
    """

    if not path:
        return False

    try:
        return Path(path).is_file()

    except (TypeError, OSError):
        return False


def generate_unique_report_path() -> Path:
    """
    Generate a unique report filename so previous reports
    are not overwritten.
    """

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    unique_id = uuid.uuid4().hex[:8]

    filename = (
        f"deepfake_report_"
        f"{timestamp}_"
        f"{unique_id}.pdf"
    )

    return REPORT_FOLDER / filename


# ============================================================
# RISK AND CONFIDENCE HELPERS
# ============================================================

def determine_risk_level(
    prediction: str,
    confidence: float,
) -> str:
    """
    Determine a descriptive risk level.

    Risk level is only applied to FAKE predictions.
    """

    prediction = normalise_prediction(
        prediction
    )

    confidence = safe_float(
        confidence
    )

    if prediction == "REAL":
        return "Low Manipulation Indication"

    if prediction != "FAKE":
        return "Unavailable"

    if confidence >= 95:
        return "Very High"

    if confidence >= 80:
        return "High"

    if confidence >= 60:
        return "Moderate"

    return "Low"


def determine_confidence_level(
    confidence: float,
) -> str:
    """
    Convert prediction confidence into a descriptive level.
    """

    confidence = safe_float(
        confidence
    )

    if confidence >= 95:
        return "Very High"

    if confidence >= 80:
        return "High"

    if confidence >= 60:
        return "Moderate"

    return "Low"


def get_strongest_region(
    region_scores: Optional[Dict[str, Any]],
) -> Tuple[str, float]:
    """
    Find the region with the highest combined regional score.

    Supports both formats:

    Complete nested format:
        {
            "mouth": {
                "score": 0.67,
                "percentage": 23.53
            }
        }

    Legacy simple format:
        {
            "Mouth": 23.53
        }
    """

    if not region_scores:
        return "Unavailable", 0.0

    strongest_name = "Unavailable"
    strongest_score = -1.0

    for region_name, result in region_scores.items():

        if isinstance(result, dict):

            score = safe_float(
                result.get(
                    "score",
                    result.get(
                        "percentage",
                        0.0,
                    ),
                )
            )

        else:
            score = safe_float(
                result
            )

        if score > strongest_score:

            strongest_score = score

            strongest_name = display_region_name(
                region_name
            )

    if strongest_score < 0:
        strongest_score = 0.0

    return (
        strongest_name,
        strongest_score,
    )


# ============================================================
# REPORTLAB STYLES
# ============================================================

def create_report_styles() -> Dict[str, ParagraphStyle]:
    """
    Create all paragraph styles used in the PDF.
    """

    sample_styles = getSampleStyleSheet()

    styles: Dict[str, ParagraphStyle] = {}

    styles["CoverTitle"] = ParagraphStyle(
        name="CoverTitle",
        parent=sample_styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=26,
        leading=31,
        textColor=DARK_TEXT,
        alignment=TA_CENTER,
        spaceAfter=10,
    )

    styles["CoverSubtitle"] = ParagraphStyle(
        name="CoverSubtitle",
        parent=sample_styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=21,
        textColor=PRIMARY_PINK,
        alignment=TA_CENTER,
        spaceAfter=18,
    )

    styles["CoverMeta"] = ParagraphStyle(
        name="CoverMeta",
        parent=sample_styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=MUTED_TEXT,
        alignment=TA_CENTER,
    )

    styles["SectionTitle"] = ParagraphStyle(
        name="SectionTitle",
        parent=sample_styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=21,
        textColor=DARK_PINK,
        spaceBefore=4,
        spaceAfter=12,
    )

    styles["SubsectionTitle"] = ParagraphStyle(
        name="SubsectionTitle",
        parent=sample_styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=DARK_TEXT,
        spaceBefore=8,
        spaceAfter=7,
    )

    styles["Body"] = ParagraphStyle(
        name="Body",
        parent=sample_styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=BODY_TEXT,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    )

    styles["BodyLeft"] = ParagraphStyle(
        name="BodyLeft",
        parent=styles["Body"],
        alignment=TA_LEFT,
    )

    styles["Small"] = ParagraphStyle(
        name="Small",
        parent=sample_styles["BodyText"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=MUTED_TEXT,
    )

    styles["SmallCenter"] = ParagraphStyle(
        name="SmallCenter",
        parent=styles["Small"],
        alignment=TA_CENTER,
    )

    styles["TableHeader"] = ParagraphStyle(
        name="TableHeader",
        parent=sample_styles["BodyText"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=DARK_PINK,
        alignment=TA_LEFT,
    )

    styles["TableCell"] = ParagraphStyle(
        name="TableCell",
        parent=sample_styles["BodyText"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10,
        textColor=BODY_TEXT,
        alignment=TA_LEFT,
    )

    styles["TableCellBold"] = ParagraphStyle(
        name="TableCellBold",
        parent=styles["TableCell"],
        fontName="Helvetica-Bold",
        textColor=DARK_TEXT,
    )

    styles["PredictionLarge"] = ParagraphStyle(
        name="PredictionLarge",
        parent=sample_styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=29,
        alignment=TA_CENTER,
        spaceAfter=6,
    )

    styles["MetricValue"] = ParagraphStyle(
        name="MetricValue",
        parent=sample_styles["BodyText"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=DARK_TEXT,
        alignment=TA_CENTER,
    )

    styles["MetricLabel"] = ParagraphStyle(
        name="MetricLabel",
        parent=sample_styles["BodyText"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=10,
        textColor=MUTED_TEXT,
        alignment=TA_CENTER,
    )

    styles["Note"] = ParagraphStyle(
        name="Note",
        parent=styles["Body"],
        fontSize=8.8,
        leading=13,
        textColor=BODY_TEXT,
    )

    styles["Footer"] = ParagraphStyle(
        name="Footer",
        parent=sample_styles["BodyText"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9,
        textColor=MUTED_TEXT,
        alignment=TA_CENTER,
    )

    styles["Bullet"] = ParagraphStyle(
        name="Bullet",
        parent=styles["BodyLeft"],
        leftIndent=12,
        firstLineIndent=-7,
        bulletIndent=0,
        spaceAfter=5,
    )

    return styles


# ============================================================
# DOCUMENT TEMPLATE WITH HEADER AND FOOTER
# ============================================================

class DeepfakeReportTemplate(BaseDocTemplate):
    """
    Custom ReportLab document with page numbers and footer.
    """

    def __init__(
        self,
        filename: str,
        styles: Dict[str, ParagraphStyle],
        **kwargs: Any,
    ) -> None:

        super().__init__(
            filename,
            pagesize=A4,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=20 * mm,
            bottomMargin=19 * mm,
            **kwargs,
        )

        self.report_styles = styles

        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="main_frame",
        )

        template = PageTemplate(
            id="main_template",
            frames=[frame],
            onPage=self.draw_page_header_footer,
        )

        self.addPageTemplates(
            [template]
        )

    def draw_page_header_footer(
        self,
        canvas: Any,
        document: Any,
    ) -> None:
        """
        Draw the page header, footer and page number.
        """

        canvas.saveState()

        page_width, page_height = A4

        # Header line
        canvas.setStrokeColor(
            LIGHT_BORDER
        )

        canvas.setLineWidth(
            0.7
        )

        canvas.line(
            self.leftMargin,
            page_height - 13 * mm,
            page_width - self.rightMargin,
            page_height - 13 * mm,
        )

        canvas.setFont(
            "Helvetica-Bold",
            8,
        )

        canvas.setFillColor(
            DARK_PINK
        )

        canvas.drawString(
            self.leftMargin,
            page_height - 10 * mm,
            "Indian Deepfake Detection System",
        )

        # Footer line
        canvas.setStrokeColor(
            LIGHT_BORDER
        )

        canvas.line(
            self.leftMargin,
            13 * mm,
            page_width - self.rightMargin,
            13 * mm,
        )

        canvas.setFont(
            "Helvetica",
            7.5,
        )

        canvas.setFillColor(
            MUTED_TEXT
        )

        footer_text = (
            "Automatically generated decision-support report"
        )

        canvas.drawString(
            self.leftMargin,
            9 * mm,
            footer_text,
        )

        page_text = (
            f"Page {document.page}"
        )

        canvas.drawRightString(
            page_width - self.rightMargin,
            9 * mm,
            page_text,
        )

        canvas.restoreState()


# ============================================================
# TABLE HELPERS
# ============================================================

def styled_paragraph(
    value: Any,
    style: ParagraphStyle,
) -> Paragraph:
    """
    Convert a value into a safe ReportLab Paragraph.
    """

    escaped_value = html.escape(
        str(value if value is not None else "Unavailable")
    )

    return Paragraph(
        escaped_value,
        style,
    )


def create_key_value_table(
    rows: List[Tuple[Any, Any]],
    styles: Dict[str, ParagraphStyle],
    column_widths: Optional[List[float]] = None,
) -> Table:
    """
    Create a two-column key-value table.
    """

    data = []

    for label, value in rows:

        data.append(
            [
                styled_paragraph(
                    label,
                    styles["TableCellBold"],
                ),
                styled_paragraph(
                    value,
                    styles["TableCell"],
                ),
            ]
        )

    if column_widths is None:
        column_widths = [
            52 * mm,
            105 * mm,
        ]

    table = Table(
        data,
        colWidths=column_widths,
        hAlign="LEFT",
        repeatRows=0,
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (0, -1),
                    PALE_PINK,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    LIGHT_BORDER,
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE",
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
            ]
        )
    )

    return table


def create_metric_table(
    confidence: float,
    fake_prob: float,
    real_prob: float,
    risk_level: str,
    styles: Dict[str, ParagraphStyle],
) -> Table:
    """
    Create the four executive-summary metric boxes.
    """

    labels = [
        "CONFIDENCE",
        "FAKE PROBABILITY",
        "REAL PROBABILITY",
        "RISK LEVEL",
    ]

    values = [
        format_percentage(confidence),
        format_percentage(fake_prob),
        format_percentage(real_prob),
        risk_level,
    ]

    data = [
        [
            Paragraph(
                html.escape(label),
                styles["MetricLabel"],
            )
            for label in labels
        ],
        [
            Paragraph(
                html.escape(value),
                styles["MetricValue"],
            )
            for value in values
        ],
    ]

    table = Table(
        data,
        colWidths=[
            39 * mm,
            39 * mm,
            39 * mm,
            39 * mm,
        ],
        rowHeights=[
            9 * mm,
            14 * mm,
        ],
        hAlign="CENTER",
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, -1),
                    PALE_PINK,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.6,
                    LIGHT_BORDER,
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE",
                ),
                (
                    "ALIGN",
                    (0, 0),
                    (-1, -1),
                    "CENTER",
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
            ]
        )
    )

    return table


# ============================================================
# IMAGE HELPERS
# ============================================================

def create_scaled_image(
    image_path: str,
    max_width: float,
    max_height: float,
) -> Optional[Image]:
    """
    Create a ReportLab image while preserving aspect ratio.
    """

    if not file_exists(
        image_path
    ):
        return None

    try:
        report_image = Image(
            image_path
        )

        original_width = safe_float(
            report_image.imageWidth,
            1.0,
        )

        original_height = safe_float(
            report_image.imageHeight,
            1.0,
        )

        width_scale = (
            max_width / original_width
        )

        height_scale = (
            max_height / original_height
        )

        scale = min(
            width_scale,
            height_scale,
            1.0,
        )

        report_image.drawWidth = (
            original_width * scale
        )

        report_image.drawHeight = (
            original_height * scale
        )

        report_image.hAlign = "CENTER"

        return report_image

    except Exception as error:

        print(
            "Report image loading failed:",
            error,
        )

        return None


def is_supported_report_image(
    file_path: Optional[str],
) -> bool:
    """
    Check whether a file can be embedded by ReportLab.
    """

    if not file_path:
        return False

    if not Path(file_path).exists():
        return False

    extension = Path(
        file_path
    ).suffix.lower()

    return extension in {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".gif",
    }


# ============================================================
# FORENSIC HTML CONVERSION
# ============================================================

def clean_inline_html(
    text: str,
) -> str:
    """
    Convert common HTML tags into ReportLab-compatible markup.
    """

    text = text or ""

    replacements = {
        "<strong>": "<b>",
        "</strong>": "</b>",
        "<em>": "<i>",
        "</em>": "</i>",
    }

    for source, target in replacements.items():
        text = text.replace(
            source,
            target,
        )

    # Remove unsupported attributes.
    text = re.sub(
        r"<(b|i|u|br|font)\s+[^>]*>",
        lambda match: (
            "<br/>"
            if match.group(1).lower() == "br"
            else f"<{match.group(1).lower()}>"
        ),
        text,
        flags=re.IGNORECASE,
    )

    # Normalise line breaks.
    text = re.sub(
        r"<br\s*/?>",
        "<br/>",
        text,
        flags=re.IGNORECASE,
    )

    # Remove all unsupported tags but retain safe inline tags.
    text = re.sub(
        r"</?(?!b\b|i\b|u\b|br\b|font\b)[a-zA-Z][^>]*>",
        "",
        text,
    )

    return text.strip()


def forensic_html_to_flowables(
    forensic_reason: Any,
    styles: Dict[str, ParagraphStyle],
) -> List[Any]:
    """
    Convert the rule-based HTML explanation into ReportLab flowables.

    Supports:
        h1, h2, h3
        p
        ul, ol, li
        strong, b, em, i
        br
    """

    if not forensic_reason:

        return [
            Paragraph(
                (
                    "A detailed forensic interpretation "
                    "was not available."
                ),
                styles["Body"],
            )
        ]

    text = str(
        forensic_reason
    )

    # Normalise heading tags.
    text = re.sub(
        r"<h1[^>]*>",
        "\n[[H1]]",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"</h1>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"<h2[^>]*>",
        "\n[[H2]]",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"</h2>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"<h3[^>]*>",
        "\n[[H3]]",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"</h3>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    # Paragraph boundaries.
    text = re.sub(
        r"<p[^>]*>",
        "\n[[P]]",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"</p>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    # List items.
    text = re.sub(
        r"<li[^>]*>",
        "\n[[LI]]",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"</li>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"</?(ul|ol)[^>]*>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    # Convert repeated breaks into block boundaries.
    text = re.sub(
        r"(?:<br\s*/?>\s*){2,}",
        "\n[[P]]",
        text,
        flags=re.IGNORECASE,
    )

    blocks = re.split(
        r"\n+",
        text,
    )

    flowables: List[Any] = []

    for raw_block in blocks:

        block = raw_block.strip()

        if not block:
            continue

        block_style = styles["Body"]

        bullet_text: Optional[str] = None

        if block.startswith("[[H1]]"):

            block = block.replace(
                "[[H1]]",
                "",
                1,
            ).strip()

            block_style = styles["SectionTitle"]

        elif block.startswith("[[H2]]"):

            block = block.replace(
                "[[H2]]",
                "",
                1,
            ).strip()

            block_style = styles["SubsectionTitle"]

        elif block.startswith("[[H3]]"):

            block = block.replace(
                "[[H3]]",
                "",
                1,
            ).strip()

            block_style = styles["SubsectionTitle"]

        elif block.startswith("[[LI]]"):

            block = block.replace(
                "[[LI]]",
                "",
                1,
            ).strip()

            block_style = styles["Bullet"]

            bullet_text = "•"

        elif block.startswith("[[P]]"):

            block = block.replace(
                "[[P]]",
                "",
                1,
            ).strip()

            block_style = styles["Body"]

        block = clean_inline_html(
            block
        )

        if not block:
            continue

        try:

            if bullet_text:

                paragraph = Paragraph(
                    block,
                    block_style,
                    bulletText=bullet_text,
                )

            else:

                paragraph = Paragraph(
                    block,
                    block_style,
                )

        except Exception:

            # Final safety fallback for malformed HTML.
            plain_text = re.sub(
                r"<[^>]+>",
                "",
                block,
            )

            plain_text = html.escape(
                html.unescape(
                    plain_text
                )
            )

            paragraph = Paragraph(
                plain_text,
                block_style,
            )

        flowables.append(
            paragraph
        )

    if not flowables:

        flowables.append(
            Paragraph(
                html.escape(
                    re.sub(
                        r"<[^>]+>",
                        " ",
                        str(forensic_reason),
                    )
                ),
                styles["Body"],
            )
        )

    return flowables


# ============================================================
# REGION DATA NORMALISATION
# ============================================================

def normalise_region_results(
    region_scores: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Convert region analysis into a consistent table-ready format.

    Supports the new complete nested dictionary and the older
    simple percentage-only dictionary.
    """

    if not region_scores:
        return []

    normalised_results: List[Dict[str, Any]] = []

    for region_name, result in region_scores.items():

        display_name = display_region_name(
            region_name
        )

        if isinstance(result, dict):

            percentage = safe_float(
                result.get(
                    "percentage",
                    0.0,
                )
            )

            attention = str(
                result.get(
                    "attention_level",
                    result.get(
                        "attention",
                        "Unavailable",
                    ),
                )
            )

            score = safe_float(
                result.get(
                    "score",
                    0.0,
                )
            )

            mean_value = safe_float(
                result.get(
                    "mean",
                    0.0,
                )
            )

            max_value = safe_float(
                result.get(
                    "max",
                    0.0,
                )
            )

            high_ratio = safe_float(
                result.get(
                    "high_ratio",
                    0.0,
                )
            )

            # Some implementations store high_ratio as 0–1,
            # while others store it directly as 0–100.
            high_pixels = (
                high_ratio * 100
                if 0.0 <= high_ratio <= 1.0
                else high_ratio
            )

        else:

            percentage = safe_float(
                result
            )

            attention = "Unavailable"
            score = 0.0
            mean_value = 0.0
            max_value = 0.0
            high_pixels = 0.0

        normalised_results.append(
            {
                "region": display_name,
                "percentage": percentage,
                "attention": attention,
                "score": score,
                "mean": mean_value,
                "max": max_value,
                "high_pixels": high_pixels,
            }
        )

    normalised_results.sort(
        key=lambda item: (
            safe_float(
                item.get(
                    "score",
                    0.0,
                )
            ),
            safe_float(
                item.get(
                    "percentage",
                    0.0,
                )
            ),
        ),
        reverse=True,
    )

    return normalised_results


# ============================================================
# REPORT SECTIONS
# ============================================================

def add_cover_page(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    prediction: str,
    confidence: float,
    input_type: str,
    model_name: str,
    image_path: str,
    original_filename: Optional[str] = None,
) -> None:
    """
    Add the cover page.
    """

    elements.append(
        Spacer(
            1,
            10 * mm,
        )
    )

    logo_path = Path("static/images/indian_deepfake_logo.png").resolve()
    if logo_path.exists() and is_supported_report_image(logo_path):
        try:
            logo_img = create_scaled_image(
                logo_path,
                max_width=40 * mm,
                max_height=40 * mm,
            )
            logo_img.hAlign = "CENTER"
            elements.append(logo_img)
            elements.append(
                Spacer(
                    1,
                    6 * mm,
                )
            )
        except Exception as error:
            print("Failed to embed cover logo:", error)

    elements.append(
        Paragraph(
            "Indian Deepfake Detection System",
            styles["CoverTitle"],
        )
    )

    elements.append(
        Paragraph(
            "AI-Powered Media Authenticity Verification - Forensic Report",
            styles["CoverSubtitle"],
        )
    )

    elements.append(
        HRFlowable(
            width="75%",
            thickness=1.2,
            color=PRIMARY_PINK,
            spaceBefore=4,
            spaceAfter=20,
            hAlign="CENTER",
        )
    )

    prediction_colour = (
        FAKE_RED
        if prediction == "FAKE"
        else REAL_GREEN
        if prediction == "REAL"
        else MUTED_TEXT
    )

    prediction_style = ParagraphStyle(
        name=f"CoverPrediction_{uuid.uuid4().hex}",
        parent=styles["PredictionLarge"],
        textColor=prediction_colour,
    )

    elements.append(
        Paragraph(
            html.escape(
                prediction
            ),
            prediction_style,
        )
    )

    elements.append(
        Paragraph(
            (
                f"Final prediction with "
                f"<b>{confidence:.2f}% confidence</b>"
            ),
            styles["SmallCenter"],
        )
    )

    elements.append(
        Spacer(
            1,
            16 * mm,
        )
    )

    # Use the original filename if provided, otherwise fall back to
    # the basename of the stored (UUID) image_path.
    display_filename = (
        original_filename
        if original_filename
        else (
            os.path.basename(image_path)
            if image_path
            else "Unavailable"
        )
    )

    cover_information = [
        (
            "Input Type",
            input_type,
        ),
        (
            "Model Used",
            model_name,
        ),
        (
            "Analysed File",
            display_filename,
        ),
        (
            "Generated On",
            datetime.now().strftime(
                "%d %B %Y, %I:%M:%S %p"
            ),
        ),
    ]

    elements.append(
        create_key_value_table(
            cover_information,
            styles,
            column_widths=[
                45 * mm,
                105 * mm,
            ],
        )
    )

    elements.append(
        Spacer(
            1,
            24 * mm,
        )
    )

    elements.append(
        Paragraph(
            (
                "This report presents automated model predictions together "
                "with Grad-CAM visual explanations, highlighting the facial "
                "regions that most influenced the model's prediction. "
                "The report is intended to improve the transparency and "
                "interpretability of the deepfake detection process."
            ),
            styles["CoverMeta"],
        )
    )

    elements.append(
        PageBreak()
    )


def add_executive_summary(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    prediction: str,
    confidence: float,
    fake_prob: float,
    real_prob: float,
    model_name: str,
    input_type: str,
    region_scores: Optional[Dict[str, Any]],
    architecture_display_name: Optional[str] = None,
    selected_model_display_name: Optional[str] = None,
    training_sequence: Optional[str] = None,
    checkpoint_filename: Optional[str] = None,
) -> None:
    """
    Add the executive summary.
    """

    risk_level = determine_risk_level(
        prediction,
        confidence,
    )

    confidence_level = determine_confidence_level(
        confidence
    )

    strongest_region, _ = get_strongest_region(
        region_scores
    )

    elements.append(
        Paragraph(
            "1. Executive Summary",
            styles["SectionTitle"],
        )
    )

    elements.append(
        create_metric_table(
            confidence=confidence,
            fake_prob=fake_prob,
            real_prob=real_prob,
            risk_level=risk_level,
            styles=styles,
        )
    )

    elements.append(
        Spacer(
            1,
            12,
        )
    )

    if prediction == "FAKE":

        conclusion = (
            f"The proposed {html.escape(model_name)} model classified "
            f"the uploaded {html.escape(input_type.lower())} as "
            f"<b>FAKE</b> with <b>{confidence:.2f}% confidence</b>. "
            f"The model therefore detected patterns associated with "
            f"manipulated or synthetically generated facial content."
        )

    elif prediction == "REAL":

        conclusion = (
            f"The proposed {html.escape(model_name)} model classified "
            f"the uploaded {html.escape(input_type.lower())} as "
            f"<b>REAL</b> with <b>{confidence:.2f}% confidence</b>. "
            f"The model did not identify sufficiently strong patterns "
            f"to classify the media as manipulated."
        )

    else:

        conclusion = (
            "A valid final prediction was not available for the "
            "uploaded media."
        )

    elements.append(
        Paragraph(
            conclusion,
            styles["Body"],
        )
    )

    summary_rows = [
        (
            "Final Prediction",
            prediction,
        ),
        (
            "Confidence Level",
            confidence_level,
        ),
        (
            "Input Modality",
            input_type,
        ),
    ]

    if architecture_display_name:
        summary_rows.append(("Architecture Used", html.escape(architecture_display_name)))

    if selected_model_display_name:
        summary_rows.append(("Selected Model", html.escape(selected_model_display_name)))

    if training_sequence:
        summary_rows.append(("Training Sequence", html.escape(training_sequence)))

    if checkpoint_filename:
        summary_rows.append(("Selected Checkpoint", html.escape(checkpoint_filename)))

    summary_rows += [
        (
            "Proposed Model",
            model_name,
        ),
        (
            "Strongest Facial Region",
            (
                strongest_region
                if input_type.lower() == "image"
                else "Not applicable to aggregated video result"
            ),
        ),
        (
            "Explanation Method",
            (
                "Grad-CAM + MediaPipe facial-region analysis "
                "+ deterministic rule-based interpretation"
                if input_type.lower() == "image"
                else (
                    "Frame-level model prediction "
                    "+ deterministic aggregation"
                )
            ),
        ),
    ]

    elements.append(
        create_key_value_table(
            summary_rows,
            styles,
        )
    )

    elements.append(
        Spacer(
            1,
            14,
        )
    )

    note_table = Table(
        [
            [
                Paragraph(
                    (
                        "<b>Key Finding:</b> "
                        "The prediction indicates the class selected "
                        "by the neural network. Grad-CAM and regional "
                        "measurements explain which image areas influenced "
                        "that prediction; they do not independently prove "
                        "authenticity or manipulation."
                    ),
                    styles["Note"],
                )
            ]
        ],
        colWidths=[
            157 * mm
        ],
    )

    note_table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, -1),
                    INFO_BACKGROUND,
                ),
                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.7,
                    INFO_BLUE,
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    9,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    9,
                ),
            ]
        )
    )

    elements.append(
        note_table
    )

    elements.append(
        Spacer(
            1,
            16,
        )
    )


def add_prediction_section(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    prediction: str,
    confidence: float,
    fake_prob: float,
    real_prob: float,
) -> None:
    """
    Add detailed prediction values.
    """

    elements.append(
        Paragraph(
            "2. Prediction Results",
            styles["SectionTitle"],
        )
    )

    prediction_background = (
        FAKE_BACKGROUND
        if prediction == "FAKE"
        else REAL_BACKGROUND
        if prediction == "REAL"
        else colors.HexColor("#F4F1F3")
    )

    prediction_colour = (
        FAKE_RED
        if prediction == "FAKE"
        else REAL_GREEN
        if prediction == "REAL"
        else MUTED_TEXT
    )

    prediction_style = ParagraphStyle(
        name=f"Prediction_{uuid.uuid4().hex}",
        parent=styles["PredictionLarge"],
        textColor=prediction_colour,
    )

    prediction_table = Table(
        [
            [
                Paragraph(
                    "FINAL PREDICTION",
                    styles["MetricLabel"],
                )
            ],
            [
                Paragraph(
                    html.escape(
                        prediction
                    ),
                    prediction_style,
                )
            ],
            [
                Paragraph(
                    (
                        f"Confidence: "
                        f"<b>{confidence:.2f}%</b>"
                    ),
                    styles["SmallCenter"],
                )
            ],
        ],
        colWidths=[
            157 * mm
        ],
    )

    prediction_table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, -1),
                    prediction_background,
                ),
                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.9,
                    prediction_colour,
                ),
                (
                    "ALIGN",
                    (0, 0),
                    (-1, -1),
                    "CENTER",
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE",
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
            ]
        )
    )

    elements.append(
        prediction_table
    )

    elements.append(
        Spacer(
            1,
            12,
        )
    )

    probability_rows = [
        (
            "Selected Confidence",
            format_percentage(
                confidence
            ),
        ),
        (
            "Confidence Category",
            determine_confidence_level(
                confidence
            ),
        ),
        (
            "Dataset",
            "Indian Dataset + HAV Dataset",
        ),
        (
            "Explainability",
            "Grad-CAM / Frame Analysis + Forensic Report",
        ),
    ]

    elements.append(
        create_key_value_table(
            probability_rows,
            styles,
        )
    )

    elements.append(
        Spacer(
            1,
            16,
        )
    )


def add_comparison_section(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    base_prediction: Optional[str],
    base_confidence: Optional[float],
    base_fake_prob: Optional[float],
    base_real_prob: Optional[float],
    prediction: str,
    confidence: float,
    fake_prob: float,
    real_prob: float,
    base_model_name: Optional[str],
    proposed_model_name: str,
    base_dataset: Optional[str],
    proposed_dataset: str,
    base_finetuning: Optional[str] = None,
    proposed_finetuning: Optional[str] = None,
    base_explainability: Optional[str] = None,
    proposed_explainability: Optional[str] = None,
    input_type: str = "Image",
) -> None:
    """
    Add the base-versus-proposed comparison cards section.
    Rebuilt using Flowable-based Tables with KeepTogether page-break protection.
    """

    is_video = str(input_type or "").strip().lower() == "video"

    heading = Paragraph(
        "3. Comparative Model Analysis",
        styles["SectionTitle"],
    )

    subtitle = Paragraph(
        "Comparing the baseline model with the proposed fine-tuned model for the same uploaded input.",
        styles["Body"],
    )

    # Process baseline prediction & confidence
    actual_base_prediction = (
        normalise_prediction(base_prediction)
        if base_prediction
        else "UNAVAILABLE"
    )

    base_available = actual_base_prediction in {"REAL", "FAKE"}

    if not base_available:
        base_confidence_text = "Unavailable"
    else:
        base_confidence_text = format_percentage(base_confidence)

    actual_base_model = base_model_name or ("Base Xception" if is_video else "Base EfficientNet-B4")
    actual_proposed_model = proposed_model_name or ("Selected Xception Model" if is_video else "Selected EfficientNet-B4 Model")
    base_dataset_text = base_dataset or "FaceForensics++"
    proposed_dataset_text = proposed_dataset or "Fine-tuned Model Sequence"

    base_explain_text = "Standard prediction only"
    proposed_explain_text = "Grad-CAM visual explanation"

    def build_model_card(
        card_type: str,
        model_name: str,
        prediction_norm: str,
        confidence_text: str,
        dataset_name: str,
        explainability_text: str
    ) -> Table:
        badge_label_style = ParagraphStyle(
            name=f"CardBadge_{uuid.uuid4().hex[:6]}",
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=DARK_PINK,
        )

        card_title_style = ParagraphStyle(
            name=f"CardTitle_{uuid.uuid4().hex[:6]}",
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=DARK_TEXT,
        )

        field_label_style = ParagraphStyle(
            name=f"FieldLabel_{uuid.uuid4().hex[:6]}",
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=BODY_TEXT,
        )

        field_val_style = ParagraphStyle(
            name=f"FieldVal_{uuid.uuid4().hex[:6]}",
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=DARK_TEXT,
            alignment=2,  # TA_RIGHT
        )

        if prediction_norm == "REAL":
            pred_color = REAL_GREEN
        elif prediction_norm == "FAKE":
            pred_color = FAKE_RED
        else:
            pred_color = MUTED_TEXT

        pred_style = ParagraphStyle(
            name=f"PredVal_{uuid.uuid4().hex[:6]}",
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=12,
            textColor=pred_color,
            alignment=2,  # TA_RIGHT
        )

        card_data = [
            [
                Paragraph(card_type, badge_label_style),
                Paragraph("", badge_label_style),
            ],
            [
                Paragraph(html.escape(model_name), card_title_style),
                Paragraph("", card_title_style),
            ],
            [
                Paragraph("Prediction", field_label_style),
                Paragraph(html.escape(prediction_norm), pred_style),
            ],
            [
                Paragraph("Confidence", field_label_style),
                Paragraph(html.escape(confidence_text), field_val_style),
            ],
            [
                Paragraph("Dataset", field_label_style),
                Paragraph(html.escape(dataset_name), field_val_style),
            ],
            [
                Paragraph("Explainability", field_label_style),
                Paragraph(html.escape(explainability_text), field_val_style),
            ],
        ]

        total_width = 165 * mm
        c1 = total_width * 0.35
        c2 = total_width * 0.65

        card_table = Table(
            card_data,
            colWidths=[c1, c2],
            rowHeights=[None, None, None, None, None, None],
            hAlign="LEFT",
        )

        card_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), PALE_PINK),
                ("BACKGROUND", (0, 0), (-1, 1), LIGHT_PINK),
                ("BOX", (0, 0), (-1, -1), 1, LIGHT_BORDER),
                ("INNERGRID", (0, 2), (-1, -1), 0.5, LIGHT_BORDER),
                ("LINEBELOW", (0, 1), (1, 1), 1, PRIMARY_PINK),
                ("SPAN", (0, 0), (1, 0)),
                ("SPAN", (0, 1), (1, 1)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ])
        )

        return card_table


    baseline_card = build_model_card(
        card_type="BASELINE",
        model_name=actual_base_model,
        prediction_norm=actual_base_prediction,
        confidence_text=base_confidence_text,
        dataset_name=base_dataset_text,
        explainability_text=base_explain_text,
    )

    proposed_card = build_model_card(
        card_type="PROPOSED",
        model_name=actual_proposed_model,
        prediction_norm=prediction,
        confidence_text=format_percentage(confidence),
        dataset_name=proposed_dataset_text,
        explainability_text=proposed_explain_text,
    )

    comparison_elements = [
        heading,
        Spacer(1, 4),
        subtitle,
        Spacer(1, 16),
        KeepTogether([baseline_card]),
        Spacer(1, 16),
        KeepTogether([proposed_card]),
        Spacer(1, 16),
    ]

    for element in comparison_elements:
        elements.append(element)



def add_visual_analysis_section(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    image_path: str,
    gradcam_path: Optional[str],
    input_type: str,
) -> None:
    """
    Add uploaded media preview and Grad-CAM visualization.
    """

    elements.append(
        PageBreak()
    )

    elements.append(
        Paragraph(
            "4. Visual Analysis",
            styles["SectionTitle"],
        )
    )

    input_type_lower = str(
        input_type
    ).lower()

    if (
        input_type_lower == "image"
        and is_supported_report_image(
            image_path
        )
    ):

        elements.append(
            Paragraph(
                "4.1 Uploaded Image",
                styles["SubsectionTitle"],
            )
        )

        original_image = create_scaled_image(
            image_path=image_path,
            max_width=145 * mm,
            max_height=88 * mm,
        )

        if original_image:

            image_table = Table(
                [[original_image]],
                colWidths=[
                    157 * mm
                ],
            )

            image_table.setStyle(
                TableStyle(
                    [
                        (
                            "BACKGROUND",
                            (0, 0),
                            (-1, -1),
                            PALE_PINK,
                        ),
                        (
                            "BOX",
                            (0, 0),
                            (-1, -1),
                            0.7,
                            LIGHT_BORDER,
                        ),
                        (
                            "ALIGN",
                            (0, 0),
                            (-1, -1),
                            "CENTER",
                        ),
                        (
                            "TOPPADDING",
                            (0, 0),
                            (-1, -1),
                            8,
                        ),
                        (
                            "BOTTOMPADDING",
                            (0, 0),
                            (-1, -1),
                            8,
                        ),
                    ]
                )
            )

            elements.append(
                image_table
            )

        else:

            elements.append(
                Paragraph(
                    "The uploaded image could not be embedded in the report.",
                    styles["Body"],
                )
            )

    else:

        elements.append(
            Paragraph(
                "4.1 Uploaded Video",
                styles["SubsectionTitle"],
            )
        )

        elements.append(
            Paragraph(
                (
                    "The uploaded media is a video. ReportLab cannot "
                    "embed playable video content directly into the PDF. "
                    "The video was analysed through sampled facial frames."
                ),
                styles["Body"],
            )
        )

        video_rows = [
            (
                "Video File",
                os.path.basename(
                    image_path
                )
                if image_path
                else "Unavailable",
            ),
            (
                "Preview",
                "Available in the web application",
            ),
        ]

        elements.append(
            create_key_value_table(
                video_rows,
                styles,
            )
        )

    elements.append(
        Spacer(
            1,
            14,
        )
    )

    if input_type_lower == "image":

        elements.append(
            Paragraph(
                "4.2 Grad-CAM Heatmap",
                styles["SubsectionTitle"],
            )
        )

        gradcam_image = create_scaled_image(
            image_path=gradcam_path or "",
            max_width=145 * mm,
            max_height=88 * mm,
        )

        if gradcam_image:

            heatmap_table = Table(
                [[gradcam_image]],
                colWidths=[
                    157 * mm
                ],
            )

            heatmap_table.setStyle(
                TableStyle(
                    [
                        (
                            "BACKGROUND",
                            (0, 0),
                            (-1, -1),
                            PALE_PINK,
                        ),
                        (
                            "BOX",
                            (0, 0),
                            (-1, -1),
                            0.7,
                            LIGHT_BORDER,
                        ),
                        (
                            "ALIGN",
                            (0, 0),
                            (-1, -1),
                            "CENTER",
                        ),
                        (
                            "TOPPADDING",
                            (0, 0),
                            (-1, -1),
                            8,
                        ),
                        (
                            "BOTTOMPADDING",
                            (0, 0),
                            (-1, -1),
                            8,
                        ),
                    ]
                )
            )

            elements.append(
                heatmap_table
            )

        else:

            elements.append(
                Paragraph(
                    "The Grad-CAM heatmap was unavailable.",
                    styles["Body"],
                )
            )

        elements.append(
            Spacer(
                1,
                10,
            )
        )

        interpretation_table = Table(
            [
                [
                    Paragraph(
                        (
                            "<b>Heatmap interpretation:</b> Red and yellow "
                            "areas represent comparatively stronger activation, "
                            "while blue areas represent lower activation. "
                            "These colours show relative model attention; "
                            "they do not directly indicate that a region is "
                            "fake or authentic."
                        ),
                        styles["Note"],
                    )
                ]
            ],
            colWidths=[
                157 * mm
            ],
        )

        interpretation_table.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, -1),
                        INFO_BACKGROUND,
                    ),
                    (
                        "BOX",
                        (0, 0),
                        (-1, -1),
                        0.7,
                        INFO_BLUE,
                    ),
                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        10,
                    ),
                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        10,
                    ),
                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        8,
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        8,
                    ),
                ]
            )
        )

        elements.append(
            interpretation_table
        )


def add_forensic_interpretation_section(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    forensic_reason: Any,
) -> None:
    """
    Add deterministic forensic explanation.
    """

    elements.append(
        PageBreak()
    )

    elements.append(
        Paragraph(
            "5. Detailed Forensic Interpretation",
            styles["SectionTitle"],
        )
    )

    elements.append(
        Paragraph(
            (
                "The following explanation was generated using fixed "
                "deterministic rules applied to the prediction, confidence "
                "and measured Grad-CAM regional statistics. It was not "
                "generated by a large language model."
            ),
            styles["Body"],
        )
    )

    elements.append(
        Spacer(
            1,
            6,
        )
    )

    explanation_flowables = (
        forensic_html_to_flowables(
            forensic_reason=forensic_reason,
            styles=styles,
        )
    )

    elements.extend(
        explanation_flowables
    )


def add_region_annexure(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    region_scores: Optional[Dict[str, Any]],
    input_type: str,
) -> None:
    """
    Add Annexure A with complete regional measurements.
    """

    elements.append(
        PageBreak()
    )

    elements.append(
        Paragraph(
            "Annexure A: Facial Region Statistics",
            styles["SectionTitle"],
        )
    )

    if str(input_type).lower() != "image":

        elements.append(
            Paragraph(
                (
                    "Facial-region Grad-CAM statistics are not included "
                    "for the aggregated video result. Video analysis was "
                    "performed using frame-level model predictions."
                ),
                styles["Body"],
            )
        )

        return

    normalised_results = normalise_region_results(
        region_scores
    )

    if not normalised_results:

        elements.append(
            Paragraph(
                (
                    "Detailed facial-region statistics were unavailable. "
                    "This can occur when no face landmarks are detected, "
                    "when Grad-CAM generation fails, or when regional "
                    "analysis is not completed."
                ),
                styles["Body"],
            )
        )

        return

    table_data: List[List[Any]] = [
        [
            Paragraph(
                "Region",
                styles["TableHeader"],
            ),
            Paragraph(
                "Contribution",
                styles["TableHeader"],
            ),
            Paragraph(
                "Attention",
                styles["TableHeader"],
            ),
            Paragraph(
                "Score",
                styles["TableHeader"],
            ),
            Paragraph(
                "Mean",
                styles["TableHeader"],
            ),
            Paragraph(
                "Maximum",
                styles["TableHeader"],
            ),
            Paragraph(
                "High Pixels",
                styles["TableHeader"],
            ),
        ]
    ]

    for result in normalised_results:

        table_data.append(
            [
                Paragraph(
                    html.escape(
                        str(
                            result["region"]
                        )
                    ),
                    styles["TableCellBold"],
                ),
                Paragraph(
                    format_percentage(
                        result["percentage"]
                    ),
                    styles["TableCell"],
                ),
                Paragraph(
                    html.escape(
                        str(
                            result["attention"]
                        )
                    ),
                    styles["TableCell"],
                ),
                Paragraph(
                    format_decimal(
                        result["score"]
                    ),
                    styles["TableCell"],
                ),
                Paragraph(
                    format_decimal(
                        result["mean"]
                    ),
                    styles["TableCell"],
                ),
                Paragraph(
                    format_decimal(
                        result["max"]
                    ),
                    styles["TableCell"],
                ),
                Paragraph(
                    format_percentage(
                        result["high_pixels"]
                    ),
                    styles["TableCell"],
                ),
            ]
        )

    region_table = Table(
        table_data,
        colWidths=[
            29 * mm,
            22 * mm,
            23 * mm,
            19 * mm,
            18 * mm,
            21 * mm,
            25 * mm,
        ],
        repeatRows=1,
        hAlign="LEFT",
    )

    region_style_commands = [
        (
            "BACKGROUND",
            (0, 0),
            (-1, 0),
            LIGHT_PINK,
        ),
        (
            "TEXTCOLOR",
            (0, 0),
            (-1, 0),
            DARK_PINK,
        ),
        (
            "GRID",
            (0, 0),
            (-1, -1),
            0.45,
            LIGHT_BORDER,
        ),
        (
            "VALIGN",
            (0, 0),
            (-1, -1),
            "MIDDLE",
        ),
        (
            "TOPPADDING",
            (0, 0),
            (-1, -1),
            6,
        ),
        (
            "BOTTOMPADDING",
            (0, 0),
            (-1, -1),
            6,
        ),
        (
            "LEFTPADDING",
            (0, 0),
            (-1, -1),
            5,
        ),
        (
            "RIGHTPADDING",
            (0, 0),
            (-1, -1),
            5,
        ),
    ]

    for row_index in range(
        1,
        len(table_data),
    ):

        if row_index % 2 == 0:

            region_style_commands.append(
                (
                    "BACKGROUND",
                    (0, row_index),
                    (-1, row_index),
                    TABLE_ALTERNATE,
                )
            )

    region_table.setStyle(
        TableStyle(
            region_style_commands
        )
    )

    elements.append(
        region_table
    )

    elements.append(
        Spacer(
            1,
            14,
        )
    )

    explanation_rows = [
        (
            "Contribution",
            (
                "Relative share of measured model attention "
                "assigned to the facial region."
            ),
        ),
        (
            "Attention",
            (
                "Rule-based description of the region's relative "
                "importance compared with other analysed regions."
            ),
        ),
        (
            "Region Score",
            (
                "Combined measure calculated from regional "
                "Grad-CAM activation statistics."
            ),
        ),
        (
            "Mean",
            (
                "Average Grad-CAM activation inside the complete "
                "facial-region mask."
            ),
        ),
        (
            "Maximum",
            (
                "Strongest Grad-CAM activation measured within "
                "the facial region."
            ),
        ),
        (
            "High Pixels",
            (
                "Percentage of pixels in the region that exceeded "
                "the high-activation threshold."
            ),
        ),
    ]

    elements.append(
        create_key_value_table(
            explanation_rows,
            styles,
        )
    )


def add_video_annexure(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    input_type: str,
    fake_frames: Optional[int],
    real_frames: Optional[int],
    total_frames: Optional[int],
) -> None:
    """
    Add Annexure B for video frame statistics.
    """

    if str(input_type).lower() != "video":
        return

    elements.append(
        PageBreak()
    )

    elements.append(
        Paragraph(
            "Annexure B: Video Frame Analysis",
            styles["SectionTitle"],
        )
    )

    fake_count = safe_int(
        fake_frames
    )

    real_count = safe_int(
        real_frames
    )

    supplied_total = safe_int(
        total_frames
    )

    calculated_total = (
        fake_count + real_count
    )

    final_total = (
        supplied_total
        if supplied_total > 0
        else calculated_total
    )

    if final_total <= 0:

        elements.append(
            Paragraph(
                (
                    "Frame-level counts were not supplied to the PDF "
                    "report generator. The web application may still "
                    "display these values if they were returned by the "
                    "video-processing pipeline."
                ),
                styles["Body"],
            )
        )

        return

    fake_percentage = (
        fake_count
        / final_total
        * 100
    )

    real_percentage = (
        real_count
        / final_total
        * 100
    )

    frame_rows = [
        (
            "Total Analysed Frames",
            final_total,
        ),
        (
            "Frames Classified as FAKE",
            fake_count,
        ),
        (
            "Frames Classified as REAL",
            real_count,
        ),
        (
            "Fake Frame Percentage",
            format_percentage(
                fake_percentage
            ),
        ),
        (
            "Real Frame Percentage",
            format_percentage(
                real_percentage
            ),
        ),
    ]

    elements.append(
        create_key_value_table(
            frame_rows,
            styles,
        )
    )

    elements.append(
        Spacer(
            1,
            14,
        )
    )

    elements.append(
        Paragraph(
            (
                "The final video prediction is generated by aggregating "
                "frame-level model outputs. Individual frames may receive "
                "different predictions because face visibility, movement, "
                "compression, lighting and manipulation artefacts can change "
                "throughout the video."
            ),
            styles["Body"],
        )
    )


def add_technical_information(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    model_name: str,
    dataset_name: str,
    input_type: str,
    architecture_display_name: Optional[str] = None,
    selected_model_display_name: Optional[str] = None,
    training_sequence: Optional[str] = None,
    checkpoint_filename: Optional[str] = None,
    base_model_name: Optional[str] = None,
    base_checkpoint_filename: Optional[str] = None,
) -> None:
    """
    Add technical information and disclaimer.
    """

    elements.append(
        PageBreak()
    )

    elements.append(
        Paragraph(
            "Technical Information",
            styles["SectionTitle"],
        )
    )

    if str(input_type).lower() == "image":

        explainability = (
            "Grad-CAM + MediaPipe Face Mesh + "
            "deterministic rule-based interpretation"
        )

    else:

        explainability = (
            "Frame-level classification + "
            "deterministic prediction aggregation"
        )

    technical_rows = [
        (
            "Input Type",
            input_type,
        ),
        (
            "Model Architecture",
            model_name,
        ),
    ]

    if architecture_display_name:
        technical_rows.append(("Architecture Used", html.escape(architecture_display_name)))

    if selected_model_display_name:
        technical_rows.append(("Selected Model", html.escape(selected_model_display_name)))

    if training_sequence:
        technical_rows.append(("Training Sequence", html.escape(training_sequence)))

    if checkpoint_filename:
        technical_rows.append(("Selected Checkpoint", html.escape(checkpoint_filename)))

    if base_model_name:
        technical_rows.append(("Base Comparison Model", html.escape(base_model_name)))

    if base_checkpoint_filename:
        technical_rows.append(("Base Checkpoint", html.escape(base_checkpoint_filename)))

    technical_rows += [
        (
            "Training Dataset",
            dataset_name,
        ),
        (
            "Output Classes",
            "FAKE (class 0), REAL (class 1)",
        ),
        (
            "Explainability",
            explainability,
        ),
        (
            "Report Generation",
            "ReportLab",
        ),
        (
            "Report Timestamp",
            datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            ),
        ),
    ]

    elements.append(
        create_key_value_table(
            technical_rows,
            styles,
        )
    )

    elements.append(
        Spacer(
            1,
            18,
        )
    )

    elements.append(
        Paragraph(
            "Methodological Limitation",
            styles["SubsectionTitle"],
        )
    )

    limitation_table = Table(
        [
            [
                Paragraph(
                    (
                        "Grad-CAM identifies image regions that influenced "
                        "the neural network's prediction. It does not prove "
                        "that a highlighted region contains manipulation. "
                        "Likewise, a REAL prediction does not guarantee that "
                        "the media is authentic. Results may be influenced by "
                        "compression, resizing, lighting, occlusion, image "
                        "quality, face visibility and differences between "
                        "training and real-world data."
                    ),
                    styles["Note"],
                )
            ]
        ],
        colWidths=[
            157 * mm
        ],
    )

    limitation_table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, -1),
                    WARNING_BACKGROUND,
                ),
                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.7,
                    WARNING_ORANGE,
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    9,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    9,
                ),
            ]
        )
    )

    elements.append(
        limitation_table
    )

    elements.append(
        Spacer(
            1,
            18,
        )
    )

    elements.append(
        Paragraph(
            "Disclaimer",
            styles["SubsectionTitle"],
        )
    )

    disclaimer_table = Table(
        [
            [
                Paragraph(
                    (
                        "This report was generated automatically by the "
                        "Indian Deepfake Detection System. It is intended "
                        "to support screening, investigation and research. "
                        "It should not be treated as independent or "
                        "conclusive forensic evidence. A complete forensic "
                        "assessment should also consider metadata, source "
                        "verification, compression analysis, frequency-domain "
                        "analysis and results from additional detection methods."
                    ),
                    styles["Note"],
                )
            ]
        ],
        colWidths=[
            157 * mm
        ],
    )

    disclaimer_table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, -1),
                    PALE_PINK,
                ),
                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.7,
                    PRIMARY_PINK,
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    9,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    9,
                ),
            ]
        )
    )

    elements.append(
        disclaimer_table
    )


# ============================================================
# MAIN REPORT FUNCTION
# ============================================================

def generate_report(
    prediction,
    confidence,
    fake_prob,
    real_prob,
    image_path,
    gradcam_path,
    forensic_reason,
    region_scores,
    model_name,
    dataset_name,
    input_type,

    # --------------------------------------------------------
    # OPTIONAL BASE MODEL COMPARISON VALUES
    #
    # Existing app.py calls remain valid because every value
    # below has a default.
    # --------------------------------------------------------

    base_prediction=None,
    base_confidence=None,
    base_fake_prob=None,
    base_real_prob=None,

    base_model_name=None,
    proposed_model_name=None,

    base_dataset=None,
    proposed_dataset=None,

    base_finetuning=None,
    proposed_finetuning=None,

    base_explainability=None,
    proposed_explainability=None,

    # --------------------------------------------------------
    # OPTIONAL VIDEO FRAME VALUES
    # --------------------------------------------------------

    fake_frames=None,
    real_frames=None,
    total_frames=None,

    # --------------------------------------------------------
    # ORIGINAL UPLOADED FILENAME (before UUID renaming)
    # --------------------------------------------------------

    original_filename=None,

    # --------------------------------------------------------
    # OPTIONAL MODEL SELECTION METADATA
    # --------------------------------------------------------

    architecture_display_name=None,
    selected_model_display_name=None,
    training_sequence=None,
    checkpoint_filename=None,
    base_model_training_sequence=None,
):
    """
    Generate and save a complete forensic PDF report.

    The original required arguments are preserved, so older
    app.py calls continue to work.

    Returns:
        str:
            Local PDF path such as:

            static/reports/deepfake_report_20260722_101530_ab12cd34.pdf
    """

    # ========================================================
    # NORMALISE INPUT VALUES
    # ========================================================

    prediction = normalise_prediction(
        prediction
    )

    confidence = safe_float(
        confidence
    )

    fake_prob = safe_float(
        fake_prob
    )

    real_prob = safe_float(
        real_prob
    )

    model_name = str(
        model_name or "Unavailable"
    )

    dataset_name = str(
        dataset_name or "Unavailable"
    )

    input_type = str(
        input_type or "Image"
    ).title()

    proposed_model_name = str(
        proposed_model_name
        or model_name
    )

    proposed_dataset = str(
        proposed_dataset
        or dataset_name
    )

    # ========================================================
    # CREATE UNIQUE PDF FILE
    # ========================================================

    pdf_path = generate_unique_report_path()

    styles = create_report_styles()

    document = DeepfakeReportTemplate(
        filename=str(
            pdf_path
        ),
        styles=styles,
        title=(
            "Indian Deepfake Detection System "
            "Forensic Analysis Report"
        ),
        author=(
            "Indian Deepfake Detection System"
        ),
        subject=(
            "Automated Deepfake Detection "
            "and Explainability Report"
        ),
    )

    elements: List[Any] = []

    # ========================================================
    # BUILD REPORT SECTIONS
    # ========================================================

    add_cover_page(
        elements=elements,
        styles=styles,
        prediction=prediction,
        confidence=confidence,
        input_type=input_type,
        model_name=proposed_model_name,
        image_path=str(
            image_path or ""
        ),
        original_filename=original_filename,
    )

    add_executive_summary(
        elements=elements,
        styles=styles,
        prediction=prediction,
        confidence=confidence,
        fake_prob=fake_prob,
        real_prob=real_prob,
        model_name=proposed_model_name,
        input_type=input_type,
        region_scores=region_scores,
        architecture_display_name=architecture_display_name,
        selected_model_display_name=selected_model_display_name,
        training_sequence=training_sequence,
        checkpoint_filename=checkpoint_filename,
    )

    add_prediction_section(
        elements=elements,
        styles=styles,
        prediction=prediction,
        confidence=confidence,
        fake_prob=fake_prob,
        real_prob=real_prob,
    )

    add_comparison_section(
        elements=elements,
        styles=styles,

        base_prediction=base_prediction,
        base_confidence=base_confidence,
        base_fake_prob=base_fake_prob,
        base_real_prob=base_real_prob,

        prediction=prediction,
        confidence=confidence,
        fake_prob=fake_prob,
        real_prob=real_prob,

        base_model_name=base_model_name,
        proposed_model_name=proposed_model_name,

        base_dataset=base_dataset,
        proposed_dataset=proposed_dataset,

        base_finetuning=base_finetuning,
        proposed_finetuning=proposed_finetuning,

        base_explainability=base_explainability,
        proposed_explainability=proposed_explainability,
        input_type=input_type,
    )

    add_visual_analysis_section(
        elements=elements,
        styles=styles,
        image_path=str(
            image_path or ""
        ),
        gradcam_path=(
            str(gradcam_path)
            if gradcam_path
            else None
        ),
        input_type=input_type,
    )

    add_forensic_interpretation_section(
        elements=elements,
        styles=styles,
        forensic_reason=forensic_reason,
    )

    add_region_annexure(
        elements=elements,
        styles=styles,
        region_scores=region_scores,
        input_type=input_type,
    )

    add_video_annexure(
        elements=elements,
        styles=styles,
        input_type=input_type,
        fake_frames=fake_frames,
        real_frames=real_frames,
        total_frames=total_frames,
    )

    # Derive base checkpoint filename if architecture display name is available
    base_ckpt_filename = None
    if architecture_display_name:
        arch_low = str(architecture_display_name).lower()
        if "xception" in arch_low:
            base_ckpt_filename = "best_xception.pth"
        elif "efficientnet" in arch_low:
            base_ckpt_filename = "best_efficientnetb4.pth"

    add_technical_information(
        elements=elements,
        styles=styles,
        model_name=proposed_model_name,
        dataset_name=proposed_dataset,
        input_type=input_type,
        architecture_display_name=architecture_display_name,
        selected_model_display_name=selected_model_display_name,
        training_sequence=training_sequence,
        checkpoint_filename=checkpoint_filename,
        base_model_name=base_model_name,
        base_checkpoint_filename=base_ckpt_filename,
    )

    # ========================================================
    # GENERATE PDF
    # ========================================================

    try:

        document.build(
            elements
        )

    except Exception as error:

        print(
            "PDF document build failed:",
            error,
        )
        import traceback
        traceback.print_exc()

        # Remove an incomplete PDF if ReportLab created one.
        if pdf_path.exists():

            try:
                pdf_path.unlink()

            except OSError:
                pass

        raise

    print(
        "\n"
        "========== PDF REPORT GENERATED =========="
        "\n"
    )

    print(
        f"Report saved to: {pdf_path}"
    )

    print(
        "\n"
        "=========================================="
        "\n"
    )

    # Return the local static path.
    # app.py can convert it to /static/reports/... for the browser.
    return str(
        pdf_path
    )