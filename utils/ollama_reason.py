import ollama


def generate_forensic_reason(
    prediction,
    confidence,
    original_image,
    gradcam_image
):

    prompt = f"""
You are an expert digital image forensic analyst.

The deepfake detection model predicted:

Prediction: {prediction}

Confidence: {confidence:.2f}%

You are given a Grad-CAM visualization.

Generate a professional forensic report.

IMPORTANT:

Return ONLY HTML.

DO NOT use Markdown.

DO NOT use #, ##, **, or ---.

Use ONLY these HTML tags:

<h1>
<h2>
<b>
<br/>
<ul>
<li>

Sections should be:

<h1>Forensic Analysis Report</h1>

<h2>Executive Summary</h2>

<h2>Regions of Highest Attention</h2>

<h2>Facial Feature Analysis</h2>

<h2>Model Interpretation</h2>

<h2>Reliability Assessment</h2>

<h2>Conclusion</h2>

Explain which facial regions received the highest attention.

Explain why those regions are important.

Discuss:

- eyes
- nose
- mouth
- skin texture
- jawline
- hairline
- lighting
- face boundaries

Finish with a final verdict.

Return ONLY HTML.
"""

    response = ollama.chat(
        model="moondream",
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [
                    original_image,
                    gradcam_image
                ]
            }
        ]
    )

    report = response["message"]["content"]

    # Markdown headings -> HTML
    report = report.replace("## Regions of Highest Attention",
                            "<h2>Regions of Highest Attention</h2>")

    report = report.replace("## Facial Feature Analysis",
                            "<h2>Facial Feature Analysis</h2>")

    report = report.replace("## Forensic Discussion",
                            "<h2>Forensic Discussion</h2>")

    report = report.replace("## Conclusion",
                            "<h2>Conclusion</h2>")

    # Bold text
    import re
    report = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", report)

    # Bullets
    report = report.replace("- ", "• ")

    # Line breaks
    report = report.replace("\n", "<br/>")

    return report

    return response["message"]["content"]