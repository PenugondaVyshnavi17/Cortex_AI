from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def build_pdf(review: dict) -> bytes:
    output = BytesIO()
    pdf = canvas.Canvas(output, pagesize=letter)
    pdf.setTitle("Cortex AI MRI Review Report")
    pdf.drawString(50, 750, "Cortex AI — MRI Review Report")
    pdf.drawString(50, 730, f"Review ID: {review.get('id', 'N/A')}")
    pdf.drawString(50, 710, f"Image ID: {review.get('image_id', 'N/A')}")
    pdf.drawString(50, 690, f"Original AI Prediction: {review.get('prediction', 'N/A')}")
    pdf.drawString(50, 670, f"AI Score: {review.get('score', 'N/A')}")
    pdf.drawString(50, 650, f"Human Decision: {review.get('human_decision', 'pending')}")
    pdf.drawString(50, 630, f"Correction: {review.get('correction') or 'None'}")
    pdf.drawString(50, 610, f"Rejection Reason: {review.get('rejection_reason') or 'None'}")
    pdf.drawString(50, 590, f"Reviewed At: {review.get('reviewed_at') or 'Pending'}")
    pdf.drawString(50, 570, f"Approval status: {review.get('approval_status', 'draft')}")
    y = 540
    pdf.drawString(50, y, "Summary:")
    y -= 20
    summary = str(review.get("summary", ""))
    for line in [summary[i:i+95] for i in range(0, len(summary), 95)]:
        pdf.drawString(50, y, line)
        y -= 16
    y -= 10
    disclaimer = (
        "Cortex AI is a research prototype for the Mars Shot X Hackathon. It is not clinically "
        "validated and must not be used for autonomous medical diagnosis."
    )
    for line in [disclaimer[i:i+95] for i in range(0, len(disclaimer), 95)]:
        pdf.drawString(50, y, line)
        y -= 16
    pdf.showPage()
    pdf.save()
    return output.getvalue()
