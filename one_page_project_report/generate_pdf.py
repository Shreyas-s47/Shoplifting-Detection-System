from pathlib import Path
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ONE_PAGE_PROJECT_REPORT.pdf"
PAGE_W, PAGE_H = A4
MARGIN = 17
NAVY = HexColor("#17365D")
PALE_BLUE = HexColor("#EAF2F8")
LINE = HexColor("#94A3B8")
TEXT = HexColor("#101828")
MUTED = HexColor("#475467")


def wrap(text, font, size, width):
    words = text.split()
    lines, line = [], ""
    for word in words:
        candidate = word if not line else f"{line} {word}"
        if stringWidth(candidate, font, size) <= width:
            line = candidate
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def paragraph(c, text, x, top, width, font="Times-Roman", size=8.3, leading=10.0, color=TEXT):
    c.setFont(font, size)
    c.setFillColor(color)
    y = top
    for line in wrap(text, font, size, width):
        c.drawString(x, y, line)
        y -= leading
    return y


def section_bar(c, label, top):
    c.setFillColor(NAVY)
    c.rect(MARGIN, top - 15, PAGE_W - 2 * MARGIN, 15, stroke=0, fill=1)
    c.setFillColor(white)
    c.setFont("Helvetica-Bold", 8.8)
    c.drawString(MARGIN + 5, top - 10.7, label)
    return top - 23


def photo_box(c, x, top, name):
    w, h = 70, 59
    c.setStrokeColor(LINE)
    c.setFillColor(PALE_BLUE)
    c.rect(x, top - h, w, h, stroke=1, fill=1)
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 7.4)
    c.drawCentredString(x + w / 2, top - 25, "PASSPORT")
    c.drawCentredString(x + w / 2, top - 34, "PHOTO")
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 5.7)
    c.drawCentredString(x + w / 2, top - 45, "Replace before printing")
    c.setFillColor(TEXT)
    c.setFont("Times-Bold", 7.5)
    c.drawCentredString(x + w / 2, top - h - 10, name)


def pipeline_box(c, x, top, width, line1, line2):
    h = 29
    c.setStrokeColor(LINE)
    c.setFillColor(Color(1, 1, 1))
    c.roundRect(x, top - h, width, h, 3, stroke=1, fill=1)
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 6.5)
    c.drawCentredString(x + width / 2, top - 11, line1)
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 5.9)
    c.drawCentredString(x + width / 2, top - 20, line2)


def arrow(c, x1, x2, y):
    c.setStrokeColor(NAVY)
    c.setLineWidth(0.8)
    c.line(x1, y, x2 - 4, y)
    c.line(x2 - 4, y, x2 - 8, y + 3)
    c.line(x2 - 4, y, x2 - 8, y - 3)


def build():
    c = canvas.Canvas(str(OUT), pagesize=A4)
    c.setTitle("AI-Assisted CCTV Shoplifting Behaviour Review System")
    c.setAuthor("Akshay S George, Rohit R, Shreyas S and Navaneeth B")

    top = PAGE_H - MARGIN
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 14)
    c.drawCentredString(PAGE_W / 2, top, "Department of Artificial Intelligence and Data Science")
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 8.4)
    c.drawCentredString(PAGE_W / 2, top - 12, "S.E.A. College of Engineering & Technology, Bengaluru")
    c.setFillColor(TEXT)
    c.setFont("Helvetica-Bold", 13.2)
    c.drawCentredString(PAGE_W / 2, top - 30, "AI-ASSISTED CCTV SHOPLIFTING BEHAVIOUR")
    c.drawCentredString(PAGE_W / 2, top - 45, "REVIEW SYSTEM USING VISION-LANGUAGE MODELS")
    c.setFont("Helvetica", 7.5)
    c.setFillColor(MUTED)
    c.drawCentredString(PAGE_W / 2, top - 57, "Academic Year 2025–2026")
    c.setStrokeColor(NAVY)
    c.setLineWidth(1.1)
    c.line(MARGIN, top - 63, PAGE_W - MARGIN, top - 63)

    box_top = top - 70
    box_h = 173
    box_x, box_w = MARGIN, PAGE_W - 2 * MARGIN
    photo_w = 160
    split_x = box_x + box_w - photo_w
    c.setStrokeColor(LINE)
    c.rect(box_x, box_top - box_h, box_w, box_h, stroke=1, fill=0)
    c.line(split_x, box_top, split_x, box_top - box_h)

    left = box_x + 7
    c.setFillColor(NAVY)
    c.setFont("Times-Bold", 10)
    c.drawString(left, box_top - 15, "Student Names and USNs")
    students = [
        ("Akshay S George", "1SP23AD001"),
        ("Rohit R", "1SP23AD024"),
        ("Shreyas S", "1SP23AD027"),
        ("Navaneeth B", "1SP23AD017"),
    ]
    y = box_top - 31
    c.setFillColor(TEXT)
    for name, usn in students:
        c.setFont("Times-Roman", 9.2)
        c.drawString(left, y, name)
        c.setFont("Times-Roman", 8.8)
        c.drawRightString(split_x - 9, y, f"({usn})")
        y -= 13
    c.setFillColor(NAVY)
    c.setFont("Times-Bold", 9.4)
    c.drawString(left, y - 2, "Contact Details")
    c.setFillColor(MUTED)
    paragraph(
        c,
        "[Insert each student's e-mail ID and mobile number if required by the department.]",
        left,
        y - 14,
        split_x - left - 9,
        font="Times-Italic",
        size=7.8,
        leading=9.1,
        color=MUTED,
    )
    guide_y = box_top - box_h + 39
    c.setFillColor(NAVY)
    c.setFont("Times-Bold", 9.6)
    c.drawString(left, guide_y, "Guide Name")
    c.setFillColor(TEXT)
    c.setFont("Times-Roman", 9.4)
    c.drawString(left + 72, guide_y, "Dr. Dhivya Karunya S")
    c.setFillColor(NAVY)
    c.setFont("Times-Bold", 9.2)
    c.drawString(left, guide_y - 14, "Department")
    c.setFillColor(TEXT)
    c.setFont("Times-Roman", 8.6)
    c.drawString(left + 72, guide_y - 14, "Artificial Intelligence and Data Science")

    photo_x1 = split_x + 8
    photo_x2 = split_x + 82
    photo_top = box_top - 8
    photo_box(c, photo_x1, photo_top, "Akshay S George")
    photo_box(c, photo_x2, photo_top, "Rohit R")
    photo_box(c, photo_x1, photo_top - 82, "Shreyas S")
    photo_box(c, photo_x2, photo_top - 82, "Navaneeth B")

    y = box_top - box_h - 5
    y = section_bar(c, "Abstract", y)
    abstract = (
        "This project is an AI-assisted CCTV review system that identifies short video periods for human inspection "
        "when concealment-like behaviour may be present. The active detector is a Qwen3-VL-2B vision-language model "
        "with an A5 LoRA adapter. It analyses eight frames from a five-second window and creates an alert with a "
        "review clip, thumbnail, suspicion score and short explanation. The system is a review aid; it does not use "
        "face recognition or make automatic accusations."
    )
    y = paragraph(c, abstract, MARGIN + 4, y - 1, PAGE_W - 2 * MARGIN - 8, size=8.05, leading=9.25)
    y -= 4

    y = section_bar(c, "Project Details", y)
    details = (
        "The prototype accepts a selected video file or webcam input. OpenCV and YOLO person detection supply the "
        "live stream, the A5 verifier scores overlapping windows, and FastAPI records alerts in SQLite. A React "
        "dashboard lets staff inspect the saved clip, add a note, and mark the alert as confirmed or false."
    )
    y = paragraph(c, details, MARGIN + 4, y - 1, PAGE_W - 2 * MARGIN - 8, size=8.0, leading=9.2)
    y -= 1
    widths = [82, 86, 94, 90, 86]
    labels = [
        ("CCTV video", "or webcam"),
        ("5-second", "video window"),
        ("A5 VLM", "suspicion score"),
        ("Alert clip", "and thumbnail"),
        ("Human review", "dashboard"),
    ]
    px = MARGIN + 4
    pipeline_top = y
    for idx, (width, label) in enumerate(zip(widths, labels)):
        pipeline_box(c, px, pipeline_top, width, *label)
        if idx < len(widths) - 1:
            arrow(c, px + width + 2, px + width + 9, pipeline_top - 14.5)
        px += width + 11
    y = pipeline_top - 34

    y = section_bar(c, "Result", y)
    result_top = y - 1
    result_h = 90
    c.setStrokeColor(LINE)
    c.rect(MARGIN, result_top - result_h, PAGE_W - 2 * MARGIN, result_h, stroke=1, fill=0)
    image_w = 151
    c.line(MARGIN + image_w, result_top, MARGIN + image_w, result_top - result_h)
    placeholder_x, placeholder_y = MARGIN + 12, result_top - 11
    c.setFillColor(PALE_BLUE)
    c.rect(placeholder_x, placeholder_y - 58, image_w - 24, 58, stroke=1, fill=1)
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 8)
    c.drawCentredString(MARGIN + image_w / 2, placeholder_y - 23, "DASHBOARD / ALERT")
    c.drawCentredString(MARGIN + image_w / 2, placeholder_y - 33, "SCREENSHOT PLACEHOLDER")
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 6.4)
    c.drawCentredString(MARGIN + image_w / 2, placeholder_y - 45, "Replace with project screenshot before print")
    result_x = MARGIN + image_w + 7
    result_text = [
        ("Active model:", "A5 Qwen3-VL-2B LoRA adapter"),
        ("Threshold:", "0.30"),
        ("Evaluation:", "150 normal videos (about 6 hours) and 25 theft events"),
        ("Measured outcome:", "0.48 event recall at 1.9 false alerts per hour"),
        ("Workflow:", "FastAPI, React, WebSocket, SQLite, clips and feedback"),
    ]
    ty = result_top - 14
    for label, value in result_text:
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 7.65)
        c.drawString(result_x, ty, label)
        offset = stringWidth(label, "Helvetica-Bold", 7.65) + 4
        c.setFillColor(TEXT)
        c.setFont("Times-Roman", 7.75)
        remainder = PAGE_W - MARGIN - result_x - offset - 3
        lines = wrap(value, "Times-Roman", 7.75, remainder)
        c.drawString(result_x + offset, ty, lines[0])
        for extra in lines[1:]:
            ty -= 8.7
            c.drawString(result_x + offset, ty, extra)
        ty -= 13
    y = result_top - result_h - 5

    y = section_bar(c, "Conclusion", y)
    conclusion = (
        "The project delivers a working CCTV review prototype with a trained VLM, real-CCTV evaluation and an operator "
        "dashboard. A5 is the best confirmed model in the current experiments because it detects more annotated events "
        "with fewer false alerts than the earlier adapter. The output remains a human-review alert. Before real-store "
        "deployment, the threshold must be calibrated on camera-specific footage and the system needs access control, "
        "retention rules and broader field evaluation."
    )
    y = paragraph(c, conclusion, MARGIN + 4, y - 1, PAGE_W - 2 * MARGIN - 8, size=8.0, leading=9.15)

    c.setStrokeColor(LINE)
    c.line(MARGIN, 23, PAGE_W - MARGIN, 23)
    c.setFillColor(MUTED)
    c.setFont("Helvetica-Oblique", 6.5)
    c.drawCentredString(
        PAGE_W / 2,
        14,
        "Replace the four passport photos, student contact details and dashboard screenshot before final printing.",
    )
    c.showPage()
    c.save()
    print(OUT)


if __name__ == "__main__":
    build()
