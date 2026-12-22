from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ONE_PAGE_PROJECT_REPORT.docx"
NAVY = "17365D"
PALE_BLUE = "EAF2F8"
LINE = "94A3B8"
TEXT = RGBColor(16, 24, 40)
MUTED = RGBColor(71, 84, 103)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_border(cell, color=LINE, size="6"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_cell_margins(cell, top=70, start=90, bottom=70, end=90):
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = tc_pr.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc_pr.append(margins)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_width(cell, width):
    cell.width = width
    tc_pr = cell._tc.get_or_add_tcPr()
    width_tag = tc_pr.find(qn("w:tcW"))
    if width_tag is None:
        width_tag = OxmlElement("w:tcW")
        tc_pr.append(width_tag)
    width_tag.set(qn("w:w"), str(int(width.inches * 1440)))
    width_tag.set(qn("w:type"), "dxa")


def add_run(paragraph, text, bold=False, size=8.2, color=TEXT, italic=False):
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.font.color.rgb = color
    return run


def compact(paragraph, after=0, before=0, line=0.92):
    fmt = paragraph.paragraph_format
    fmt.space_after = Pt(after)
    fmt.space_before = Pt(before)
    fmt.line_spacing = line


def one_line(doc, text, bold=False, size=8.2, color=TEXT, alignment=WD_ALIGN_PARAGRAPH.LEFT):
    paragraph = doc.add_paragraph()
    paragraph.alignment = alignment
    compact(paragraph)
    add_run(paragraph, text, bold=bold, size=size, color=color)
    return paragraph


def section_bar(doc, label):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell = table.cell(0, 0)
    set_cell_shading(cell, NAVY)
    set_cell_border(cell, NAVY, "4")
    set_cell_margins(cell, top=40, start=85, bottom=35, end=85)
    p = cell.paragraphs[0]
    compact(p)
    add_run(p, label, bold=True, size=8.8, color=RGBColor(255, 255, 255))
    spacer = doc.add_paragraph()
    compact(spacer, after=0, before=0, line=0.2)
    spacer.paragraph_format.line_spacing = 0.1
    return table


def photo_placeholder(cell, name):
    set_cell_shading(cell, PALE_BLUE)
    set_cell_border(cell)
    set_cell_margins(cell, top=45, start=35, bottom=40, end=35)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    compact(p, line=0.86)
    add_run(p, "PASSPORT\nPHOTO", bold=True, size=7.3, color=RGBColor(23, 54, 93))
    add_run(p, "\nReplace before printing", size=5.2, color=MUTED)
    p2 = cell.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    compact(p2, line=0.8)
    add_run(p2, name, bold=True, size=6.6)


def build():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.left_margin = Inches(0.33)
    section.right_margin = Inches(0.33)
    section.top_margin = Inches(0.31)
    section.bottom_margin = Inches(0.31)
    section.header_distance = Inches(0.1)
    section.footer_distance = Inches(0.1)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(8.2)

    p = one_line(
        doc,
        "Department of Artificial Intelligence and Data Science",
        bold=True,
        size=15,
        color=RGBColor(23, 54, 93),
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
    )
    p.paragraph_format.line_spacing = 0.9
    one_line(
        doc,
        "S.E.A. College of Engineering & Technology, Bengaluru",
        size=8.7,
        color=MUTED,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
    )
    p = one_line(
        doc,
        "AI-ASSISTED CCTV SHOPLIFTING BEHAVIOUR",
        bold=True,
        size=14,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
    )
    p.paragraph_format.space_before = Pt(2)
    one_line(
        doc,
        "REVIEW SYSTEM USING VISION-LANGUAGE MODELS",
        bold=True,
        size=14,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
    )
    one_line(doc, "Academic Year 2025–2026", size=7.8, color=MUTED, alignment=WD_ALIGN_PARAGRAPH.CENTER)

    line = doc.add_table(rows=1, cols=1)
    line_cell = line.cell(0, 0)
    set_cell_shading(line_cell, NAVY)
    set_cell_margins(line_cell, top=10, start=0, bottom=10, end=0)
    compact(line_cell.paragraphs[0], line=0.1)

    intro = doc.add_table(rows=1, cols=2)
    intro.alignment = WD_TABLE_ALIGNMENT.CENTER
    intro.autofit = False
    left, right = intro.rows[0].cells
    set_cell_width(left, Inches(5.14))
    set_cell_width(right, Inches(2.47))
    for cell in (left, right):
        set_cell_border(cell)
        set_cell_margins(cell, top=75, start=105, bottom=65, end=105)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP

    p = left.paragraphs[0]
    compact(p, line=0.9)
    add_run(p, "Student Names and USNs", bold=True, size=10.1, color=RGBColor(23, 54, 93))
    students = [
        ("Akshay S George", "1SP23AD001"),
        ("Rohit R", "1SP23AD024"),
        ("Shreyas S", "1SP23AD027"),
        ("Navaneeth B", "1SP23AD017"),
    ]
    for name, usn in students:
        p = left.add_paragraph()
        compact(p, line=0.76)
        add_run(p, name, size=8.7)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_run(p, " " * 16 + f"({usn})", size=8.55)
    p = left.add_paragraph()
    compact(p, before=3, line=0.9)
    add_run(p, "Contact Details", bold=True, size=9.3, color=RGBColor(23, 54, 93))
    p = left.add_paragraph()
    compact(p, line=0.85)
    add_run(
        p,
        "[Insert each student's e-mail ID and mobile number if required by the department.]",
        size=7.3,
        color=MUTED,
        italic=True,
    )
    p = left.add_paragraph()
    compact(p, before=8, line=0.84)
    add_run(p, "Guide Name", bold=True, size=9.2, color=RGBColor(23, 54, 93))
    add_run(p, "   Dr. Dhivya Karunya S", size=9.1)
    p = left.add_paragraph()
    compact(p, line=0.84)
    add_run(p, "Department", bold=True, size=8.9, color=RGBColor(23, 54, 93))
    add_run(p, "  Artificial Intelligence and Data Science", size=8.4)

    photos = right.add_table(rows=2, cols=2)
    photos.autofit = False
    for row in photos.rows:
        row.height = Inches(0.83)
        row.height_rule = WD_ROW_HEIGHT_RULE.EXACTLY
        for cell in row.cells:
            set_cell_width(cell, Inches(1.09))
    photo_placeholder(photos.cell(0, 0), "Akshay S George")
    photo_placeholder(photos.cell(0, 1), "Rohit R")
    photo_placeholder(photos.cell(1, 0), "Shreyas S")
    photo_placeholder(photos.cell(1, 1), "Navaneeth B")

    spacer = doc.add_paragraph()
    compact(spacer, line=0.1)

    section_bar(doc, "Abstract")
    abstract = (
        "This project is an AI-assisted CCTV review system that identifies short video periods for human inspection "
        "when concealment-like behaviour may be present. The active detector is a Qwen3-VL-2B vision-language model "
        "with an A5 LoRA adapter. It analyses eight frames from a five-second window and creates an alert with a "
        "review clip, thumbnail, suspicion score and short explanation. The system is a review aid; it does not use "
        "face recognition or make automatic accusations."
    )
    p = one_line(doc, abstract, size=7.85)
    p.paragraph_format.line_spacing = 0.93

    section_bar(doc, "Project Details")
    details = (
        "The prototype accepts a selected video file or webcam input. OpenCV and YOLO person detection supply the "
        "live stream, the A5 verifier scores overlapping windows, and FastAPI records alerts in SQLite. A React "
        "dashboard lets staff inspect the saved clip, add a note, and mark the alert as confirmed or false."
    )
    p = one_line(doc, details, size=7.85)
    p.paragraph_format.line_spacing = 0.9

    pipeline = doc.add_table(rows=1, cols=5)
    pipeline.autofit = False
    labels = [
        ("CCTV video", "or webcam"),
        ("5-second", "video window"),
        ("A5 VLM", "suspicion score"),
        ("Alert clip", "and thumbnail"),
        ("Human review", "dashboard"),
    ]
    widths = [1.38, 1.43, 1.64, 1.50, 1.43]
    for idx, cell in enumerate(pipeline.rows[0].cells):
        set_cell_width(cell, Inches(widths[idx]))
        set_cell_border(cell)
        set_cell_margins(cell, top=55, start=15, bottom=55, end=15)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        compact(p, line=0.78)
        add_run(p, labels[idx][0], bold=True, size=7.3, color=RGBColor(23, 54, 93))
        add_run(p, "\n" + labels[idx][1], size=6.5, color=MUTED)

    section_bar(doc, "Result")
    results = doc.add_table(rows=1, cols=2)
    results.autofit = False
    screenshot, metrics = results.rows[0].cells
    set_cell_width(screenshot, Inches(2.05))
    set_cell_width(metrics, Inches(5.33))
    for cell in (screenshot, metrics):
        set_cell_border(cell)
        set_cell_margins(cell, top=80, start=100, bottom=70, end=100)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_cell_shading(screenshot, PALE_BLUE)
    p = screenshot.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    compact(p, line=0.84)
    add_run(p, "DASHBOARD / ALERT\nSCREENSHOT\nPLACEHOLDER", bold=True, size=8.4, color=RGBColor(23, 54, 93))
    add_run(p, "\nReplace with project screenshot\nbefore print", size=6.3, color=MUTED)
    metric_rows = [
        ("Active model:", "A5 Qwen3-VL-2B LoRA adapter"),
        ("Threshold:", "0.30"),
        ("Evaluation:", "150 normal videos (about 6 hours) and 25 theft events"),
        ("Measured outcome:", "0.48 event recall at 1.9 false alerts per hour"),
        ("Workflow:", "FastAPI, React, WebSocket, SQLite, clips and feedback"),
    ]
    p = metrics.paragraphs[0]
    compact(p, line=0.89)
    for idx, (label, value) in enumerate(metric_rows):
        add_run(p, label + " ", bold=True, size=7.8, color=RGBColor(23, 54, 93))
        add_run(p, value, size=7.8)
        if idx < len(metric_rows) - 1:
            p.add_run("\n")

    section_bar(doc, "Conclusion")
    conclusion = (
        "The project delivers a working CCTV review prototype with a trained VLM, real-CCTV evaluation and an operator "
        "dashboard. A5 is the best confirmed model in the current experiments because it detects more annotated events "
        "with fewer false alerts than the earlier adapter. The output remains a human-review alert. Before real-store "
        "deployment, the threshold must be calibrated on camera-specific footage and the system needs access control, "
        "retention rules and broader field evaluation."
    )
    p = one_line(doc, conclusion, size=7.8)
    p.paragraph_format.line_spacing = 0.9

    footer = doc.add_paragraph()
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    compact(footer, before=5, line=0.75)
    add_run(
        footer,
        "Replace the four passport photos, student contact details and dashboard screenshot before final printing.",
        size=6.35,
        color=MUTED,
        italic=True,
    )

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
