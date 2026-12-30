import io
import cv2
from fpdf import FPDF

def make_pdf(results, overall, threshold):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "LungScan AI report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 6, "Educational project only. Not a medical diagnosis.\n"
                   f"Average score: {overall:.2f}  Threshold: {threshold:.2f}  Slices: {len(results)}",
                   new_x="LMARGIN", new_y="NEXT")
    for prob, name, base, overlay in results[:3]:
        if pdf.get_y() > 190:
            pdf.add_page()
        safe = name.encode("latin-1", "replace").decode("latin-1")
        pdf.cell(0, 8, f"{safe}: score {prob:.2f}", new_x="LMARGIN", new_y="NEXT")
        y = pdf.get_y()
        for i, img in enumerate((base, overlay)):
            png = io.BytesIO(cv2.imencode(".png", img)[1].tobytes())
            pdf.image(png, x=10 + i * 95, y=y, w=85)
        pdf.set_y(y + 90)
    return bytes(pdf.output())
