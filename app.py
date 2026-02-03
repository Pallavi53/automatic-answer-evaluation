import streamlit as st
import PyPDF2
import pytesseract
from pdf2image import convert_from_bytes
from sentence_transformers import SentenceTransformer, util

# Load AI model
model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------- TEXT EXTRACTION ----------
def extract_text(pdf):
    reader = PyPDF2.PdfReader(pdf)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text.strip()

# ---------- OCR FALLBACK ----------
def extract_text_ocr(pdf):
    images = convert_from_bytes(pdf.read())
    text = ""
    for img in images:
        text += pytesseract.image_to_string(img)
    return text.strip()

# ---------- ANSWER SPLITTING ----------
def split_answers(text):
    return text.split("Q")[1:]

# ---------- STREAMLIT UI ----------
st.title("📄 Automatic Answer Evaluation System (OCR Enabled)")

st.write("Upload model answers and student answer scripts as PDFs.")

model_pdf = st.file_uploader("Upload Model Answer PDF", type="pdf")
student_pdf = st.file_uploader("Upload Student Answer PDF", type="pdf")

if st.button("Evaluate") and model_pdf and student_pdf:

    model_text = extract_text(model_pdf)
    student_text = extract_text(student_pdf)

    # Use OCR if normal text extraction fails
    if len(student_text) < 50:
        st.warning("Low readable text detected. Using OCR for student answers.")
        student_text = extract_text_ocr(student_pdf)

    if len(model_text) < 50:
        st.warning("Low readable text detected. Using OCR for model answers.")
        model_text = extract_text_ocr(model_pdf)

    model_answers = split_answers(model_text)
    student_answers = split_answers(student_text)

    total_score = 0

    for i in range(min(len(model_answers), len(student_answers))):
        emb1 = model.encode(model_answers[i], convert_to_tensor=True)
        emb2 = model.encode(student_answers[i], convert_to_tensor=True)

        similarity = util.cos_sim(emb1, emb2)
        score = round(float(similarity) * 100, 2)

        total_score += score
        st.write(f"### Q{i+1} Score: {score}")

    final_score = round(total_score / len(model_answers), 2)
    st.success(f"🎯 Final Marks: {final_score} / 100")
