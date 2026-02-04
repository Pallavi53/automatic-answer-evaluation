import streamlit as st
import PyPDF2
import pytesseract
from PIL import Image
from sentence_transformers import SentenceTransformer, util
import io

# Load AI model
model = SentenceTransformer("all-MiniLM-L6-v2")

st.title("📄 Automatic Answer Evaluation System (OCR Supported)")

st.write("Upload typed PDFs or handwritten answer images (JPG/PNG).")

# Uploads
model_file = st.file_uploader("Upload Model Answer (PDF or Image)", type=["pdf", "png", "jpg", "jpeg"])
student_file = st.file_uploader("Upload Student Answer (PDF or Image)", type=["pdf", "png", "jpg", "jpeg"])

# ---------- TEXT EXTRACTION ----------
def extract_text(file):
    if file.type == "application/pdf":
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()
        return text.strip()
    else:
        image = Image.open(file)
        return pytesseract.image_to_string(image)

# ---------- ANSWER SPLITTING ----------
def split_answers(text):
    return text.split("Q")[1:]

if st.button("Evaluate") and model_file and student_file:

    model_text = extract_text(model_file)
    student_text = extract_text(student_file)

    if len(model_text) < 30 or len(student_text) < 30:
        st.error("Text could not be extracted properly. Please upload clearer files.")
    else:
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
