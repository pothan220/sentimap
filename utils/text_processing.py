import spacy
from pypdf import PdfReader
from typing import List

nlp = spacy.load("en_core_web_sm")

def extract_text_from_pdf(pdf_file) -> str:
    reader = PdfReader(pdf_file)
    return "\n".join(p.extract_text() or "" for p in reader.pages)

def preprocess_text(text: str) -> List[str]:
    doc = nlp(text.lower())
    return [t.lemma_ for t in doc if not t.is_stop and t.is_alpha]
