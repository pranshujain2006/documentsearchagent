
from pypdf import PdfReader



def load_pdf(file_path):
    if PdfReader is None:
        raise ImportError("pypdf is not installed. Install it with `pip install pypdf` to load PDF files.")

    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    return text