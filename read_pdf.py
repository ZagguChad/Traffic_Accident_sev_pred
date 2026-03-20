try:
    import pypdf
    reader = pypdf.PdfReader("f:/phase_01/base_phase_01.pdf")
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    with open("f:/phase_01/pdf_text.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print("Success with pypdf")
except ImportError:
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader("f:/phase_01/base_phase_01.pdf")
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        with open("f:/phase_01/pdf_text.txt", "w", encoding="utf-8") as f:
            f.write(text)
        print("Success with PyPDF2")
    except ImportError:
        try:
            import fitz # PyMuPDF
            doc = fitz.open("f:/phase_01/base_phase_01.pdf")
            text = ""
            for page in doc:
                text += page.get_text() + "\n"
            with open("f:/phase_01/pdf_text.txt", "w", encoding="utf-8") as f:
                f.write(text)
            print("Success with PyMuPDF")
        except ImportError:
            print("Failed to import any pdf library. Please install pypdf, PyPDF2 or PyMuPDF")
