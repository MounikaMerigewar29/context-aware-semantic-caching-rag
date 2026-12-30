"""Small helpers shared by the test modules."""

from io import BytesIO

from pypdf import PdfReader, PdfWriter


def escape_pdf_text(text: str) -> str:
    """Escape characters that have special meaning inside a PDF string."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages: list[str], password: str | None = None) -> bytes:
    """Build a small real PDF with text on each page, optionally encrypted.

    The PDF is assembled directly in tests so the project does not need an
    extra PDF-generation library just for testing.
    """
    objects: list[bytes] = []

    # Object 1: document catalog, object 2: page tree, object 3: Helvetica font.
    page_object_numbers = [4 + 2 * index for index in range(len(pages))]
    kids = " ".join(f"{number} 0 R" for number in page_object_numbers)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode()
    )
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    )

    # Every page has a page object and a content-stream object.
    for index, text in enumerate(pages):
        content_object_number = 5 + 2 * index

        commands = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for line in text.split("\n"):
            commands.append(f"({escape_pdf_text(line)}) Tj")
            commands.append("T*")
        commands.append("ET")

        stream = "\n".join(commands).encode("latin-1")
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {content_object_number} 0 R >>"
            ).encode()
        )
        objects.append(
            b"<< /Length "
            + str(len(stream)).encode()
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]

    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode())
        pdf.extend(body + b"\n")
        pdf.extend(b"endobj\n")

    xref_position = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    )
    pdf.extend(trailer.encode())

    raw_pdf = bytes(pdf)

    if password is not None:
        writer = PdfWriter(clone_from=BytesIO(raw_pdf))
        writer.encrypt(user_password=password, owner_password=password)
        encrypted = BytesIO()
        writer.write(encrypted)
        return encrypted.getvalue()

    return raw_pdf


def saved_files(upload_directory) -> list:
    """Return files in the upload directory, or an empty list if it is absent."""
    if not upload_directory.exists():
        return []
    return list(upload_directory.iterdir())


def read_pdf_pages(path) -> list[str]:
    """Extract the text of every page from a saved PDF on disk."""
    return [page.extract_text() or "" for page in PdfReader(path).pages]
