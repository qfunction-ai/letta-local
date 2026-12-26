"""Uploaded files: an ordinary one is read, also a long one, and one that would fill the memory is refused."""

import io
import zipfile

import pytest

from letta.services.file_processor.parser.markitdown_parser import MarkitdownFileParser

_A_WORD_FILE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_THE_TYPES = """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"""
_THE_LINKS = """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1"
Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"""


def _a_word_file(the_paragraph, how_often):
    the_text = f"<w:p><w:r><w:t>{the_paragraph}</w:t></w:r></w:p>" * how_often
    the_document = f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{the_text}</w:body></w:document>'
    the_file = io.BytesIO()
    with zipfile.ZipFile(the_file, "w", zipfile.ZIP_DEFLATED) as an_archive:
        for a_name, a_content in (("[Content_Types].xml", _THE_TYPES), ("_rels/.rels", _THE_LINKS), ("word/document.xml", the_document)):
            an_archive.writestr(a_name, a_content)
    return the_file.getvalue()


def _a_pdf(the_pages, the_lines):
    """The smallest PDF with text: each page has its own content."""
    the_kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(the_pages))
    the_parts = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{the_kids}] /Count {the_pages} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i in range(the_pages):
        the_text = "BT /F1 9 Tf 40 800 Td 12 TL " + " ".join(f"(page {i} line {k} of a long book) Tj T*" for k in range(the_lines)) + " ET"
        the_parts.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        the_parts.append(f"<< /Length {len(the_text)} >>\nstream\n{the_text}\nendstream")
    the_file, the_places = "%PDF-1.4\n", []
    for i, a_part in enumerate(the_parts, 1):
        the_places.append(len(the_file))
        the_file += f"{i} 0 obj\n{a_part}\nendobj\n"
    the_table = "".join(f"{a_place:010d} 00000 n \n" for a_place in the_places)
    the_size = len(the_parts) + 1
    the_file += f"xref\n0 {the_size}\n0000000000 65535 f \n{the_table}trailer\n<< /Size {the_size} /Root 1 0 R >>\nstartxref\n{len(the_file)}\n%%EOF"
    return the_file.encode("latin-1")


async def _read(the_content, the_type):
    return (await MarkitdownFileParser().extract_text(the_content, the_type)).pages[0].markdown


@pytest.mark.asyncio
async def test_a_long_text_that_repeats_itself_is_read():
    """It compresses a hundred times and more, like a table with the same words in each row."""
    the_file = _a_word_file("the same words in each row of a table " * 5, 8_000)
    with zipfile.ZipFile(io.BytesIO(the_file)) as an_archive:
        the_part = an_archive.getinfo("word/document.xml")
        assert the_part.file_size / the_part.compress_size > 100
    assert (await _read(the_file, _A_WORD_FILE)).count("the same words") == 40_000


@pytest.mark.asyncio
async def test_a_pdf_is_read():
    the_text = await _read(_a_pdf(3, 40), "application/pdf")
    assert "page 0 line 0 of" in the_text and "page 2 line 39 of" in the_text


@pytest.mark.asyncio
async def test_a_file_that_would_fill_the_memory_is_refused():
    with pytest.raises(Exception, match="limit exceeded"):
        await _read(_a_word_file("0" * 1_000_000, 40), _A_WORD_FILE)


def test_a_book_of_seven_hundred_pages_fits():
    """Tried with a real one: two million letters, each read more than once."""
    from letta.services.file_processor.parser.markitdown_parser import _the_limits

    assert _the_limits()["pdf_limits"].max_total_chars >= 10_000_000
