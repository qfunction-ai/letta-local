"""Uploaded files: an ordinary one is read, also a long one, and one that would fill the memory is refused."""

import asyncio
import io
import subprocess
import sys
import time
import zipfile
import zlib
from pathlib import Path

import pytest

from letta.services.file_processor.parser import read_one_file
from letta.services.file_processor.parser.markitdown_parser import MarkitdownFileParser
from letta.settings import settings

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
    with pytest.raises(ValueError, match="couldn't be read"):
        await _read(_a_word_file("0" * 1_000_000, 40), _A_WORD_FILE)


def test_a_book_of_seven_hundred_pages_fits():
    """Tried with a real one: two million letters, each read more than once."""
    from letta.services.file_processor.parser.read_one_file import the_limits

    assert the_limits()["pdf_limits"].max_total_chars >= 10_000_000


def _a_pdf_with(the_stream, the_filters):
    the_file = _a_pdf(1, 1).decode("latin-1")
    the_start, the_end = the_file.index("<< /Length"), the_file.index("\nendstream")
    the_new = f"<< /Length {len(the_stream)} /Filter {the_filters} >>\nstream\n"
    return (the_file[:the_start] + the_new).encode("latin-1") + the_stream + the_file[the_end:].encode("latin-1")


@pytest.mark.asyncio
async def test_a_small_file_that_unpacks_to_gigabytes_harms_nobody(monkeypatch):
    """No limit of the parser sees it. The operating system ends its process, and only that. On macOS, the time does."""
    monkeypatch.setattr(settings, "file_parser_seconds", 12)
    a_packer = zlib.compressobj(9)
    the_blanks = b"".join([a_packer.compress(b" " * 10_000_000) for _ in range(400)] + [a_packer.flush()])
    the_file = _a_pdf_with(zlib.compress(the_blanks, 9), "[/FlateDecode /FlateDecode]")
    assert len(the_file) < 20_000
    with pytest.raises(ValueError, match=r"couldn't be read|took longer"):
        await _read(the_file, "application/pdf")
    assert "page 0 line 0 of" in await _read(_a_pdf(1, 1), "application/pdf")


@pytest.mark.asyncio
async def test_a_file_that_takes_too_long_is_given_up(monkeypatch):
    monkeypatch.setattr(settings, "file_parser_seconds", 1)
    with pytest.raises(ValueError, match=r"took longer than 1 seconds|too long"):
        await _read(_a_pdf(300, 45), "application/pdf")


@pytest.mark.asyncio
async def test_the_process_knows_nothing_of_the_server(monkeypatch, tmp_path):
    """Its own environment holds no password and no key."""
    monkeypatch.setenv("LETTA_SERVER_PASSWORD", "a-secret")
    a_program = tmp_path / "shows_its_environment.py"
    a_program.write_text("import os, sys\nopen(sys.argv[2], 'w').write(' '.join(os.environ))")
    monkeypatch.setattr(read_one_file, "__file__", str(a_program))
    the_names = set((await _read(b"x", "application/pdf")).split())
    the_limits = {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MALLOC_ARENA_MAX"}
    the_folders = {"PATH", "HOME", "TMPDIR", "PYTHONPATH"}
    assert the_limits < the_names <= the_limits | the_folders | {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}, the_names


def _another_program(monkeypatch, tmp_path, the_text):
    a_program = tmp_path / "another_program.py"
    a_program.write_text("import os, subprocess, sys, time\n" + the_text)
    monkeypatch.setattr(read_one_file, "__file__", str(a_program))


@pytest.mark.asyncio
async def test_a_small_archive_with_a_table_without_an_end_is_refused():
    """One long first row and many short ones: each row is filled up to the length of the first."""
    the_archive = io.BytesIO()
    with zipfile.ZipFile(the_archive, "w", zipfile.ZIP_DEFLATED) as a_zip:
        a_zip.writestr("a.csv", b"name,size,city" + b"," * 15_000 + b"\n" + b"a\n" * 1_000)
    assert len(the_archive.getvalue()) < 300
    with pytest.raises(ValueError, match="TextLimit: too large"):
        await _read(the_archive.getvalue(), "application/pdf")


@pytest.mark.asyncio
async def test_the_server_takes_no_more_letters_than_that(monkeypatch, tmp_path):
    monkeypatch.setattr(read_one_file, "THE_MOST_LETTERS", 5)
    _another_program(monkeypatch, tmp_path, "open(sys.argv[2], 'w').write('0123456789')")
    assert await _read(b"x", "application/pdf") == "01234"


def test_the_reader_needs_one_thread_and_not_one_for_each_core():
    the_text = (
        "import sys; sys.path.insert(0, sys.argv[1]); import read_one_file as r; r.one_thread_is_enough(); import magika; "
        "print(magika.Magika()._onnx_session.get_session_options().intra_op_num_threads)"
    )
    the_folder = str(Path(read_one_file.__file__).parent)
    the_end = subprocess.run([sys.executable, "-c", the_text, the_folder], capture_output=True, text=True, timeout=60)
    assert the_end.stdout.strip() == "1", the_end.stderr


@pytest.mark.asyncio
async def test_what_the_reader_started_ends_with_it(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "file_parser_seconds", 2)
    the_sign = tmp_path / "is_alive"
    a_child = f"import time; [(open({str(the_sign)!r}, 'w').write(str(i)), time.sleep(0.1)) for i in range(200)]"
    _another_program(monkeypatch, tmp_path, f"subprocess.Popen([sys.executable, '-c', {a_child!r}])\ntime.sleep(60)")
    with pytest.raises(ValueError, match="took longer than 2 seconds"):
        await _read(b"x", "application/pdf")
    the_last = the_sign.read_text()
    await asyncio.sleep(1)
    assert the_sign.read_text() == the_last


@pytest.mark.asyncio
@pytest.mark.parametrize("the_end", ["os.abort()", "sys.exit(1)"])
async def test_a_crash_of_the_reader_says_nothing_of_the_file(monkeypatch, tmp_path, the_end):
    _another_program(monkeypatch, tmp_path, f"open(sys.argv[2], 'w').write('a secret')\nprint('a secret', file=sys.stderr, flush=True)\n{the_end}")
    with pytest.raises(ValueError, match="couldn't be read") as the_error:
        await _read(b"x", "application/pdf")
    assert "secret" not in str(the_error.value)


@pytest.mark.asyncio
async def test_nobody_waits_while_a_long_text_is_searched():
    from letta.security.hidden_unicode import normalize_and_audit

    the_steps = []

    async def _somebody_else():
        while True:
            the_steps.append(time.monotonic())
            await asyncio.sleep(0.02)

    somebody_else = asyncio.create_task(_somebody_else())
    await asyncio.sleep(0)
    the_text = "a long text. " * 200_000
    assert await normalize_and_audit(the_text, None, seam="file_ingest", file_ingest=True) == the_text
    somebody_else.cancel()
    assert len(the_steps) > 5
