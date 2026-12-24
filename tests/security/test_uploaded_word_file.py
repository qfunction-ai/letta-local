"""An uploaded Word file can link an image instead of holding it. The server must
not open the link: it leads into the server's network, or to a file of its own."""

import http.server
import io
import threading
import zipfile

import pytest

from letta.services.file_processor.parser.markitdown_parser import MarkitdownFileParser

_WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_DRAWING = "http://schemas.openxmlformats.org/drawingml/2006"


def _a_word_file(the_link: str) -> bytes:
    the_parts = {
        "[Content_Types].xml": f'<Types xmlns="{_PACKAGE}/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        f'<Override PartName="/word/document.xml" ContentType="{_WORD}.main+xml"/></Types>',
        "_rels/.rels": f'<Relationships xmlns="{_PACKAGE}/relationships"><Relationship Id="r1" Type="{_OFFICE}/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/_rels/document.xml.rels": f'<Relationships xmlns="{_PACKAGE}/relationships"><Relationship Id="r2" Type="{_OFFICE}/image" Target="{the_link}" TargetMode="External"/></Relationships>',
        "word/document.xml": f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="{_OFFICE}" xmlns:wp="{_DRAWING}/wordprocessingDrawing" xmlns:a="{_DRAWING}/main" xmlns:pic="{_DRAWING}/picture">'
        "<w:body><w:p><w:r><w:t>the text</w:t></w:r><w:r><w:drawing><wp:inline><a:graphic><a:graphicData><pic:pic><pic:blipFill>"
        '<a:blip r:link="r2"/></pic:blipFill></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p></w:body></w:document>',
    }
    the_file = io.BytesIO()
    with zipfile.ZipFile(the_file, "w") as the_zip:
        for a_name, a_text in the_parts.items():
            the_zip.writestr(a_name, f'<?xml version="1.0"?>{a_text}')
    return the_file.getvalue()


async def test_the_server_opens_no_address(monkeypatch):
    the_requests = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            the_requests.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    for a_name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(a_name, raising=False)
    the_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=the_server.serve_forever, daemon=True).start()
    try:
        the_answer = await MarkitdownFileParser().extract_text(_a_word_file(f"http://127.0.0.1:{the_server.server_port}/inside"), _WORD)
    finally:
        the_server.shutdown()
        the_server.server_close()
    assert the_requests == []
    assert the_answer.pages[0].markdown.strip() == "the text"


@pytest.mark.parametrize("the_form", ["file://{}", "{}"])
async def test_the_server_opens_no_file_of_its_own(tmp_path, the_form):
    (tmp_path / "a-secret.png").write_bytes(b"a secret")
    the_answer = await MarkitdownFileParser().extract_text(_a_word_file(the_form.format(tmp_path / "a-secret.png")), _WORD)
    assert the_answer.pages[0].markdown.strip() == "the text"
