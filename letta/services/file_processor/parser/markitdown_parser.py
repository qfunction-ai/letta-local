import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from mistralai.client.models import OCRPageObject, OCRResponse, OCRUsageInfo

from letta.log import get_logger
from letta.otel.tracing import trace_method
from letta.services.file_processor.file_types import is_simple_text_mime_type
from letta.services.file_processor.parser import read_one_file
from letta.services.file_processor.parser.base_parser import FileParser
from letta.settings import settings

logger = get_logger(__name__)

# Threads of its own, that only wait for the processes: a slow file keeps nobody else waiting, but the next files.
_THE_READERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="file-reader")


def _read(content: bytes, the_ending: str) -> str:
    the_megabytes, the_seconds = settings.file_parser_memory_mb, settings.file_parser_seconds
    with tempfile.TemporaryDirectory() as a_folder:
        the_file, the_result = os.path.join(a_folder, "file" + the_ending), os.path.join(a_folder, "text")
        with open(the_file, "wb") as a_file:
            a_file.write(content)
        # none of the server's secrets, and the same packages
        the_environment = {"PATH": os.defpath, "HOME": a_folder, "TMPDIR": a_folder, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        # without these, a machine with many cores has reserved all the memory before the file is opened
        the_environment |= {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2"}
        the_command = [sys.executable, "-P", read_one_file.__file__, the_file, the_result, str(the_megabytes), str(the_seconds)]
        nothing = subprocess.DEVNULL
        the_process = subprocess.Popen(
            the_command, env=the_environment, cwd=a_folder, stdin=nothing, stdout=nothing, stderr=nothing, start_new_session=True
        )
        try:
            the_code = the_process.wait(the_seconds)
        except BaseException as e:
            with contextlib.suppress(OSError):
                os.killpg(the_process.pid, signal.SIGKILL)  # and what it started
            the_process.wait()
            if isinstance(e, subprocess.TimeoutExpired):
                raise ValueError(f"Reading the file took longer than {the_seconds} seconds.") from None
            raise
        if the_code not in (0, read_one_file.THE_CODE_WITH_A_REASON):
            raise ValueError("The file couldn't be read (it took too long or needed too much memory).")
        with open(the_result, encoding="utf-8") as a_file:
            the_text = a_file.read(read_one_file.THE_MOST_LETTERS)
        if the_code:
            raise ValueError(f"The file couldn't be read ({the_text[:200]}).")
        return the_text


class MarkitdownFileParser(FileParser):
    """Markitdown-based file parsing for documents"""

    def __init__(self, model: str = "markitdown"):
        self.model = model

    @trace_method
    async def extract_text(self, content: bytes, mime_type: str) -> OCRResponse:
        """Extract text using markitdown."""
        try:
            # Handle simple text files directly
            if is_simple_text_mime_type(mime_type):
                logger.info(f"Extracting text directly (no processing needed): {self.model}")
                text = content.decode("utf-8", errors="replace")
                return OCRResponse(
                    model=self.model,
                    pages=[
                        OCRPageObject(
                            index=0,
                            markdown=text,
                            images=[],
                            dimensions=None,
                        )
                    ],
                    usage_info=OCRUsageInfo(pages_processed=1),
                    document_annotation=None,
                )

            logger.info(f"Extracting text using markitdown: {self.model}")

            text_content = await asyncio.get_running_loop().run_in_executor(_THE_READERS, _read, content, self._get_file_extension(mime_type))

            return OCRResponse(
                model=self.model,
                pages=[
                    OCRPageObject(
                        index=0,
                        markdown=text_content,
                        images=[],
                        dimensions=None,
                    )
                ],
                usage_info=OCRUsageInfo(pages_processed=1),
                document_annotation=None,
            )

        except Exception as e:
            logger.error(f"Markitdown text extraction failed: {str(e)}")
            raise

    def _get_file_extension(self, mime_type: str) -> str:
        """Get file extension based on MIME type for markitdown processing."""
        mime_to_ext = {
            "application/pdf": ".pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
            "application/vnd.ms-excel": ".xls",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
            "text/csv": ".csv",
            "application/json": ".json",
            "text/xml": ".xml",
            "application/xml": ".xml",
        }
        return mime_to_ext.get(mime_type, ".txt")
