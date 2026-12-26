"""Reads one uploaded file, in a process of its own: `read_one_file.py <file> <result> <megabytes> <seconds>`.

A file of a few kilobytes can unpack to gigabytes, or keep a parser busy for hours, and no parser
has a limit for all of that. The operating system has: here it ends this process, and the server goes on.
Nothing of the server is imported or known here.
"""

import logging
import resource
import sys

# More than any book. A small archive can become a table without an end, and the server works on what it gets.
THE_MOST_LETTERS = 10_000_000
THE_CODE_WITH_A_REASON = 3


class TextLimit(Exception):
    pass


def one_thread_is_enough() -> None:
    """onnxruntime starts a thread for each core of the machine, and each one reserves memory."""
    import onnxruntime

    the_session = onnxruntime.InferenceSession

    def _a_session(*args, **kwargs):
        if "sess_options" not in kwargs:
            kwargs["sess_options"] = onnxruntime.SessionOptions()
            kwargs["sess_options"].intra_op_num_threads = 1
        return the_session(*args, **kwargs)

    onnxruntime.InferenceSession = _a_session


def the_limits() -> dict:
    """What a file may cost. An archive keeps markitdown's own limits in bytes, which hold whatever its ratio is.

    A long text compresses well, and a book has more letters than the two million
    of the default: it counts each letter each time it reads it.
    """
    from markitdown import ArchiveLimits, PdfLimits

    return {
        "archive_limits": ArchiveLimits(max_compression_ratio=300.0),
        "pdf_limits": PdfLimits(max_total_chars=THE_MOST_LETTERS),
    }


def main(the_file: str, the_result: str, the_megabytes: int, the_seconds: int) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (the_seconds, the_seconds))
    if sys.platform == "linux":  # macOS knows this limit and doesn't keep it
        resource.setrlimit(resource.RLIMIT_AS, (the_megabytes << 20, the_megabytes << 20))

    one_thread_is_enough()
    from markitdown import MarkItDown

    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    the_text = MarkItDown(enable_plugins=False, **the_limits()).convert(the_file).text_content
    if len(the_text) > THE_MOST_LETTERS:
        raise TextLimit
    with open(the_result, "w", encoding="utf-8", errors="replace") as a_file:
        a_file.write(the_text)


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    except BaseException as e:
        # the type, and never the text: that can hold a part of the file
        with open(sys.argv[2], "w") as a_file:
            a_file.write(f"{type(e).__name__}{': too large' if 'Limit' in type(e).__name__ or isinstance(e, MemoryError) else ''}")
        sys.exit(THE_CODE_WITH_A_REASON)
