"""Extract the rig template's base source (see n3_splice.extract_base_source)."""
import sys

from n3_splice import extract_base_source

open(sys.argv[1], "w").write(extract_base_source(sys.argv[2]))
