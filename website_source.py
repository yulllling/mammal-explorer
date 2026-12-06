from pathlib import Path
import gzip
import json
import re

ROOT = Path(__file__).resolve().parent

def original_html():
    compressed = (ROOT / "website_part1.bin").read_bytes() + (ROOT / "website_part2.bin").read_bytes()
    return gzip.decompress(compressed).decode("utf-8")

def original_photos():
    match = re.search(r"const photoMap=(\{[^\n]*\});", original_html())
    return json.loads(match.group(1))
