# Builds data/shakespeare_complete.txt from Project Gutenberg ebook #100 (all 37 plays, the sonnets and poems, ~5.4MB).
# Usage: python get_complete_works.py [already-downloaded pg100.txt]
import argparse, sys, urllib.request
from common import data_path

URLS = [  # gutenberg.org often answers 503 to scripts; the pglaf mirror is slow but reliable
    "https://www.gutenberg.org/cache/epub/100/pg100.txt",
    "https://gutenberg.pglaf.org/1/0/100/100-0.txt",
]
# Curly quotes and dashes would add 5 extra chars to the vocab; Tiny Shakespeare uses plain ASCII.
ASCII = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "--", "…": "...", "﻿": None})

def fetch():
    for url in URLS:
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=600).read().decode()
        except OSError as e:
            print(f"{url}: {e}")
    sys.exit("all mirrors failed")

# The plays and poems alone, in plain ASCII with Unix line endings.
def clean(text):
    start = text.index("\n", text.index("*** START OF")) + 1  # drop the Gutenberg header and footer lines
    end = text.index("*** END OF")
    return text[start:end].strip().translate(ASCII).replace("\r\n", "\n") + "\n"

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("pg100", nargs="?", help="an already-downloaded pg100.txt (default: download it)")
    args = p.parse_args(argv)
    text = clean(open(args.pg100, encoding="utf-8").read() if args.pg100 else fetch())
    open(data_path("shakespeare_complete.txt"), "w").write(text)
    print(f"{len(text):,} chars, {len(set(text))} distinct")

if __name__ == "__main__":
    main()
