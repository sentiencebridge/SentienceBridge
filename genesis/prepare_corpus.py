"""Download public-domain US works from Project Gutenberg for research training.

Check rights in your jurisdiction. Do not redistribute Gutenberg headers/license
as if they were model training content. Keep a provenance manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

BOOKS = {
    "alice": (11, "Lewis Carroll, Alice's Adventures in Wonderland"),
    "pride": (1342, "Jane Austen, Pride and Prejudice"),
    "sherlock": (1661, "Arthur Conan Doyle, The Adventures of Sherlock Holmes"),
    "frankenstein": (84, "Mary Shelley, Frankenstein"),
}
TRAIN = ("alice", "pride", "sherlock")
EVAL = ("frankenstein",)

def download(book_id):
    url = f"https://www.gutenberg.org/ebooks/{book_id}.txt.utf-8"
    request = Request(url, headers={"User-Agent": "CognitiveLabGenesisResearch/0.1 (noncommercial educational experiment)"})
    with urlopen(request, timeout=30) as response:
        return response.read(), response.geturl()

def strip_gutenberg(text):
    upper = text.upper()
    start = upper.find("*** START OF")
    end = upper.find("*** END OF")
    if start < 0 or end < 0 or end <= start:
        raise ValueError("Gutenberg delimiters not found; refuse unreviewed input")
    newline = text.find("\n", start)
    if newline < 0 or newline >= end:
        raise ValueError("Malformed Gutenberg header")
    return text[newline + 1:end].strip() + "\n"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="genesis/data")
    args = parser.parse_args()
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = []
    contents = {}
    for name, (book_id, title) in BOOKS.items():
        raw, url = download(book_id)
        text = strip_gutenberg(raw.decode("utf-8-sig"))
        data = text.encode("utf-8")
        contents[name] = data
        manifest.append({"name": name, "title": title, "gutenberg_id": book_id,
                         "source_url": url, "sha256": hashlib.sha256(data).hexdigest(),
                         "bytes": len(data), "split": "train" if name in TRAIN else "eval",
                         "rights_note": "Public domain in the US; verify rights elsewhere."})
    (folder / "train.txt").write_bytes(b"\n\n".join(contents[k] for k in TRAIN))
    (folder / "eval.txt").write_bytes(b"\n\n".join(contents[k] for k in EVAL))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"train_bytes": (folder / "train.txt").stat().st_size,
                      "eval_bytes": (folder / "eval.txt").stat().st_size,
                      "works": len(manifest)}))

if __name__ == "__main__":
    main()
