from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import requests


CROSSREF_URL = "https://api.crossref.org/works"
DEFAULT_INPUT = Path(__file__).parent / "refs" / "cas-refs.bib"
DEFAULT_OUTPUT = DEFAULT_INPUT
USER_AGENT = "VERA-BibAutoFiller/0.2 (mailto:replace-with-your-email@example.com)"


def fetch_metadata_crossref(title: str, min_score: float = 60.0) -> dict[str, str] | None:
    """Fetch conservative Crossref metadata for one title."""
    params = {
        "query.bibliographic": title,
        "select": "DOI,title,author,container-title,issued,volume,issue,page,score,type",
        "rows": 1,
    }
    response = requests.get(
        CROSSREF_URL,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    response.raise_for_status()
    items = response.json().get("message", {}).get("items", [])
    if not items:
        return None

    item = items[0]
    if float(item.get("score", 0.0)) < min_score:
        return None

    authors = []
    for author in item.get("author", []):
        family = author.get("family", "").strip()
        given = author.get("given", "").strip()
        if family and given:
            authors.append(f"{family}, {given}")
        elif family:
            authors.append(family)

    year = ""
    date_parts = item.get("issued", {}).get("date-parts", [])
    if date_parts and date_parts[0]:
        year = str(date_parts[0][0])

    container = ""
    if item.get("container-title"):
        container = item["container-title"][0]

    return {
        "doi": item.get("DOI", ""),
        "author": " and ".join(authors),
        "journal": container,
        "year": year,
        "volume": str(item.get("volume", "")),
        "number": str(item.get("issue", "")),
        "pages": str(item.get("page", "")).replace("-", "--"),
    }


def split_entries(text: str) -> list[str]:
    starts = [m.start() for m in re.finditer(r"(?m)^@", text)]
    if not starts:
        return [text]
    starts.append(len(text))
    return [text[starts[i] : starts[i + 1]].strip() for i in range(len(starts) - 1)]


def has_field(entry: str, field: str) -> bool:
    return re.search(rf"(?mi)^\s*{re.escape(field)}\s*=", entry) is not None


def add_field(entry: str, field: str, value: str) -> str:
    if not value or has_field(entry, field):
        return entry
    insert = f"  {field:<9}= {{{value}}},\n"
    return re.sub(r"\n\}\s*$", "\n" + insert + "}", entry)


def get_title(entry: str) -> str | None:
    match = re.search(r"(?mis)^\s*title\s*=\s*\{(.+?)\}\s*,?\s*$", entry)
    if not match:
        return None
    return re.sub(r"[{}]", "", " ".join(match.group(1).split()))


def enrich_bib(input_path: Path, output_path: Path, min_score: float) -> int:
    text = input_path.read_text(encoding="utf-8")
    entries = split_entries(text)
    updated = 0
    output_entries = []

    for entry in entries:
        title = get_title(entry)
        needs_lookup = title and any(
            not has_field(entry, field) for field in ("doi", "author", "year")
        )
        if needs_lookup:
            print(f"Looking up: {title[:90]}")
            metadata = fetch_metadata_crossref(title, min_score=min_score)
            if metadata:
                before = entry
                for field in ("doi", "author", "journal", "year", "volume", "number", "pages"):
                    entry = add_field(entry, field, metadata.get(field, ""))
                if entry != before:
                    updated += 1
                    print("  updated")
            else:
                print("  no confident Crossref match")
            time.sleep(1.0)
        output_entries.append(entry)

    output_path.write_text("\n\n".join(output_entries).rstrip() + "\n", encoding="utf-8")
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Conservatively enrich a BibTeX file with Crossref metadata.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-score", type=float, default=60.0)
    args = parser.parse_args()

    updated = enrich_bib(args.input, args.output, args.min_score)
    print(f"Done. Updated {updated} entries -> {args.output}")


if __name__ == "__main__":
    main()
