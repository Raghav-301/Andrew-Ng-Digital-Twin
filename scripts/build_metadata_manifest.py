import os
import re
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import pypdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
XML_PATH = PROJECT_ROOT / "AndrewYNg.xml"
MANIFEST_DATA_PATH = DATA_DIR / "document_metadata_manifest.json"
MANIFEST_FE_PATH = PROJECT_ROOT / "frontend" / "src" / "lib" / "metadata_manifest.json"

def clean_key(s: str) -> str:
    """Standardizes string into alphanumeric lowercase key for zero-miss lookup."""
    return re.sub(r'[^a-zA-Z0-9]', '', s).lower()

def build_manifest():
    manifest = {}
    
    # ── 1. Parse AndrewYNg.xml (DBLP BibTeX for research papers) ─────────────
    if XML_PATH.exists():
        print(f"Parsing {XML_PATH} ...")
        try:
            tree = ET.parse(XML_PATH)
            root = tree.getroot()
            papers_count = 0
            for r in root.findall(".//r"):
                for entry in r:
                    title_elem = entry.find("title")
                    ee_elem = entry.find("ee")
                    year_elem = entry.find("year")
                    
                    title = title_elem.text.strip().rstrip(".") if title_elem is not None and title_elem.text else None
                    url = ee_elem.text.strip() if ee_elem is not None and ee_elem.text else None
                    year = int(year_elem.text.strip()) if year_elem is not None and year_elem.text and year_elem.text.isdigit() else None
                    
                    if title:
                        entry_data = {
                            "title": title,
                            "url": url or "https://scholar.google.com/citations?user=mG4imMEAAAAJ",
                            "year": year,
                            "doc_type": "research_paper"
                        }
                        # Store under alphanumeric title
                        manifest[clean_key(title)] = entry_data
                        papers_count += 1
            print(f"Loaded {papers_count} paper records from DBLP XML.")
        except Exception as e:
            print(f"Error parsing {XML_PATH}: {e}")
    else:
        print(f"Warning: {XML_PATH} not found.")

    # ── 2. Parse all The Batch editorial letter PDFs in data/ ────────────────
    print(f"Scanning editorial letter PDFs in {DATA_DIR} ...")
    letters_count = 0
    if DATA_DIR.exists():
        for pdf_path in DATA_DIR.glob("*.pdf"):
            try:
                reader = pypdf.PdfReader(str(pdf_path))
                if len(reader.pages) == 0:
                    continue
                first_page = reader.pages[0].extract_text()
                if "THE BATCH" in first_page or "Andrew Ng" in first_page:
                    # Extract title, date, url
                    m_title = re.search(r'THE BATCH[^\n]*\n([^\n]+)', first_page, re.IGNORECASE)
                    title = m_title.group(1).strip() if m_title else pdf_path.stem
                    # Clean title if it captured Author line
                    if title.lower().startswith("author:"):
                        title = pdf_path.stem
                        
                    m_date = re.search(r'Date:\s*(\d{4})[-\d]*', first_page)
                    year = int(m_date.group(1)) if m_date else None
                    
                    m_src = re.search(r'Source:\s*(https?://[^\s\n]+)', first_page)
                    url = m_src.group(1).strip() if m_src else "https://www.deeplearning.ai/the-batch/"
                    
                    letter_data = {
                        "title": title,
                        "url": url,
                        "year": year,
                        "doc_type": "editorial_letter"
                    }
                    
                    # Store under both filename key and cleaned title key
                    manifest[clean_key(pdf_path.stem)] = letter_data
                    manifest[clean_key(title)] = letter_data
                    letters_count += 1
            except Exception:
                continue

    print(f"Loaded {letters_count} editorial letter entries from data/ PDFs.")
    print(f"Total unified manifest lookup keys: {len(manifest)}")

    # ── 3. Save to data/ and frontend/src/lib/ ─────────────────────────────────
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved manifest to {MANIFEST_DATA_PATH} ({MANIFEST_DATA_PATH.stat().st_size:,} bytes)")

    MANIFEST_FE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_FE_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved frontend manifest to {MANIFEST_FE_PATH} ({MANIFEST_FE_PATH.stat().st_size:,} bytes)")

if __name__ == "__main__":
    build_manifest()

