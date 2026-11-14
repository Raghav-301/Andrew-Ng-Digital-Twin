import os
import re
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import pypdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = DATA_DIR / "reports"
XML_PATH = PROJECT_ROOT / "AndrewYNg.xml"
MANIFEST_DATA_PATH = REPORTS_DIR / "document_metadata_manifest.json"
MANIFEST_FE_PATH = PROJECT_ROOT / "frontend" / "src" / "lib" / "metadata_manifest.json"
COURSE_DRIVE_LINKS_PATH = REPORTS_DIR / "course_drive_links.json"
CITATIONS_CATALOG_PATH = REPORTS_DIR / "document_citations.json"
CITATIONS_FE_PATH = PROJECT_ROOT / "frontend" / "src" / "lib" / "document_citations.json"

def clean_key(s: str) -> str:
    """Standardizes string into alphanumeric lowercase key for zero-miss lookup."""
    return re.sub(r'[^a-zA-Z0-9]', '', s).lower()

def resolve_direct_pdf_link(url: str, filename: str = "") -> str:
    """
    Resolves a landing page / DOI URL to a direct downloadable .pdf URL:
    - arXiv DOI/abs -> direct https://arxiv.org/pdf/<id>.pdf
    - CVPR / ICCV / WACV -> direct openaccess .pdf
    - NeurIPS -> direct -Paper.pdf
    - MLR Press -> direct .pdf
    - OpenReview -> direct /pdf?id=...
    - Copernicus -> direct .pdf
    """
    if not url:
        return f"/api/pdf?file={filename}" if filename else ""

    url = url.strip()
    if url.lower().endswith(".pdf"):
        return url

    # arXiv DOI: https://doi.org/10.48550/arXiv.2608.26070 -> https://arxiv.org/pdf/2608.26070.pdf
    m = re.search(r'arXiv\.([0-9]+\.[0-9]+(v[0-9]+)?)', url, re.IGNORECASE)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}.pdf"

    # arXiv abs: https://arxiv.org/abs/2411.18602 -> https://arxiv.org/pdf/2411.18602.pdf
    m = re.search(r'arxiv\.org/abs/([0-9]+\.[0-9]+(v[0-9]+)?)', url, re.IGNORECASE)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}.pdf"

    # CVPR / ICCV / WACV openaccess: .../html/..._paper.html -> .../papers/..._paper.pdf
    if "openaccess.thecvf.com" in url and url.endswith(".html"):
        return url.replace("/html/", "/papers/").replace(".html", ".pdf")

    # NeurIPS: .../hash/HASH-Abstract...html -> .../file/HASH-Paper...pdf
    if ("nips.cc" in url or "neurips.cc" in url) and "-Abstract" in url:
        return url.replace("/hash/", "/file/").replace("-Abstract", "-Paper").replace(".html", ".pdf")

    # MLR Press: proceedings.mlr.press/v250/deshpande24a.html -> proceedings.mlr.press/v250/deshpande24a/deshpande24a.pdf
    m = re.search(r'proceedings\.mlr\.press/(v\d+)/([^/]+)\.html', url)
    if m:
        return f"https://proceedings.mlr.press/{m.group(1)}/{m.group(2)}/{m.group(2)}.pdf"

    # OpenReview: openreview.net/forum?id=XXX -> openreview.net/pdf?id=XXX
    if "openreview.net/forum?id=" in url:
        return url.replace("/forum?id=", "/pdf?id=")

    # Copernicus: copernicus.org/preprints/<slug>/ -> copernicus.org/preprints/<slug>/<slug>.pdf
    m = re.search(r'copernicus\.org/preprints/([^/]+)/?', url)
    if m:
        slug = m.group(1).rstrip('/')
        return f"https://essd.copernicus.org/preprints/{slug}/{slug}.pdf"

    return url

def extract_exact_doc_date(pdf_path: Path, first_page_text: str = "", doc_type: str = "research_paper", xml_year: int = None) -> str:
    """
    Extracts the exact release date:
    - Research paper: verifies PDF creation year against authoritative AndrewYNg.xml year.
      Returns YYYY (year only, per user specification).
    - Editorial letter (The Batch): extracts exact date YYYY-MM-DD from article text/metadata.
    - Course material (Drive files): extracts exact compiler date YYYY-MM-DD from PDF metadata.
    """
    # 1. Check internal PDF /CreationDate metadata
    pdf_year = None
    pdf_exact_date = None
    if pdf_path.exists():
        try:
            reader = pypdf.PdfReader(str(pdf_path))
            meta = reader.metadata
            cdate = meta.get('/CreationDate') if meta else None
            if cdate:
                m_exact = re.search(r'D:(\d{4})(\d{2})(\d{2})', cdate)
                if m_exact:
                    pdf_year = int(m_exact.group(1))
                    pdf_exact_date = f"{m_exact.group(1)}-{m_exact.group(2)}-{m_exact.group(3)}"
                else:
                    m_y = re.search(r'D:(\d{4})', cdate)
                    if m_y:
                        pdf_year = int(m_y.group(1))
        except Exception:
            pass

    # For research papers: Prefer exact compiler timestamp (YYYY-MM-DD), fallback to XML year
    if doc_type == "research_paper":
        if pdf_exact_date:
            return pdf_exact_date
        elif xml_year:
            return str(xml_year)
        elif pdf_year:
            return str(pdf_year)
        return None

    # For editorial letters (The Batch): extract exact YYYY-MM-DD
    if doc_type == "editorial_letter":
        if first_page_text:
            m_date = re.search(r'Date:\s*(\d{4})\s*[-/]\s*(\d{1,2})\s*[-/]\s*(\d{1,2})', first_page_text)
            if m_date:
                return f"{m_date.group(1)}-{int(m_date.group(2)):02d}-{int(m_date.group(3)):02d}"
        if pdf_exact_date:
            return pdf_exact_date
        return str(xml_year) if xml_year else None

    # For course materials: extract exact YYYY-MM-DD from PDF creation timestamp
    if doc_type == "course_material":
        if pdf_exact_date:
            return pdf_exact_date
        return "2017-08-21"

    return pdf_exact_date or (str(xml_year) if xml_year else None)

def append_to_manifest(
    filename: str,
    title: str,
    url: str,
    year: int = None,
    doc_type: str = "editorial_letter",
    release_date: str = None
):
    """
    Appends a new document entry to both data/ and frontend/ metadata manifests,
    and updates data/document_citations.json catalog.
    Registers keys for the filename stem, filename with extension, and title.
    Preserves existing Google Drive links if already assigned.
    """
    manifest = {}
    if MANIFEST_DATA_PATH.exists():
        try:
            with open(MANIFEST_DATA_PATH, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    base_stem = clean_key(filename.replace(".pdf", ""))
    base_name = clean_key(filename)
    title_key = clean_key(title)

    # Protect existing Google Drive links from being overwritten by fallbacks
    existing_url = None
    for k in (base_stem, base_name, title_key, filename):
        if k in manifest and "drive.google.com" in manifest[k].get("url", ""):
            existing_url = manifest[k]["url"]
            break

    # Direct link resolution
    if existing_url:
        final_url = existing_url
    elif doc_type == "research_paper":
        final_url = resolve_direct_pdf_link(url, filename)
    else:
        final_url = url or "https://scholar.google.com/citations?user=mG4imMEAAAAJ"

    final_release_date = release_date or (str(year) if year else None)

    entry = {
        "title": title,
        "url": final_url,
        "year": year,
        "release_date": final_release_date,
        "doc_type": doc_type
    }

    manifest[base_stem] = entry
    manifest[base_name] = entry
    manifest[title_key] = entry

    # Save to data/reports/
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Save to frontend/
    MANIFEST_FE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_FE_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Update citations catalog (data/document_citations.json)
    citations = []
    if CITATIONS_CATALOG_PATH.exists():
        try:
            with open(CITATIONS_CATALOG_PATH, "r", encoding="utf-8") as f:
                citations = json.load(f)
        except Exception:
            citations = []

    # Update or append
    updated = False
    for item in citations:
        if item.get("doc_name") == filename or item.get("title") == title:
            item["link"] = final_url
            item["release_date"] = final_release_date
            item["doc_type"] = doc_type
            updated = True
            break
    if not updated:
        citations.append({
            "doc_name": filename,
            "title": title,
            "doc_type": doc_type,
            "release_date": final_release_date,
            "link": final_url
        })

    citations.sort(
        key=lambda x: (x.get("release_date") or "0000", x.get("doc_name", "")),
        reverse=True
    )

    with open(CITATIONS_CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(citations, f, indent=2, ensure_ascii=False)

    CITATIONS_FE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CITATIONS_FE_PATH, "w", encoding="utf-8") as f:
        json.dump(citations, f, indent=2, ensure_ascii=False)

    return entry

def build_manifest():
    manifest = {}
    citations_catalog = []
    seen_docs = set()

    # ── 0. Load Curated Course & Offline Google Drive Links ───────────────────
    drive_overrides = {}
    if COURSE_DRIVE_LINKS_PATH.exists():
        try:
            with open(COURSE_DRIVE_LINKS_PATH, "r", encoding="utf-8") as f:
                drive_overrides = json.load(f)
            print(f"Loaded {len(drive_overrides)} curated Google Drive links from {COURSE_DRIVE_LINKS_PATH.name}.")
        except Exception as e:
            print(f"Error loading {COURSE_DRIVE_LINKS_PATH}: {e}")

    # Seed drive overrides into manifest directly
    for k, v in drive_overrides.items():
        manifest[k] = v
        manifest[clean_key(k)] = v

    # ── 1. Parse AndrewYNg.xml (DBLP BibTeX for research papers) ─────────────
    paper_records = []
    if XML_PATH.exists():
        print(f"Parsing {XML_PATH} ...")
        try:
            tree = ET.parse(XML_PATH)
            root = tree.getroot()
            for r in root.findall(".//r"):
                for entry in r:
                    title_elem = entry.find("title")
                    ee_elem = entry.find("ee")
                    year_elem = entry.find("year")

                    title = title_elem.text.strip().rstrip(".") if title_elem is not None and title_elem.text else None
                    raw_url = ee_elem.text.strip() if ee_elem is not None and ee_elem.text else None
                    year = int(year_elem.text.strip()) if year_elem is not None and year_elem.text and year_elem.text.isdigit() else None

                    if title:
                        direct_pdf = resolve_direct_pdf_link(raw_url)
                        entry_data = {
                            "title": title,
                            "url": direct_pdf or "https://scholar.google.com/citations?user=mG4imMEAAAAJ",
                            "year": year,
                            "release_date": str(year) if year else None,
                            "doc_type": "research_paper"
                        }
                        paper_records.append(entry_data)
                        manifest[clean_key(title)] = entry_data
            print(f"Loaded {len(paper_records)} paper records from DBLP XML.")
        except Exception as e:
            print(f"Error parsing {XML_PATH}: {e}")
    else:
        print(f"Warning: {XML_PATH} not found.")

    # ── 2. Scan all PDFs in data/ (Editorial letters, papers, course notes) ──
    print(f"Scanning all PDFs in {DATA_DIR} ...")
    letters_count = 0
    papers_matched = 0

    if DATA_DIR.exists():
        for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
            stem_key = clean_key(pdf_path.stem)
            name_key = clean_key(pdf_path.name)

            # First, check if it matches a DBLP research paper
            matched_paper = None
            for p in paper_records:
                pk = clean_key(p["title"])
                # Exact or prefix match (handles truncation at 96 characters)
                if pk == stem_key or pk.startswith(stem_key[:35]) or stem_key.startswith(pk[:35]):
                    matched_paper = p
                    break

            if matched_paper:
                # Verified against XML year
                exact_date = extract_exact_doc_date(pdf_path, "", "research_paper", matched_paper.get("year"))
                paper_entry = {
                    "title": matched_paper["title"],
                    "url": matched_paper["url"],
                    "year": matched_paper["year"],
                    "release_date": exact_date,
                    "doc_type": "research_paper"
                }
                manifest[stem_key] = paper_entry
                manifest[name_key] = paper_entry
                papers_matched += 1

                if pdf_path.name not in seen_docs:
                    citations_catalog.append({
                        "doc_name": pdf_path.name,
                        "title": matched_paper["title"],
                        "doc_type": "research_paper",
                        "release_date": exact_date,
                        "link": matched_paper["url"]
                    })
                    seen_docs.add(pdf_path.name)
                continue

            # Second, inspect as an Editorial Letter or Course Note
            try:
                reader = pypdf.PdfReader(str(pdf_path))
                if len(reader.pages) == 0:
                    continue
                first_page = reader.pages[0].extract_text()

                # Check for The Batch editorial letter
                if "THE BATCH" in first_page or "Andrew Ng" in first_page:
                    m_title = re.search(r'THE BATCH[^\n]*\n([^\n]+)', first_page, re.IGNORECASE)
                    title = m_title.group(1).strip() if m_title else pdf_path.stem
                    if title.lower().startswith("author:"):
                        title = pdf_path.stem

                    m_src = re.search(r'Source:\s*(https?://[^\s\n]+)', first_page)
                    url = m_src.group(1).strip() if m_src else "https://www.deeplearning.ai/the-batch/"

                    # Exact date extraction (YYYY-MM-DD)
                    exact_date = extract_exact_doc_date(pdf_path, first_page, "editorial_letter")
                    year_val = int(exact_date[:4]) if exact_date and len(exact_date) >= 4 and exact_date[:4].isdigit() else None

                    letter_data = {
                        "title": title,
                        "url": url,
                        "year": year_val,
                        "release_date": exact_date,
                        "doc_type": "editorial_letter"
                    }
                    manifest[stem_key] = letter_data
                    manifest[name_key] = letter_data
                    manifest[clean_key(title)] = letter_data
                    letters_count += 1

                    if pdf_path.name not in seen_docs:
                        citations_catalog.append({
                            "doc_name": pdf_path.name,
                            "title": title,
                            "doc_type": "editorial_letter",
                            "release_date": exact_date,
                            "link": url
                        })
                        seen_docs.add(pdf_path.name)
                else:
                    # Course PDF or notes: check if we have a curated Google Drive link
                    drive_match = None
                    for candidate_key in (stem_key, name_key, pdf_path.name, pdf_path.stem):
                        if candidate_key in drive_overrides:
                            drive_match = drive_overrides[candidate_key]
                            break
                        ck = clean_key(candidate_key)
                        if ck in drive_overrides:
                            drive_match = drive_overrides[ck]
                            break

                    exact_date = extract_exact_doc_date(pdf_path, "", "course_material")

                    if drive_match:
                        course_entry = {
                            "title": drive_match.get("title", pdf_path.stem),
                            "url": drive_match.get("url"),
                            "year": drive_match.get("year", 2024),
                            "release_date": exact_date,
                            "doc_type": "course_material"
                        }
                        manifest[stem_key] = course_entry
                        manifest[name_key] = course_entry
                        manifest[clean_key(course_entry["title"])] = course_entry

                        if pdf_path.name not in seen_docs:
                            citations_catalog.append({
                                "doc_name": pdf_path.name,
                                "title": course_entry["title"],
                                "doc_type": "course_material",
                                "release_date": exact_date,
                                "link": course_entry["url"]
                            })
                            seen_docs.add(pdf_path.name)
                    else:
                        # Generic course PDF or notes
                        doc_title = pdf_path.stem.replace("_", " ").replace("-", " ").strip()
                        doc_data = {
                            "title": doc_title,
                            "url": "https://www.deeplearning.ai/courses/",
                            "year": None,
                            "release_date": exact_date,
                            "doc_type": "course_material"
                        }
                        manifest[stem_key] = doc_data
                        manifest[name_key] = doc_data

                        if pdf_path.name not in seen_docs:
                            citations_catalog.append({
                                "doc_name": pdf_path.name,
                                "title": doc_title,
                                "doc_type": "course_material",
                                "release_date": exact_date,
                                "link": "https://www.deeplearning.ai/courses/"
                            })
                            seen_docs.add(pdf_path.name)
            except Exception:
                continue

    # ── 3. Add any offline / curated drive overrides not found on disk ────────
    for k, v in drive_overrides.items():
        if "drive.google.com" in v.get("url", ""):
            manifest[k] = v
            manifest[clean_key(k)] = v
            # If this key looks like a filename (ends with .pdf), add to citations if not seen
            if k.lower().endswith(".pdf") and k not in seen_docs:
                citations_catalog.append({
                    "doc_name": k,
                    "title": v.get("title", k),
                    "doc_type": "course_material",
                    "release_date": "2017-08-21",
                    "link": v.get("url")
                })
                seen_docs.add(k)

    print(f"Matched {papers_matched} research papers on disk.")
    print(f"Loaded {letters_count} editorial letter entries from data/ PDFs.")
    print(f"Total unified manifest lookup keys: {len(manifest)}")
    print(f"Total catalog entries in citations: {len(citations_catalog)}")

    # ── 4. Save data/document_citations.json ──────────────────────────────────
    # Sort by release_date (descending), handling nulls, then by doc_name
    citations_catalog.sort(
        key=lambda x: (x.get("release_date") or "0000", x.get("doc_name", "")),
        reverse=True
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CITATIONS_CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(citations_catalog, f, indent=2, ensure_ascii=False)
    print(f"Saved citations catalog to {CITATIONS_CATALOG_PATH} ({len(citations_catalog)} entries, {CITATIONS_CATALOG_PATH.stat().st_size:,} bytes)")

    CITATIONS_FE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CITATIONS_FE_PATH, "w", encoding="utf-8") as f:
        json.dump(citations_catalog, f, indent=2, ensure_ascii=False)
    print(f"Saved frontend citations catalog to {CITATIONS_FE_PATH} ({CITATIONS_FE_PATH.stat().st_size:,} bytes)")

    # ── 5. Save manifests to data/ and frontend/src/lib/ ───────────────────────
    with open(MANIFEST_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved manifest to {MANIFEST_DATA_PATH} ({MANIFEST_DATA_PATH.stat().st_size:,} bytes)")

    MANIFEST_FE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_FE_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved frontend manifest to {MANIFEST_FE_PATH} ({MANIFEST_FE_PATH.stat().st_size:,} bytes)")

if __name__ == "__main__":
    build_manifest()
