"""
================================================================================
 Automated DBLP Research Paper Ingestion & PDF Acquisition Pipeline
================================================================================
Implements the unified 3-ledger cloud architecture:
 1. Bibliography Source: 'AndrewYNg.xml' (DBLP XML, auto-synced via GitHub Actions)
 2. Success Ledger: 'data/downloaded_files_registry.txt'
 3. Paywall / Exception Ledger: 'unreachable_papers.txt'

Execution Flow:
 1. Parses publication records directly from 'AndrewYNg.xml' (or fetches live from DBLP).
 2. Derives Kaggle-compliant CamelCase filename (max 100 chars total with .pdf).
 3. Dual-ledger pre-flight check:
    - If in 'downloaded_files_registry.txt' -> Skip (already acquired & verified).
    - If in 'unreachable_papers.txt' -> Skip (known commercial paywall; protects ₹0 credits).
 4. For new publications:
    - Route A: Deterministic direct URL transformation (arXiv, NeurIPS, PMLR, ACL, Nature, RSS, CVF, etc.)
    - Route B (Part 1): Direct arXiv API preprint pre-search (0 credits).
    - Route B (Part 2): Firecrawl Search Engine with local cache and 2-tier escalation (Top 5 -> Top 10).
 5. Validates binary payload (%PDF magic bytes, size > 1,000 bytes).
 6. Atomically updates 'downloaded_files_registry.txt' (or 'unreachable_papers.txt' if paywalled).
================================================================================
"""

import os
import re
import sys
import time
import json
import urllib.parse
import urllib.request
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REGISTRY_FILE = DATA_DIR / "reports" / "downloaded_files_registry.txt"
UNREACHABLE_FILE = BASE_DIR / "unreachable_papers.txt"
XML_CACHE = BASE_DIR / "AndrewYNg.xml"
SOURCE_URL = "https://dblp.org/pid/n/AndrewYNg.xml"
CACHE_FILE = BASE_DIR / "firecrawl_cache.json"

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/pdf,text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

ACRONYMS = {"ai", "llm", "gpu", "us", "agi", "dnn", "cnn", "mri", "nlp", "ml", "ocr", "rag", "rgb", "sota", "3d", "3kg"}

def sanitize_filename(name: str, max_slug_len: int = 96) -> str:
    """Creates a strictly Kaggle-compliant ASCII CamelCase slug (max 96 chars, <= 100 with .pdf)."""
    base = name[:-4] if name.endswith(".pdf") else name
    normalized = unicodedata.normalize("NFKD", base)
    for q in ["’", "‘", "'", "“", "”", '"', "`"]:
        normalized = normalized.replace(q, "")
    for sep in ["–", "—", "-", "_", "/", ",", ";", ":", "!", "?", ".", "(", ")", "[", "]", "{", "}", "$", "&", "*", "+", "=", "@", "#", "%", "^", "~", "|", "<", ">"]:
        normalized = normalized.replace(sep, " ")
    ascii_clean = normalized.encode("ascii", "ignore").decode("ascii")
    tokens = [t for t in ascii_clean.split() if t]
    camel_tokens = []
    for t in tokens:
        tl = t.lower()
        if tl in ACRONYMS:
            camel_tokens.append(tl.upper())
        elif t.isupper() and len(t) <= 4:
            camel_tokens.append(t)
        else:
            camel_tokens.append(t.capitalize())
    return "".join(camel_tokens)[:max_slug_len]

def is_pdf(data: bytes) -> bool:
    return len(data) > 1000 and data[:4] == b"%PDF"

def download_stream(url: str, timeout: int = 25) -> bytes:
    try:
        import requests
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout, stream=True)
        if resp.status_code != 200:
            return b""
        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=32768):
            if chunk:
                chunks.append(chunk)
                total += len(chunk)
                if total > 60 * 1024 * 1024:  # Cap at 60MB
                    break
        return b"".join(chunks)
    except Exception:
        try:
            req = urllib.request.Request(url, headers=HTTP_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            return b""

def convert_to_direct_pdf(u: str) -> str:
    """Deterministic URL transformation engine (Route A)."""
    if not u:
        return None

    # arXiv Preprints
    m_arxiv = re.match(r"https?://doi\.org/10\.48550/arXiv\.(.+)", u, re.IGNORECASE)
    if m_arxiv:
        return f"https://arxiv.org/pdf/{m_arxiv.group(1).strip()}"
    if "arxiv.org/abs/" in u:
        return u.replace("/abs/", "/pdf/") + ".pdf"

    # NeurIPS / NIPS Proceedings
    if "proceedings.neurips.cc/paper/" in u and "-Abstract" in u:
        new_url = u.replace("/hash/", "/file/").replace("-Abstract", "-Paper")
        return new_url[:-5] + ".pdf" if new_url.endswith(".html") else new_url + ".pdf"
    if "paper_files/paper/" in u and "-Abstract" in u:
        new_url = re.sub(r"https?://(?:papers\.nips\.cc|proceedings\.neurips\.cc)/+paper_files/", "https://proceedings.neurips.cc/paper_files/", u)
        new_url = new_url.replace("/hash/", "/file/").replace("-Abstract", "-Paper")
        return new_url[:-5] + ".pdf" if new_url.endswith(".html") else new_url + ".pdf"
    if "papers.nips.cc/paper/" in u and not u.endswith(".pdf"):
        return u + ".pdf"

    # PMLR / MLR Press
    if "proceedings.mlr.press" in u:
        if u.endswith(".pdf"):
            return u
        m_pmlr = re.match(r"https?://proceedings\.mlr\.press/([^/]+)/([^/]+)\.html$", u, re.IGNORECASE)
        if m_pmlr:
            vol, pid = m_pmlr.group(1), m_pmlr.group(2)
            return f"https://proceedings.mlr.press/{vol}/{pid}/{pid}.pdf"

    # ACL Anthology
    if "aclanthology.org/" in u and not u.endswith(".pdf"):
        return u.rstrip("/") + ".pdf"
    m_acl = re.match(r"https?://doi\.org/10\.18653/v1/(.+)", u, re.IGNORECASE)
    if m_acl:
        return f"https://aclanthology.org/{m_acl.group(1)}.pdf"

    # Nature
    m_nat = re.match(r"https?://doi\.org/10\.1038/(.+)", u, re.IGNORECASE)
    if m_nat:
        return f"https://www.nature.com/articles/{m_nat.group(1)}.pdf"

    # RSS (Robotics: Science and Systems)
    m_rss = re.match(r"https?://(?:www\.)?roboticsproceedings\.org/([^/]+)/([^/]+)\.html", u, re.IGNORECASE)
    if m_rss:
        return f"http://www.roboticsproceedings.org/{m_rss.group(1)}/{m_rss.group(2)}.pdf"

    # CVF (Open Access)
    if "openaccess.thecvf.com" in u:
        if u.endswith(".pdf"):
            return u
        m_cvf = re.match(r"https?://openaccess\.thecvf\.com/content_([^/]+)/html/(.+)_paper\.html", u, re.IGNORECASE)
        if m_cvf:
            return f"https://openaccess.thecvf.com/content_{m_cvf.group(1)}/papers/{m_cvf.group(2)}_paper.pdf"

    # Direct conference PDFs
    if "icml.cc" in u and u.endswith(".pdf"):
        return u
    if "ijcai.org" in u and u.endswith(".pdf"):
        return u
    if "jmlr.org" in u and u.endswith(".pdf"):
        return u

    if u.lower().split("?")[0].endswith(".pdf"):
        return u

    return None

def arxiv_api_search(title: str) -> str:
    """Searches arXiv API by title to find open-access preprint PDF (zero API credit cost)."""
    try:
        clean_title = re.sub(r'[^a-zA-Z0-9\s]', ' ', title).strip()
        encoded = urllib.parse.quote(f'"{clean_title}"')
        url = f"https://export.arxiv.org/api/query?search_query=ti:{encoded}&max_results=1"
        req = urllib.request.Request(url, headers={"User-Agent": "AcademicResearcher/1.0 (mailto:academic@example.org)"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            content = resp.read().decode("utf-8")
        if "<entry>" in content:
            entry = content.split("<entry>")[1]
            m_id = re.search(r'<id>https?://arxiv\.org/abs/([^<]+)</id>', entry)
            m_title = re.search(r'<title>([^<]+)</title>', entry)
            if m_id and m_title:
                arxiv_id = m_id.group(1).strip()
                found_title = m_title.group(1).strip().replace("\n", " ")
                t1 = re.sub(r'\W+', '', title).lower()
                t2 = re.sub(r'\W+', '', found_title).lower()
                if len(t1) > 10 and (t1[:25] in t2 or t2[:25] in t1):
                    return f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    except Exception:
        pass
    return None

def load_firecrawl():
    api_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from firecrawl import FirecrawlApp
        app = FirecrawlApp(api_key=api_key)
        usage = app.get_credit_usage()
        rem = getattr(usage, "remaining_credits", 0)
        print(f"  [Firecrawl] Initialized. Remaining free credits: {rem}")
        return app if rem > 0 else None
    except Exception as e:
        print(f"  [Firecrawl] Initialization notice: {e}")
        return None

def firecrawl_search(app, title: str, cache: dict, limit: int = 5) -> list:
    query = f'"{title}" site:arxiv.org OR filetype:pdf OR site:edu'
    if query in cache and len(cache[query]) >= limit:
        return cache[query][:limit]
    if not app:
        return cache.get(query, [])
    for attempt in range(2):
        try:
            time.sleep(3.0)  # Respect Firecrawl rate spacing
            res = app.search(query=query, limit=limit)
            web = getattr(res, "web", None) or (res.get("web") if isinstance(res, dict) else [])
            urls = []
            for w in web:
                u = getattr(w, "url", None) or (w.get("url") if isinstance(w, dict) else None)
                if u and u.startswith("http") and not any(s in u.lower() for s in ["google.", "bing.", "duckduckgo."]):
                    urls.append(u)
            if query in cache:
                existing = cache[query]
                combined = existing + [u for u in urls if u not in existing]
                cache[query] = combined
            else:
                cache[query] = urls
            try:
                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, indent=2)
            except Exception:
                pass
            return cache[query][:limit]
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "rate limit" in err_str:
                print(f"    [Firecrawl rate limit hit (429). Pausing 12s before retry...]")
                time.sleep(12)
            else:
                print(f"    [Firecrawl search error: {e}]")
                break
    return cache.get(query, [])

def load_registry(filepath: Path) -> set:
    if not filepath.exists():
        filepath.touch()
        return set()
    with open(filepath, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip() and not line.startswith("#"))

def load_unreachable(filepath: Path) -> set:
    if not filepath.exists():
        return set()
    unreachable = set()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fn = line.split("|")[0].strip()
            if fn.endswith(".pdf"):
                unreachable.add(fn)
    return unreachable

def main():
    print("\n" + "="*80)
    print("  AUTONOMOUS DBLP RESEARCH PAPER INGESTION & PDF PIPELINE")
    print(f"  Destination Folder: {DATA_DIR.resolve()}")
    print("="*80 + "\n")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Source DBLP XML (fetch live to detect new publications, fallback to cache)
    print("[Phase 1] Loading publication records from DBLP XML...")
    xml_content = None
    try:
        print(f"  Checking live DBLP endpoint: {SOURCE_URL}...")
        req = urllib.request.Request(SOURCE_URL, headers=HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=12) as resp:
            live_data = resp.read().decode("utf-8")
            if "<dblp>" in live_data or "<dblpperson" in live_data:
                xml_content = live_data
                with open(XML_CACHE, "w", encoding="utf-8") as f:
                    f.write(xml_content)
                print(f"  Successfully synced live DBLP XML ({len(xml_content):,} bytes).")
    except Exception as e:
        print(f"  Live DBLP fetch notice ({e}); falling back to local cache.")

    if not xml_content and XML_CACHE.exists():
        with open(XML_CACHE, "r", encoding="utf-8") as f:
            xml_content = f.read()

    if not xml_content:
        raise RuntimeError("Failed to load DBLP XML records from either live network or local cache.")

    root = ET.fromstring(xml_content)
    publications = []
    for r in root.findall("./r/*"):
        title_el = r.find("title")
        year_el = r.find("year")
        title = "".join(title_el.itertext()).strip().rstrip(".") if title_el is not None else "Untitled"
        year = int(year_el.text.strip()) if year_el is not None and year_el.text and year_el.text.isdigit() else None
        ee_tags = [ee.text.strip() for ee in r.findall("ee") if ee.text and ee.text.strip()]
        publications.append({"title": title, "year": year, "links": ee_tags})

    print(f"  Loaded {len(publications)} publication records from DBLP XML.")

    # 2. Dual-Ledger Pre-Flight Loading
    registered_files = load_registry(REGISTRY_FILE)
    unreachable_files = load_unreachable(UNREACHABLE_FILE)
    print(f"  Verified Acquired Registry: {len(registered_files)} file(s)")
    print(f"  Known Paywalled Registry:  {len(unreachable_files)} file(s)")

    # 3. Check for Pending Publications
    pending_pubs = []
    for pub in publications:
        fn = f"{sanitize_filename(pub['title'])}.pdf"
        target_path = DATA_DIR / fn
        if fn in registered_files or (target_path.exists() and target_path.stat().st_size > 1000):
            continue
        if fn in unreachable_files:
            continue
        pending_pubs.append(pub)

    if not pending_pubs:
        print("\n--> All publications in AndrewYNg.xml are fully accounted for:")
        print(f"    - {len(registered_files)} verified in {REGISTRY_FILE.name}")
        print(f"    - {len(unreachable_files)} documented in {UNREACHABLE_FILE.name} (commercial paywall)")
        print("    - 0 pending publications to acquire.")
        print("--> System is 100% up to date. Exiting cleanly.\n")
        return

    print(f"\n--> Found {len(pending_pubs)} pending publication(s) to acquire.")

    # 4. Acquisition Engine Initialization
    fc_cache = {}
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                fc_cache = json.load(f)
        except Exception:
            pass
    fc_app = load_firecrawl()

    total_downloaded = 0
    total_failed = 0
    total_bytes = 0

    for idx, pub in enumerate(pending_pubs, 1):
        title = pub["title"]
        links = pub["links"]
        filename = f"{sanitize_filename(title)}.pdf"
        target_path = DATA_DIR / filename

        print(f"\n[{idx:02d}/{len(pending_pubs)}] Processing: \"{title[:65]}...\"")
        acquired = False
        source_desc = None

        # Route A: Deterministic direct PDF conversion
        for link in links:
            direct_pdf_url = convert_to_direct_pdf(link)
            if direct_pdf_url:
                print(f"    --> [Route A Direct] {direct_pdf_url[:75]}...")
                pdf_data = download_stream(direct_pdf_url, timeout=20)
                if is_pdf(pdf_data):
                    target_path.write_bytes(pdf_data)
                    acquired = True
                    source_desc = f"Route A: {direct_pdf_url}"
                    break

        # Route B (Part 1): Direct arXiv preprint search (zero credit cost)
        if not acquired:
            arxiv_pdf_url = arxiv_api_search(title)
            if arxiv_pdf_url:
                print(f"    --> [arXiv Preprint Search] {arxiv_pdf_url}...")
                pdf_data = download_stream(arxiv_pdf_url, timeout=20)
                if is_pdf(pdf_data):
                    target_path.write_bytes(pdf_data)
                    acquired = True
                    source_desc = f"arXiv API: {arxiv_pdf_url}"

        # Route B (Part 2): Firecrawl Search Engine (Adaptive 2-Tier: Top 5 -> Top 10 Escalation)
        if not acquired and fc_app:
            print(f"    --> [Route B Firecrawl Engine (Tier 1: Top 5 Candidates)]")
            tier1_urls = firecrawl_search(fc_app, title, fc_cache, limit=5)
            sorted_tier1 = sorted(
                tier1_urls,
                key=lambda u: (0 if (u.lower().split("?")[0].endswith(".pdf") or "/pdf/" in u.lower()) else (1 if "arxiv.org" in u.lower() else 2))
            )
            for cand_url in sorted_tier1:
                direct_cand = cand_url
                if "arxiv.org/abs/" in cand_url:
                    direct_cand = cand_url.replace("/abs/", "/pdf/") + ".pdf"

                print(f"      --> Trying [Tier 1]: {direct_cand[:70]}...")
                pdf_data = download_stream(direct_cand, timeout=20)
                if is_pdf(pdf_data):
                    target_path.write_bytes(pdf_data)
                    acquired = True
                    source_desc = f"Route B Tier 1 (Firecrawl): {direct_cand}"
                    break

            if not acquired:
                print(f"    --> [Tier 1 Failed] Escalating to Tier 2: Top 10 Candidates (5 new links)...")
                tier2_urls = firecrawl_search(fc_app, title, fc_cache, limit=10)
                new_candidates = [u for u in tier2_urls if u not in tier1_urls]
                sorted_tier2 = sorted(
                    new_candidates,
                    key=lambda u: (0 if (u.lower().split("?")[0].endswith(".pdf") or "/pdf/" in u.lower()) else (1 if "arxiv.org" in u.lower() else 2))
                )
                for cand_url in sorted_tier2:
                    direct_cand = cand_url
                    if "arxiv.org/abs/" in cand_url:
                        direct_cand = cand_url.replace("/abs/", "/pdf/") + ".pdf"

                    print(f"      --> Trying [Tier 2 New]: {direct_cand[:70]}...")
                    pdf_data = download_stream(direct_cand, timeout=20)
                    if is_pdf(pdf_data):
                        target_path.write_bytes(pdf_data)
                        acquired = True
                        source_desc = f"Route B Tier 2 (Firecrawl Escalation): {direct_cand}"
                        break

        # Record Results
        if acquired and target_path.exists():
            file_size = target_path.stat().st_size
            total_bytes += file_size
            total_downloaded += 1
            registered_files.add(filename)
            with open(REGISTRY_FILE, "a", encoding="utf-8") as f:
                f.write(filename + "\n")
            # Automatically append link to citation manifest with exact date
            try:
                from automatic_database_update.build_metadata_manifest import append_to_manifest, extract_exact_doc_date
                exact_date = extract_exact_doc_date(target_path, "", "research_paper", pub.get("year"))
                append_to_manifest(
                    filename=filename,
                    title=title,
                    url=ee_tags[0] if ee_tags else "https://scholar.google.com/citations?user=mG4imMEAAAAJ",
                    year=pub.get("year"),
                    doc_type="research_paper",
                    release_date=exact_date
                )
            except Exception as me:
                pass
            print(f"    [SUCCESS] Downloaded: {filename[:55]} ({file_size // 1024} KB) via {source_desc[:40]}")
        else:
            total_failed += 1
            unreachable_files.add(filename)
            with open(UNREACHABLE_FILE, "a", encoding="utf-8") as f:
                f.write(f"{filename} | {title}\n")
            print(f"    [NOTICE] No open-access PDF available. Recorded in {UNREACHABLE_FILE.name}")

    print("\n" + "="*80)
    print("  PIPELINE EXECUTION SUMMARY")
    print(f"  Pending Processed:         {len(pending_pubs)}")
    print(f"  Successfully Acquired:     {total_downloaded} new PDF(s)")
    print(f"  Unreachable / Paywalled:   {total_failed} PDF(s)")
    print(f"  Total Data Acquired:       {total_bytes / (1024*1024):.2f} MB")
    print(f"  Master Registry Count:     {len(registered_files)} total PDF(s) in {REGISTRY_FILE.name}")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
