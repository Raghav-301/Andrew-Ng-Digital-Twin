"""
================================================================================
  Andrew Ng Letters & Essays Ingestion Pipeline
================================================================================
Autonomously extracts and renders Andrew Ng's editorial letters and essays from:
  - https://www.andrewng.org/writing
  - https://www.deeplearning.ai/the-batch/tag/letters/

Part of Stage 1 (Multi-Source Acquisition Engine):
  - Ingests clean web essays and renders them into vector PDFs.
  - Saves all documents into the shared 'data/' folder.
  - Maintains deduplication synchronization with 'data/downloaded_files_registry.txt'.
  - Prepares structured PDFs for the downstream IBM Docling Multimodal RAG pipeline.
================================================================================
"""

import os
import re
import sys
import time
import json
import requests
from pathlib import Path
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REGISTRY_FILE = DATA_DIR / "reports" / "downloaded_files_registry.txt"

ANDREW_WRITING_URL = "https://www.andrewng.org/writing"
DEEPLEARNING_BASE_URL = "https://www.deeplearning.ai"
TAG_LETTERS_URL = f"{DEEPLEARNING_BASE_URL}/the-batch/tag/letters"

FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "")

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
}

def fetch_page_html(url: str, timeout: int = 15) -> str:
    """
    Fetches HTML content with Cloudflare bypass fallback:
    1. Attempts direct HTTP GET (fast on residential IPs / local environments).
    2. If blocked by Cloudflare (Status 403) or error occurs, falls back
       to Firecrawl API using FIRECRAWL_API_KEY to bypass Cloudflare on CI / cloud runners.
    """
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
        if resp.status_code == 200:
            return resp.text
        if resp.status_code == 403:
            print(f"      [Cloudflare 403 Detected on {url}] Engaging Firecrawl bypass...", flush=True)
    except Exception as e:
        print(f"      [Request Notice: {e}] Falling back to Firecrawl...", flush=True)

    api_key = os.getenv("FIRECRAWL_API_KEY", "") or FIRECRAWL_API_KEY
    if api_key:
        try:
            fc_url = "https://api.firecrawl.dev/v1/scrape"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "url": url,
                "formats": ["html"]
            }
            fc_resp = requests.post(fc_url, headers=headers, json=payload, timeout=30)
            if fc_resp.status_code == 200:
                data = fc_resp.json()
                html = data.get("data", {}).get("html", "")
                if html:
                    return html
            else:
                print(f"      [Warning] Firecrawl returned status {fc_resp.status_code}: {fc_resp.text[:150]}", flush=True)
        except Exception as err:
            print(f"      [Warning] Firecrawl scrape failed: {err}", flush=True)

    return ""

import unicodedata

ACRONYMS = {"ai", "llm", "gpu", "us", "agi", "dnn", "cnn", "mri", "nlp", "ml", "ocr", "rag", "rgb", "sota", "3d", "3kg"}

def sanitize_filename(title: str, prefix: str = "", max_slug_len: int = 96) -> str:
    """
    Creates a strictly Kaggle-compliant ASCII CamelCase filename:
    - Normalizes Unicode typography (NFKD) and converts smart quotes / dashes to ASCII.
    - Converts delimiters to spaces and capitalizes tokens into CamelCase.
    - Preserves acronyms (AI, LLM, GPU, US, 3D).
    - Caps slug at max_slug_len (default 96 chars, ensuring total filename <= 100 chars with .pdf).
    """
    base = title[:-4] if title.endswith(".pdf") else title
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
    slug = "".join(camel_tokens)[:max_slug_len]
    return f"{prefix}{slug}.pdf"


def load_registry() -> set:
    """Loads all existing filenames from the centralized downloaded files registry."""
    if not REGISTRY_FILE.exists():
        return set()
    with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}

def append_to_registry(filename: str):
    """Appends a newly acquired document filename to the centralized downloaded files registry."""
    with open(REGISTRY_FILE, "a", encoding="utf-8") as f:
        f.write(filename + "\n")


def discover_letters(registry: set, full_scan: bool = False, max_pages: int = 50) -> list:
    """
    Crawls andrewng.org/writing and paginates through the-batch/tag/letters/
    to discover all available letters. Supports early-exit when all letters on a page
    are already logged in the registry.
    """
    discovered = []
    seen_urls = set()

    # 1. Inspect andrewng.org/writing for featured letters
    print("[1/2] Scanning https://www.andrewng.org/writing for featured letters...", flush=True)
    try:
        html_text = fetch_page_html(ANDREW_WRITING_URL, timeout=15)
        if html_text:
            soup = BeautifulSoup(html_text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                if "the-batch" in href or "charonhub" in href:
                    if "/the-batch/tag" in href or href.endswith("/the-batch/"):
                        continue
                    text = a.get_text(separator=" ", strip=True)
                    # Normalize URL to canonical www.deeplearning.ai
                    if "charonhub.deeplearning.ai" in href:
                        slug = href.split("charonhub.deeplearning.ai")[-1]
                        canonical_url = f"{DEEPLEARNING_BASE_URL}/the-batch{slug}"
                    elif href.startswith("http"):
                        canonical_url = href
                    else:
                        canonical_url = f"{DEEPLEARNING_BASE_URL}{href}"
                    
                    canonical_url = canonical_url.rstrip("/")
                    if canonical_url not in seen_urls:
                        seen_urls.add(canonical_url)
                        title = text.split("October")[0].split("September")[0].split("August")[0].strip(" -:")
                        if not title:
                            title = canonical_url.split("/")[-1].replace("-", " ").title()
                        discovered.append({
                            "title": title,
                            "url": canonical_url,
                            "source": "andrewng.org"
                        })
            print(f"      Found {len(discovered)} featured letters from andrewng.org.", flush=True)
    except Exception as e:
        print(f"      [Warning] Error scanning andrewng.org/writing: {e}", flush=True)

    # 2. Paginate through the-batch/tag/letters
    print("[2/2] Scanning https://www.deeplearning.ai/the-batch/tag/letters archive...", flush=True)
    page = 1
    consecutive_known_pages = 0

    while page <= max_pages:
        url = f"{TAG_LETTERS_URL}/" if page == 1 else f"{TAG_LETTERS_URL}/page/{page}/"
        try:
            html_text = fetch_page_html(url, timeout=15)
            if not html_text:
                print(f"      Reached end of pagination or unable to fetch page {page}.", flush=True)
                break

            soup = BeautifulSoup(html_text, "html.parser")
            articles = soup.find_all("article")
            if not articles:
                print(f"      No articles found on page {page}. Halting catalog scan.", flush=True)
                break

            page_new_count = 0
            page_known_count = 0

            for art in articles:
                h_tag = art.find(["h2", "h3"])
                title = h_tag.get_text(strip=True) if h_tag else ""
                link_tag = art.find("a", href=lambda h: h and "/the-batch/" in h and "tag" not in h)
                if link_tag and title:
                    href = link_tag["href"].strip()
                    canonical_url = href if href.startswith("http") else f"{DEEPLEARNING_BASE_URL}{href}"
                    canonical_url = canonical_url.rstrip("/")
                    if canonical_url not in seen_urls:
                        seen_urls.add(canonical_url)
                        item = {
                            "title": title,
                            "url": canonical_url,
                            "source": f"the-batch-page-{page}"
                        }
                        discovered.append(item)
                        filename = sanitize_filename(title)
                        if filename in registry or (DATA_DIR / filename).exists():
                            page_known_count += 1
                        else:
                            page_new_count += 1

            print(f"      Page {page:02d}: Indexed {len(articles)} letters ({page_new_count} new, {page_known_count} known). Total: {len(discovered)}.", flush=True)
            
            # Early stopping optimization: if this is an incremental run and all items on the page are known
            if not full_scan and page_new_count == 0 and page_known_count > 0:
                consecutive_known_pages += 1
                if consecutive_known_pages >= 2:
                    print(f"      [Early Stop] All letters on pages {page-1} and {page} already logged. Database up to date!", flush=True)
                    break
            else:
                consecutive_known_pages = 0

            # Check if a next page button exists
            next_link = soup.find("a", href=lambda h: h and f"/page/{page + 1}" in h)
            if not next_link:
                print(f"      No further page link found after page {page}.", flush=True)
                break

            page += 1
            time.sleep(0.3)
        except Exception as e:
            print(f"      [Warning] Error on page {page}: {e}", flush=True)
            break

    return discovered

def extract_article_content(url: str):
    """
    Fetches the article web page, extracting the title, publication date,
    and clean HTML prose container.
    """
    try:
        html_text = fetch_page_html(url, timeout=20)
        if not html_text:
            return None
        
        soup = BeautifulSoup(html_text, "html.parser")
        
        # 1. Title
        h1 = soup.find("h1")
        title = h1.get_text(separator=" - ", strip=True) if h1 else ""

        # 2. Date
        date_str = ""
        for s in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(s.string)
                if isinstance(data, dict) and "datePublished" in data:
                    raw_date = data["datePublished"]
                    date_str = raw_date.split("T")[0]
                    break
            except Exception:
                pass
        
        if not date_str:
            for sp in soup.find_all(["span", "p", "div"]):
                t = sp.get_text(strip=True)
                if "Published" in t and len(t) < 40:
                    date_str = t.replace("Published", "").strip()
                    break

        # 3. Main Prose
        prose = soup.find("div", class_=lambda c: c and "prose" in c)
        if not prose:
            prose = soup.find("article")
        
        if not prose:
            return None

        # Clean extraneous buttons or audio players from the prose
        for bad in prose.find_all(["button", "audio", "iframe"]):
            bad.decompose()

        # Remove audio player text ("Loading the Elevenlabs Text to Speech AudioNative Player...")
        for p in prose.find_all("p"):
            if "Elevenlabs" in p.get_text() or "AudioNative" in p.get_text():
                p.decompose()

        return {
            "title": title,
            "date": date_str,
            "html": str(prose)
        }
    except Exception as e:
        print(f"        [Error] Failed to fetch article content from {url}: {e}", flush=True)
        return None

def build_pdf_html(title: str, date: str, url: str, prose_html: str) -> str:
    """Builds a beautifully styled editorial HTML document for vector PDF compilation."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  @page {{
    size: A4;
    margin: 20mm 20mm 20mm 20mm;
  }}
  body {{
    font-family: 'Georgia', 'Times New Roman', serif;
    line-height: 1.65;
    color: #1a1a1a;
    background-color: #ffffff;
    max-width: 820px;
    margin: 0 auto;
    font-size: 15px;
  }}
  .header-container {{
    border-bottom: 2px solid #2563eb;
    padding-bottom: 16px;
    margin-bottom: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  .publication-badge {{
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #2563eb;
    margin-bottom: 6px;
  }}
  h1 {{
    font-size: 26px;
    line-height: 1.3;
    color: #0f172a;
    margin: 0 0 10px 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  .meta-bar {{
    font-size: 13px;
    color: #64748b;
    display: flex;
    gap: 15px;
  }}
  .meta-bar strong {{
    color: #1e293b;
  }}
  .meta-bar a {{
    color: #2563eb;
    text-decoration: none;
    word-break: break-all;
  }}
  h2, h3, h4 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    margin-top: 24px;
    margin-bottom: 12px;
  }}
  p {{
    margin-top: 0;
    margin-bottom: 16px;
    text-align: justify;
  }}
  blockquote {{
    border-left: 3px solid #2563eb;
    padding-left: 16px;
    margin: 16px 0;
    color: #475569;
    font-style: italic;
  }}
  img {{
    max-width: 100%;
    height: auto;
    border-radius: 4px;
    margin: 16px 0;
    display: block;
  }}
  figure {{
    margin: 16px 0;
    text-align: center;
  }}
  figcaption {{
    font-size: 12px;
    color: #64748b;
    margin-top: 6px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
</style>
</head>
<body>
  <div class="header-container">
    <div class="publication-badge">The Batch &bull; Letter from Andrew Ng</div>
    <h1>{title}</h1>
    <div class="meta-bar">
      <span>Author: <strong>Andrew Ng</strong></span>
      <span>Date: <strong>{date if date else 'Archive'}</strong></span>
      <span>Source: <a href="{url}">{url}</a></span>
    </div>
  </div>
  <div class="content-body">
    {prose_html}
  </div>
</body>
</html>
"""

def run_letters_ingestion(limit: int = None, full_scan: bool = True):
    """Executes the complete letters discovery, deduplication, and PDF generation pipeline."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    registry = load_registry()
    print(f"================================================================================", flush=True)
    print(f"  Andrew Ng Letters Ingestion Pipeline", flush=True)
    print(f"  Registry: {len(registry)} existing documents tracked.", flush=True)
    print(f"================================================================================", flush=True)

    # 1. Discover all letters
    letters = discover_letters(registry=registry, full_scan=full_scan)
    print(f"\n[Status] Total unique letters cataloged: {len(letters)}", flush=True)

    # 2. Filter letters against registry and disk
    pending_letters = []
    for item in letters:
        filename = sanitize_filename(item["title"])
        dest_file = DATA_DIR / filename
        if filename in registry or dest_file.exists():
            continue
        pending_letters.append((item, filename, dest_file))

    print(f"[Status] Already downloaded: {len(letters) - len(pending_letters)}", flush=True)
    print(f"[Status] New letters to download: {len(pending_letters)}", flush=True)

    if not pending_letters:
        print("\nAll Andrew Ng letters are already downloaded and synchronized! Exiting cleanly.", flush=True)
        return

    if limit:
        pending_letters = pending_letters[:limit]
        print(f"[Status] Capped execution to {limit} letters for this run.", flush=True)

    # 3. Render PDFs using Playwright
    print(f"\n[Ingestion] Starting Playwright headless PDF compilation for {len(pending_letters)} letters...", flush=True)
    downloaded_count = 0
    failed_count = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        for idx, (item, filename, dest_file) in enumerate(pending_letters, 1):
            url = item["url"]
            title = item["title"]
            print(f"  [{idx:03d}/{len(pending_letters):03d}] Ingesting: {title[:60]}...", flush=True)

            content = extract_article_content(url)
            if not content:
                print(f"        [Fail] Could not extract content from {url}", flush=True)
                failed_count += 1
                continue

            full_html = build_pdf_html(
                title=content["title"] or title,
                date=content["date"],
                url=url,
                prose_html=content["html"]
            )

            try:
                page.set_content(full_html, wait_until="load")
                page.pdf(
                    path=str(dest_file),
                    format="A4",
                    print_background=True,
                    margin={"top": "20mm", "bottom": "20mm", "left": "20mm", "right": "20mm"}
                )

                if dest_file.exists() and dest_file.stat().st_size > 1000:
                    append_to_registry(filename)
                    registry.add(filename)
                    # Automatically append link to citation manifest
                    try:
                        from automatic_database_update.build_metadata_manifest import append_to_manifest
                        doc_year = int(content["date"][:4]) if content.get("date") and content["date"][:4].isdigit() else None
                        append_to_manifest(
                            filename=filename,
                            title=content.get("title") or title,
                            url=url,
                            year=doc_year,
                            doc_type="editorial_letter",
                            release_date=content.get("date")
                        )
                    except Exception as me:
                        print(f"        [Notice] Manifest append notice: {me}", flush=True)

                    downloaded_count += 1
                    file_size_kb = dest_file.stat().st_size / 1024
                    print(f"        [Success] Saved {filename} ({file_size_kb:.1f} KB)", flush=True)
                else:
                    print(f"        [Fail] Generated PDF was empty or invalid for {filename}", flush=True)
                    failed_count += 1
            except Exception as e:
                print(f"        [Error] Playwright PDF generation error: {e}", flush=True)
                failed_count += 1

            time.sleep(0.15) # Gentle pacing

        browser.close()

    print(f"\n================================================================================", flush=True)
    print(f"  Letters Ingestion Complete", flush=True)
    print(f"  Successfully Acquired: {downloaded_count} new letters", flush=True)
    print(f"  Failed / Incomplete:   {failed_count}", flush=True)
    print(f"  Total Registry Size:   {len(registry)} documents in data/", flush=True)
    print(f"================================================================================", flush=True)

if __name__ == "__main__":
    limit_arg = None
    full_scan_arg = True
    for arg in sys.argv[1:]:
        if arg.isdigit():
            limit_arg = int(arg)
        elif arg == "--incremental":
            full_scan_arg = False

    run_letters_ingestion(limit=limit_arg, full_scan=full_scan_arg)
