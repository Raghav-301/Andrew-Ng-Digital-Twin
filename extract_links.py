import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SOURCE_URL = "https://dblp.org/pid/n/AndrewYNg.xml"
OUTPUT_FILE = Path(__file__).parent / "ee_links.txt"
XML_CACHE_FILE = Path(__file__).parent / "AndrewYNg.xml"

def main():
    if XML_CACHE_FILE.exists():
        print(f"Reading cached XML from {XML_CACHE_FILE}...")
        with open(XML_CACHE_FILE, "r", encoding="utf-8") as f:
            xml_data = f.read()
    else:
        print(f"Fetching XML from {SOURCE_URL}...")
        req = urllib.request.Request(
            SOURCE_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req) as resp:
            xml_data = resp.read().decode("utf-8")
        with open(XML_CACHE_FILE, "w", encoding="utf-8") as f:
            f.write(xml_data)

    # Parse XML and extract <ee> text
    root = ET.fromstring(xml_data)
    ee_links = [ee.text.strip() for ee in root.iter("ee") if ee.text and ee.text.strip()]

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for link in ee_links:
            f.write(link + "\n")

    print(f"Extracted {len(ee_links)} links to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
