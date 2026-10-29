import os
import json
import xml.etree.ElementTree as ET

def build_manifest():
    manifest = {}
    
    # 1. Parse AndrewYNg.xml (DBLP BibTeX for 263 papers)
    xml_path = "AndrewYNg.xml"
    if os.path.exists(xml_path):
        print(f"Parsing {xml_path}...")
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for r in root.findall(".//r"):
                for entry in r:
                    title_elem = entry.find("title")
                    ee_elem = entry.find("ee")
                    year_elem = entry.find("year")
                    
                    title = title_elem.text.strip().rstrip(".") if title_elem is not None and title_elem.text else None
                    url = ee_elem.text.strip() if ee_elem is not None and ee_elem.text else None
                    year = int(year_elem.text.strip()) if year_elem is not None and year_elem.text and year_elem.text.isdigit() else None
                    
                    if title:
                        # Clean key for matching filename
                        clean_key = "".join(c for c in title if c.isalnum()).lower()
                        manifest[clean_key] = {
                            "title": title,
                            "url": url or "https://scholar.google.com/citations?user=mG4imMEAAAAJ",
                            "year": year,
                            "doc_type": "paper"
                        }
            print(f"Loaded {len(manifest)} paper metadata entries from DBLP.")
        except Exception as e:
            print(f"Error parsing {xml_path}: {e}")
            
    # 2. Parse firecrawl_cache.json (361 The Batch editorial letters)
    json_path = "firecrawl_cache.json"
    if os.path.exists(json_path):
        print(f"Parsing {json_path}...")
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            entries = data if isinstance(data, list) else data.get("entries", []) or data.get("results", []) or []
            if isinstance(data, dict) and not entries:
                # If key-value map
                entries = [{"url": k, **(v if isinstance(v, dict) else {"content": v})} for k, v in data.items()]
                
            for item in entries:
                title = item.get("title") or item.get("metadata", {}).get("title")
                url = item.get("url") or item.get("metadata", {}).get("sourceURL")
                if title:
                    clean_key = "".join(c for c in title if c.isalnum()).lower()
                    manifest[clean_key] = {
                        "title": title,
                        "url": url or "https://www.deeplearning.ai/the-batch/",
                        "doc_type": "letter"
                    }
            print(f"Total manifest entries now: {len(manifest)}")
        except Exception as e:
            print(f"Error parsing {json_path}: {e}")
            
    # Save manifest in data/ and frontend/src/lib/
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "document_metadata_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved manifest to {out_path} ({os.path.getsize(out_path):,} bytes)")
    
    os.makedirs("frontend/src/lib", exist_ok=True)
    fe_path = "frontend/src/lib/metadata_manifest.json"
    with open(fe_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved frontend manifest to {fe_path}")

if __name__ == "__main__":
    build_manifest()

