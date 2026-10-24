"""
Automated extraction and transformation of publication links into direct PDF links.
Implements conversion rules across all major academic repositories:
 - Section 1: NeurIPS / NIPS (proceedings.neurips.cc, papers.nips.cc, djvuzone)
 - Section 2: arXiv (doi.org/10.48550/arXiv...)
 - Section 4: ACM Digital Library (doi.org/10.1145/...)
 - Section 6: ACL Anthology (aclanthology.org, 10.18653)
 - Section 7: PMLR / MLR Press (proceedings.mlr.press)
 - Section 10: AAAI (aaai.org/Library/AAAI...)
 - Section 11: ICML (icml.cc)
 - Section 12: IJCAI (ijcai.org)
 - Section 13: Nature Publishing Group (nature.com/articles/...pdf)
 - Section 14: Robotics: Science and Systems (roboticsproceedings.org)
 - Section 18: JMLR & OpenReview (jmlr.org, openreview.net)
 - Section 19: Computer Vision Foundation (openaccess.thecvf.com)
"""

import re
from pathlib import Path

BASE_DIR = Path(__file__).parent
ORIGINAL_FILE = BASE_DIR / "ee_links_original.txt"
EE_FILE = BASE_DIR / "ee_links.txt"
OUTPUT_DIR = BASE_DIR / "pdf_links"

def convert_link(u: str):
    # 2. arXiv Preprints
    m_arxiv = re.match(r"https?://doi\.org/10\.48550/arXiv\.(.+)", u, re.IGNORECASE)
    if m_arxiv:
        return ("arxiv", f"https://arxiv.org/pdf/{m_arxiv.group(1).strip()}")

    # 4. ACM Digital Library
    m_acm = re.match(r"https?://doi\.org/(10\.1145/.+)", u, re.IGNORECASE)
    if m_acm:
        return ("acm", f"https://dl.acm.org/doi/epdf/{m_acm.group(1).strip()}")

    # 1. NeurIPS / NIPS Proceedings & Papers
    if "proceedings.neurips.cc/paper/" in u and "-Abstract" in u:
        new_url = u.replace("/hash/", "/file/").replace("-Abstract", "-Paper")
        return ("neurips", new_url[:-5] + ".pdf" if new_url.endswith(".html") else new_url)
    if "paper_files/paper/" in u and "-Abstract" in u:
        new_url = re.sub(r"https?://(?:papers\.nips\.cc|proceedings\.neurips\.cc)/+paper_files/", "https://proceedings.neurips.cc/paper_files/", u)
        new_url = new_url.replace("/hash/", "/file/").replace("-Abstract", "-Paper")
        return ("neurips", new_url[:-5] + ".pdf" if new_url.endswith(".html") else new_url)
    if "papers.nips.cc/paper/" in u and not u.endswith(".pdf"):
        return ("neurips", u + ".pdf")
    if "nips.djvuzone.org" in u:
        return ("neurips", u)

    # 6. ACL Anthology
    if "aclanthology.org/" in u:
        return ("acl", u.rstrip("/") + ".pdf")
    m_acl_doi = re.match(r"https?://doi\.org/10\.18653/v1/(.+)", u, re.IGNORECASE)
    if m_acl_doi:
        return ("acl", f"https://aclanthology.org/{m_acl_doi.group(1)}.pdf")
    if "10.3115/" in u or "10.1162/tacl" in u:
        return ("acl", u)

    # 7. PMLR / MLR Press
    if "proceedings.mlr.press" in u:
        if u.endswith(".pdf"):
            return ("pmlr", u)
        m_pmlr = re.match(r"https?://proceedings\.mlr\.press/([^/]+)/([^/]+)\.html$", u, re.IGNORECASE)
        if m_pmlr:
            vol, pid = m_pmlr.group(1), m_pmlr.group(2)
            return ("pmlr", f"https://proceedings.mlr.press/{vol}/{pid}/{pid}.pdf")

    # 10. AAAI
    m_aaai = re.match(r"https?://www\.aaai\.org/Library/AAAI/(\d{4})/aaai(\d{2})-(\d+)\.php", u, re.IGNORECASE)
    if m_aaai:
        year, yy, num = m_aaai.group(1), m_aaai.group(2), m_aaai.group(3)
        return ("aaai", f"http://www.aaai.org/Papers/AAAI/{year}/AAAI{yy}-{num}.pdf")
    if "10.1609/aaai" in u:
        return ("aaai", u)

    # 11. ICML
    if "icml.cc" in u:
        return ("icml", u)

    # 12. IJCAI
    if "ijcai.org" in u:
        return ("ijcai", u)

    # 13. Nature Publishing Group
    m_nat = re.match(r"https?://doi\.org/10\.1038/(s\d+-\d+-\d+-\w+)", u, re.IGNORECASE)
    if m_nat:
        return ("nature", f"https://www.nature.com/articles/{m_nat.group(1)}.pdf")

    # 14. Robotics: Science and Systems (RSS)
    m_rss = re.match(r"https?://www\.roboticsproceedings\.org/(rss\d+)/(p\d+)\.html", u, re.IGNORECASE)
    if m_rss:
        return ("rss", f"http://www.roboticsproceedings.org/{m_rss.group(1)}/{m_rss.group(2)}.pdf")
    m_rss_doi = re.match(r"https?://doi\.org/10\.15607/RSS\.(\d{4})\.([IVXLCDM]+)\.(\d+)", u, re.IGNORECASE)
    if m_rss_doi:
        vol_roman = m_rss_doi.group(2)
        p_num = int(m_rss_doi.group(3))
        rom_map = {"I": "rss01", "II": "rss02", "III": "rss03", "IV": "rss04", "V": "rss05"}
        v_str = rom_map.get(vol_roman.upper(), "rss01")
        return ("rss", f"http://www.roboticsproceedings.org/{v_str}/p{p_num:02d}.pdf")

    # 18. JMLR & OpenReview
    m_jmlr = re.match(r"https?://jmlr\.org/papers/v(\d+)/([^/]+)\.html", u, re.IGNORECASE)
    if m_jmlr:
        vol, pid = m_jmlr.group(1), m_jmlr.group(2)
        return ("jmlr_openreview", f"https://jmlr.org/papers/volume{vol}/{pid}/{pid}.pdf")
    m_openreview = re.match(r"https?://openreview\.net/forum\?id=(.+)", u, re.IGNORECASE)
    if m_openreview:
        return ("jmlr_openreview", f"https://openreview.net/pdf?id={m_openreview.group(1)}")

    # 19. Computer Vision Foundation (CVF)
    m_cvf1 = re.match(r"https?://openaccess\.thecvf\.com/content/([^/]+)/html/(.+)_paper\.html", u, re.IGNORECASE)
    if m_cvf1:
        return ("cvf", f"https://openaccess.thecvf.com/content/{m_cvf1.group(1)}/papers/{m_cvf1.group(2)}_paper.pdf")
    m_cvf2 = re.match(r"https?://openaccess\.thecvf\.com/content_([^/]+)/html/([^/]+)/(.+)_paper\.html", u, re.IGNORECASE)
    if m_cvf2:
        return ("cvf", f"https://openaccess.thecvf.com/content_{m_cvf2.group(1)}/papers/{m_cvf2.group(2)}/{m_cvf2.group(3)}_paper.pdf")

    # Direct PDF fallback
    if u.lower().split("?")[0].endswith(".pdf"):
        return ("direct_pdf", u)

    return None

def extract_pdf_links():
    if not ORIGINAL_FILE.exists():
        print(f"Error: {ORIGINAL_FILE} not found.")
        return

    with open(ORIGINAL_FILE, "r", encoding="utf-8") as f:
        all_links = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    category_files = {
        "neurips": "neurips_pdf_links.txt",
        "arxiv": "arxiv_pdf_links.txt",
        "acm": "acm_pdf_links.txt",
        "acl": "acl_pdf_links.txt",
        "pmlr": "pmlr_pdf_links.txt",
        "aaai": "aaai_pdf_links.txt",
        "icml": "icml_pdf_links.txt",
        "ijcai": "ijcai_pdf_links.txt",
        "nature": "nature_pdf_links.txt",
        "rss": "rss_pdf_links.txt",
        "jmlr_openreview": "jmlr_openreview_pdf_links.txt",
        "cvf": "cvf_pdf_links.txt",
        "direct_pdf": "direct_pdf_links.txt"
    }

    cat_links = {k: [] for k in category_files}
    converted_all = []
    processed_original_links = set()

    for orig in all_links:
        res = convert_link(orig)
        if res:
            tag, conv = res
            cat_links[tag].append(conv)
            converted_all.append(conv)
            processed_original_links.add(orig)

    # Write each individual category file
    for tag, fname in category_files.items():
        items = cat_links[tag]
        if items:
            with open(OUTPUT_DIR / fname, "w", encoding="utf-8") as f:
                for item in items:
                    f.write(item + "\n")
            print(f"  {fname:<30}: {len(items):3d} links")

    # Write master consolidated pdf_file_link.txt
    with open(OUTPUT_DIR / "pdf_file_link.txt", "w", encoding="utf-8") as f:
        for item in converted_all:
            f.write(item + "\n")

    print(f"\nTotal Converted PDF Links: {len(converted_all)} -> {OUTPUT_DIR / 'pdf_file_link.txt'}")

    # Update ee_links.txt with remaining unhandled links
    remaining_links = [l for l in all_links if l not in processed_original_links]
    with open(EE_FILE, "w", encoding="utf-8") as f:
        for l in remaining_links:
            f.write(l + "\n")

    print(f"Remaining Links in ee_links.txt: {len(remaining_links)} -> {EE_FILE}")

if __name__ == "__main__":
    extract_pdf_links()
