from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_COLUMNS = ["cve-id", "cve-description", "cwe-ids-list"]
OFFICIAL_CVE_REPO_URL = "https://github.com/CVEProject/cvelistV5.git"
