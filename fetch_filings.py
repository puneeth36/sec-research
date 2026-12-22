import time
from pathlib import Path

import requests
import os
from dotenv import load_dotenv

load_dotenv()

headers = {"User-Agent": os.environ["SEC_USER_AGENT"]}

def sec_get(url, headers):
	response = requests.get(url, headers=headers)
	time.sleep(0.2)
	return response


def fetch_company_filings(ticker, cik, headers):
	padded_cik = f"{cik:010d}"
	response = sec_get(f"https://data.sec.gov/submissions/CIK{padded_cik}.json", headers)
	submissions = response.json()
	recent = submissions["filings"]["recent"]

	ten_ks = []
	for i, form in enumerate(recent["form"]):
		if form == "10-K":
			ten_ks.append({
				"accessionNumber": recent["accessionNumber"][i],
				"primaryDocument": recent["primaryDocument"][i],
				"filingDate": recent["filingDate"][i],
			})
			if len(ten_ks) == 3:
				break

	filings_dir = Path("filings")
	filings_dir.mkdir(exist_ok=True)

	for filing in ten_ks:
		path = filings_dir / f"{ticker}_{filing['filingDate']}.htm"
		if path.exists():
			print(f"Already have {path}")
			continue

		accession_no_hyphens = filing["accessionNumber"].replace("-", "")
		url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession_no_hyphens}/{filing['primaryDocument']}"
		response = sec_get(url, headers)
		if response.status_code == 200:
			path.write_bytes(response.content)
			print(f"{path}: {path.stat().st_size} bytes")
		else:
			print(f"Failed to download {filing['accessionNumber']}: HTTP {response.status_code}")


response = sec_get("https://www.sec.gov/files/company_tickers.json", headers)
data = response.json()

print(list(data.items())[:3])

tickers = ["AAPL", "MSFT", "NVDA"]
cik_lookup = {}
for entry in data.values():
	if entry["ticker"] in tickers:
		cik_lookup[entry["ticker"]] = entry["cik_str"]


for ticker in tickers:
	fetch_company_filings(ticker, cik_lookup[ticker], headers)