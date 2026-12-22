from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import sys

with Path("output/inventory/himawari_line_times.csv").open(newline="") as f:
    present = {(x["date"], x["cycle"]) for x in csv.DictReader(f)}
expected = {(f"202508{day:02d}", f"{hour:02d}{minute:02d}")
            for day in range(1, 32) for hour in range(24) for minute in range(0, 60, 10)}

def check(key):
    day, cycle = key
    url = (f"https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/2025/08/{day[-2:]}/{cycle}/"
           f"HS_H09_{day}_{cycle}_B13_FLDK_R20_S0410.DAT.bz2")
    for attempt in range(2):
        try:
            with urlopen(Request(url, method="HEAD"), timeout=8) as response:
                return day, cycle, str(response.status)
        except HTTPError as exc:
            if exc.code < 500 or attempt:
                return day, cycle, str(exc.code)
        except (URLError, TimeoutError):
            if attempt:
                return day, cycle, "UNVERIFIED"

with ThreadPoolExecutor(max_workers=6) as executor:
    rows = list(executor.map(check, sorted(expected - present)))
with (Path(sys.argv[1]) / "nominal_cycles_absent_from_project.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("date", "cycle", "public_object_http_head_status"))
    writer.writerows(rows)
print(Counter(row[-1] for row in rows))
print("Present upstream:", [row[:2] for row in rows if row[-1] == "200"])
