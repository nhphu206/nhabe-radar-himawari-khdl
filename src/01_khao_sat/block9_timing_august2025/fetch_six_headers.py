from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import json
import sys

destination = Path(sys.argv[1])
size = 600_000

def fetch(cycle: str) -> tuple[str, int]:
    record = json.loads(
        (Path("data/himawari/staging/himawari_header_cache/20250824") / f"{cycle}.json").read_text()
    )["manifest"]
    assert record["validation_status"] == "HEADER_VALID"
    url = (
        f"https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/2025/08/24/{cycle}/"
        f"HS_H09_20250824_{cycle}_B13_FLDK_R20_S0410.DAT.bz2"
    )
    request = Request(url, headers={"Range": f"bytes=0-{size-1}"})
    with urlopen(request, timeout=20) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes 0-{size-1}/"
        ):
            raise RuntimeError(f"Phản hồi không đúng dải header của {cycle}")
        data = response.read(size + 1)
    if len(data) != size:
        raise RuntimeError(f"Thiếu hoặc thừa byte header của {cycle}")
    (destination / f"20250824_{cycle}.prefix").write_bytes(data)
    return cycle, len(data)

with ThreadPoolExecutor(max_workers=3) as executor:
    for result in executor.map(fetch, ("0110", "0120", "0130", "0140", "0150", "0200")):
        print(*result)
