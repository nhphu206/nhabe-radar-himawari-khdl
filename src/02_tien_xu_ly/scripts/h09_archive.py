"""Plan each day's HSD files from the public NOAA archive and read exact timing."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path

import aiohttp

from nhabe_preprocessing.downloader import download_all, planned_objects
from nhabe_preprocessing.himawari import first_bzip_stream, parse_hsd_header
from nhabe_preprocessing.io_utils import atomic_write_json


async def collect_day_headers(date, root, config):
    settings = config["himawari"]
    cycles = [f"{minute // 60:02d}{minute % 60:02d}" for minute in range(0, 1440, 10)]
    requests = [row for row in planned_objects(date, cycles, root, config)
                if row["band"] == settings["timing_band"]
                and row["segment"] == f"S{settings['timing_segment']}10"]
    slots = asyncio.Semaphore(12)

    async def fetch(session, row):
        async with slots:
            for limit in (65536, 1000000):
                for attempt in range(5):
                    try:
                        async with session.get(
                            row["url"], headers={"Range": f"bytes=0-{limit - 1}"}
                        ) as response:
                            if response.status == 404:
                                return None
                            response.raise_for_status()
                            payload = await response.content.readexactly(limit)
                        break
                    except asyncio.IncompleteReadError as error:
                        payload = error.partial
                        break
                    except (aiohttp.ClientError, TimeoutError):
                        if attempt == 4:
                            raise
                        await asyncio.sleep(2 ** attempt)
                try:
                    header = first_bzip_stream(payload)
                except EOFError:
                    if limit == 1000000:
                        raise
                    continue
                return parse_hsd_header(
                    header, date, row["cycle"],
                    float(settings["nha_be_full_disk_line_one_based"]),
                )
        raise RuntimeError(f"No HSD header for {date}/{row['cycle']}")

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as session:
        results = await asyncio.gather(*(fetch(session, row) for row in requests))
    return {"date": date, "timings": [row for row in results if row is not None],
            "missing_nominal_cycles": [cycle for cycle, row in zip(cycles, results) if row is None]}


def previous_cycles(rows):
    previous = set()
    for row in rows:
        if row["radar_signature"] != "A":
            continue
        cycle = datetime.strptime(row["date"] + row["matched_himawari_cycle"], "%Y%m%d%H%M")
        earlier = cycle - timedelta(minutes=10)
        if earlier.date() == cycle.date():
            previous.add(earlier.strftime("%H%M"))
    return previous


async def download_day(date, cycles, root, config, report):
    requests = planned_objects(date, cycles, root, config)
    results = await download_all(requests, 18)
    records = []
    for result in sorted(results, key=lambda row: row["key"]):
        record = {key: result[key] for key in
                  ("date", "cycle", "band", "segment", "key", "size_bytes", "status", "error")}
        records.append(record)
    atomic_write_json(report, {"date": date, "files": records})
    failures = [record for record in records if record["status"] == "FAILED"
                and not record["error"].startswith("FileNotFoundError(")]
    if failures:
        raise OSError(f"{date}: {len(failures)} HSD transfers failed; first: {failures[0]}")
    missing = {row["cycle"] for row in records if row["status"] == "FAILED"}
    return records, missing
