"""Download the datasets: the needed DIV2K images (HTTP range requests, no full 3.5 GB download) and the 24 Kodak images."""
import struct
import sys
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
KODAK_URL = "https://r0k.us/graphics/kodak/kodak/"
JOBS = [("DIV2K_train_HR.zip", range(1, 201), ROOT / "data" / "div2k" / "train"),
        ("DIV2K_valid_HR.zip", range(801, 821), ROOT / "data" / "div2k" / "valid")]


def get_range(url, start, end, tries=5):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as e:  # noqa: BLE001
            print("retry", url, start, e, file=sys.stderr)
    raise RuntimeError(f"failed range {start}-{end}")


def central_directory(url):
    req = urllib.request.Request(url, method="HEAD")
    size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])
    tail = get_range(url, size - 65536 - 22, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12 : i + 20])
    n_entries = struct.unpack("<H", tail[i + 10 : i + 12])[0]
    cd = get_range(url, cd_off, cd_off + cd_size - 1)
    entries, p = {}, 0
    for _ in range(n_entries):
        method, = struct.unpack("<H", cd[p + 10 : p + 12])
        csize, usize = struct.unpack("<II", cd[p + 20 : p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28 : p + 34])
        off, = struct.unpack("<I", cd[p + 42 : p + 46])
        name = cd[p + 46 : p + 46 + nlen].decode()
        entries[name.rsplit("/", 1)[-1]] = (method, csize, usize, off)
        p += 46 + nlen + elen + clen
    return entries


def fetch(url, entry, dst):
    if dst.exists():
        return
    method, csize, usize, off = entry
    hdr = get_range(url, off, off + 29)
    nlen, elen = struct.unpack("<HH", hdr[26:30])
    start = off + 30 + nlen + elen
    data = get_range(url, start, start + csize - 1)
    if method == 8:
        data = zlib.decompress(data, -15)
    assert len(data) == usize
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    print("ok", dst.name, flush=True)


def fetch_kodak(i):
    dst = ROOT / "data" / "kodak" / f"kodim{i:02d}.png"
    if dst.exists():
        return
    with urllib.request.urlopen(f"{KODAK_URL}{dst.name}", timeout=120) as r:
        data = r.read()
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    print("ok", dst.name, flush=True)


def main():
    (ROOT / "data" / "kodak").mkdir(parents=True, exist_ok=True)
    print("Kodak: fetching 24 images", flush=True)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(fetch_kodak, range(1, 25)))
    for zname, ids, dst in JOBS:
        dst.mkdir(parents=True, exist_ok=True)
        url = BASE + zname
        entries = central_directory(url)
        wanted = [f"{i:04d}.png" for i in ids]
        total = sum(entries[w][1] for w in wanted) / 1e6
        print(f"{zname}: fetching {len(wanted)} files, {total:.0f} MB", flush=True)
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(lambda w: fetch(url, entries[w], dst / w), wanted))


if __name__ == "__main__":
    main()
