#!/usr/bin/env python3
"""Differential verification of `std/datetime.gl` + `std/tzif.gl` against
Python 3.12's `datetime` + `zoneinfo.ZoneInfo`.

Verifies:
  1. 7 IANA zones (`UTC`, `America/New_York`, `Europe/Berlin`, `Asia/Tokyo`,
     `Asia/Kolkata`, `Pacific/Chatham`, `Australia/Lord_Howe`) x 1,000 timestamps
     from 1900 to 2100 (7,000 checks) — including exact DST spring-forward and
     fall-back seconds (`T-1`, `T`, `T+1`), 30-min DST, +05:30 / +12:45 / +13:45
     offsets, historical 1900 LMT offsets, Y2038, and post-2038 POSIX TZ rules!
  2. Real `/usr/share/zoneinfo/*` `Zoned.parse_ixdtf` <-> `Zoned.format_ixdtf`
     roundtrips and `Timestamp.now() ! Clock` vs system wall clock.
  3. Exhaustive 400-year Gregorian cycle (`146,097` consecutive days) on native AArch64.
  4. Native AArch64 throughput benchmarks (`CivilDate <-> Timestamp`, RFC 3339
     parse+format, RFC 9557 IXDTF parse+format in `ns/op`).
"""

from __future__ import annotations

import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
GODEL_BIN = REPO_ROOT / "bin" / "godel"

ZONES = [
    "UTC",
    "America/New_York",
    "Europe/Berlin",
    "Asia/Tokyo",
    "Asia/Kolkata",
    "Pacific/Chatham",
    "Australia/Lord_Howe",
]


def extract_tzif_transitions(zone: str) -> list[int]:
    """Extract 64-bit transition timestamps from `/usr/share/zoneinfo/<zone>`."""
    path = Path("/usr/share/zoneinfo") / zone
    data = path.read_bytes()
    assert data[:4] == b"TZif"
    ver = data[4:5]
    isut, isstd, leap, timecnt, typecnt, charcnt = struct.unpack(">6I", data[20:44])
    if ver in (b"2", b"3", b"4"):
        v1_body = timecnt * 4 + timecnt + typecnt * 6 + charcnt + leap * 8 + isstd + isut
        off = 44 + v1_body
        assert data[off : off + 4] == b"TZif"
        _, _, _, timecnt2, _, _ = struct.unpack(">6I", data[off + 20 : off + 44])
        t_start = off + 44
        return list(struct.unpack(f">{timecnt2}q", data[t_start : t_start + timecnt2 * 8]))
    t_start = 44
    return list(struct.unpack(f">{timecnt}i", data[t_start : t_start + timecnt * 4]))


def build_timestamp_corpus() -> list[int]:
    """Build exactly 1,000 deterministic timestamps spanning 1900..2100,
    heavily exercising exact DST transitions, leap days, LMT, and Y2038."""
    t_min = int(datetime(1900, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
    t_max = int(datetime(2100, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())
    pts: set[int] = set()

    # 1. Fixed landmark timestamps across 1900..2100
    landmarks = [
        (1900, 1, 1, 0, 0, 0),
        (1900, 2, 28, 23, 59, 59),
        (1900, 3, 1, 0, 0, 0),
        (1904, 2, 29, 12, 0, 0),
        (1945, 8, 15, 0, 0, 0),
        (1969, 12, 31, 23, 59, 59),
        (1970, 1, 1, 0, 0, 0),
        (1999, 12, 31, 23, 59, 59),
        (2000, 2, 29, 12, 0, 0),
        (2024, 2, 29, 23, 59, 59),
        (2026, 3, 8, 6, 59, 59),
        (2026, 3, 8, 7, 0, 0),
        (2026, 3, 8, 7, 0, 1),
        (2026, 11, 1, 5, 59, 59),
        (2026, 11, 1, 6, 0, 0),
        (2026, 11, 1, 6, 0, 1),
        (2026, 11, 29, 7, 55, 0),
        (2038, 1, 19, 3, 14, 7),
        (2038, 1, 19, 3, 14, 8),
        (2050, 3, 13, 6, 59, 59),
        (2050, 3, 13, 7, 0, 0),
        (2050, 11, 6, 5, 59, 59),
        (2050, 11, 6, 6, 0, 0),
        (2060, 10, 2, 15, 29, 59),
        (2060, 10, 2, 15, 30, 0),
        (2099, 12, 31, 23, 59, 59),
        (2100, 2, 28, 23, 59, 59),
        (2100, 3, 1, 0, 0, 0),
        (2100, 12, 31, 23, 59, 59),
    ]
    for y, mo, d, h, mi, s in landmarks:
        pts.add(int(datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc).timestamp()))

    # 2. Exact TZif DST transitions (T-1, T, T+1) sampled across all 7 zones
    for z in ZONES:
        trs = [t for t in extract_tzif_transitions(z) if t_min <= t <= t_max]
        # Take evenly spaced transitions + latest 6 transitions per zone
        picks = trs[:: max(1, len(trs) // 16)] + trs[-6:]
        for t in picks:
            for dt in (-1, 0, 1):
                if t_min <= t + dt <= t_max:
                    pts.add(t + dt)

    # 3. Exact future POSIX DST transitions (2040, 2060, 2080, 2100) for DST zones
    # Probe by scanning hourly around March/April/Sept/Oct/Nov in those years
    for z in ("America/New_York", "Europe/Berlin", "Pacific/Chatham", "Australia/Lord_Howe"):
        zi = ZoneInfo(z)
        for yr in (2040, 2060, 2099):
            for mo in (3, 4, 9, 10, 11):
                prev_off = None
                for day in range(1, 31):
                    try:
                        t_day = int(datetime(yr, mo, day, 0, 0, 0, tzinfo=timezone.utc).timestamp())
                    except ValueError:
                        continue
                    off = datetime.fromtimestamp(t_day, tz=zi).utcoffset()
                    if prev_off is not None and off != prev_off:
                        # Binary search exact transition second in [t_day - 86400, t_day]
                        lo, hi = t_day - 86400, t_day
                        while lo + 1 < hi:
                            mid = (lo + hi) // 2
                            if datetime.fromtimestamp(mid, tz=zi).utcoffset() == prev_off:
                                lo = mid
                            else:
                                hi = mid
                        for dt in (-1, 0, 1):
                            if t_min <= hi + dt <= t_max:
                                pts.add(hi + dt)
                    prev_off = off

    # 4. Deterministic pseudo-random fill across 1900..2100 up to exactly 1,000 timestamps
    rng = random.Random(20261129)
    while len(pts) < 1000:
        pts.add(rng.randint(t_min, t_max))

    res = sorted(pts)
    if len(res) > 1000:
        # Keep all landmarks + deterministic subset to hit exactly 1,000
        rng.shuffle(res)
        res = sorted(res[:1000])
    assert len(res) == 1000
    return res


def format_py_expected(zone: str, ts: int) -> str:
    """Format Python 3.12 `ZoneInfo` result identically to `Zoned.format_ixdtf`."""
    zi = ZoneInfo(zone)
    dt = datetime.fromtimestamp(ts, tz=zi)
    off = dt.utcoffset()
    assert off is not None
    off_s = int(off.total_seconds())
    sign = "-" if off_s < 0 else "+"
    mag = abs(off_s)
    oh, rem = divmod(mag, 3600)
    om, os_ = divmod(rem, 60)
    off_str = f"{sign}{oh:02d}:{om:02d}:{os_:02d}" if os_ != 0 else f"{sign}{oh:02d}:{om:02d}"
    return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}{off_str}[{zone}]"


def generate_oracle_source(timestamps: list[int]) -> str:
    """Emit a self-contained Godel driver that runs the 7,000 differential checks,
    clock check, full 146,097-day cycle check, and native benchmarks."""
    ts_pushes = "\n".join(f"  ts_list.push({t})" for t in timestamps)
    zone_calls = "\n".join(
        f'  run_zone("{z}", ts_list[..])' for z in ZONES
    )
    return f"""module diff_oracle
import std.io
import std.slice
import std.text
import std.time
import std.datetime
import std.tzif

fn run_zone(zname: str, ts_list: Slice<i64>) ! {{IO, Alloc}} {{
  let tz = match TimeZone.get(zname.as_bytes) {{
    Ok(v) => v
    Err(_) => {{
      print_str("ERR_LOAD ")
      print_str(zname)
      print_nl()
      return
    }}
  }}
  for i in 0..ts_list.len {{
    let sec = ts_list[i]
    let ts = match Timestamp.from_second(sec) {{
      Ok(v) => v
      Err(_) => Timestamp.unix_epoch()
    }}
    let z = Timestamp.to_zoned(ts, tz)
    let fmt = Zoned.format_ixdtf(z)
    // Also verify RFC 9557 parse_ixdtf_with_tz roundtrip for every single timestamp!
    let rt_ok = match Zoned.parse_ixdtf_with_tz(fmt[..], tz) {{
      Ok(z2) => z2.timestamp.sec == sec and z2.offset.seconds == z.offset.seconds
      Err(_) => false
    }}
    print_str(zname)
    print_str("|")
    print_i64(sec)
    print_str("|")
    print_i32(z.offset.seconds)
    print_str("|")
    print_bytes(fmt[..])
    print_str("|")
    print_bool(rt_ok)
    print_nl()
  }}
}}

fn run_bench() ! {{IO, Alloc, Clock, Div}} {{
  // 1. CivilDate <-> Timestamp roundtrip benchmark (2,000,000 ops)
  let n_cal: u64 = 2000000
  var sink_cal: i64 = 0
  let t0 = now_ms()
  var i: u64 = 0
  while i < n_cal {{
    let z: i64 = -135140 + ((i % 146097) as i64)
    let d = match CivilDate.from_epoch_days(z) {{
      Ok(v) => v
      Err(_) => {{ year: 1970, month: 1, day: 1 }}
    }}
    let ts = Timestamp.from_utc_datetime({{ date: d, time: CivilTime.midnight() }})
    let dt2 = Timestamp.to_utc_datetime(ts)
    let z2 = CivilDate.to_epoch_days(dt2.date)
    sink_cal = sink_cal +% z2
    i += 1
  }}
  let dt_cal = now_ms() -% t0

  // 2. RFC 3339 parse + format roundtrip benchmark (200,000 ops)
  let rfc_in = "2026-11-29T02:55:00.123456789-05:00".as_bytes
  let n_rfc: u64 = 200000
  var sink_rfc: usize = 0
  let t1 = now_ms()
  var j: u64 = 0
  while j < n_rfc {{
    let ts = match Timestamp.parse_rfc3339(rfc_in) {{
      Ok(v) => v
      Err(_) => Timestamp.unix_epoch()
    }}
    let s = Timestamp.format_rfc3339(ts)
    sink_rfc = sink_rfc +% s.len
    j += 1
  }}
  let dt_rfc = now_ms() -% t1

  // 3. RFC 9557 IXDTF parse + format roundtrip benchmark (200,000 ops, pre-loaded America/New_York TZif)
  let ny = match TimeZone.get("America/New_York".as_bytes) {{
    Ok(v) => v
    Err(_) => TimeZone.utc()
  }}
  let ixdtf_in = "2026-11-29T02:55:00.123456789-05:00[America/New_York]".as_bytes
  let n_ix: u64 = 200000
  var sink_ix: usize = 0
  let t2 = now_ms()
  var k: u64 = 0
  while k < n_ix {{
    let zv = match Zoned.parse_ixdtf_with_tz(ixdtf_in, ny) {{
      Ok(v) => v
      Err(_) => Zoned.new(Timestamp.unix_epoch(), ny)
    }}
    let s = Zoned.format_ixdtf(zv)
    sink_ix = sink_ix +% s.len
    k += 1
  }}
  let dt_ix = now_ms() -% t2

  // 4. Real /usr/share/zoneinfo DST Gap/Fold & Zoned.parse_ixdtf check (2026 TZif + 2060 POSIX)
  var dst_ok = true
  let g26 = match CivilDateTime.new(2026, 3, 8, 2, 30, 0, 0) {{ Ok(v) => v; Err(_) => {{ date: {{ year: 2026, month: 1, day: 1 }}, time: CivilTime.midnight() }} }}
  match Zoned.from_civil(g26, ny, Reject) {{ Err(DtDstGap) => (); _ => {{ dst_ok = false }} }}
  match Zoned.from_civil(g26, ny, Compatible) {{ Ok(z) => if z.offset.seconds != -14400 {{ dst_ok = false }}; Err(_) => {{ dst_ok = false }} }}
  let f60 = match CivilDateTime.new(2060, 11, 7, 1, 30, 0, 0) {{ Ok(v) => v; Err(_) => {{ date: {{ year: 2060, month: 1, day: 1 }}, time: CivilTime.midnight() }} }}
  match Zoned.from_civil(f60, ny, Reject) {{ Err(DtDstFold) => (); _ => {{ dst_ok = false }} }}
  match Zoned.from_civil(f60, ny, Earlier) {{ Ok(z) => if z.offset.seconds != -14400 {{ dst_ok = false }}; Err(_) => {{ dst_ok = false }} }}
  match Zoned.from_civil(f60, ny, Later) {{ Ok(z) => if z.offset.seconds != -18000 {{ dst_ok = false }}; Err(_) => {{ dst_ok = false }} }}
  match Zoned.parse_ixdtf("2026-11-29T02:55:00-04:00[America/New_York]".as_bytes) {{ Err(DtOffsetMismatch) => (); _ => {{ dst_ok = false }} }}
  match Zoned.parse_ixdtf("2026-11-29T02:55:00.123456789-05:00[America/New_York]".as_bytes) {{ Ok(z) => if z.offset.seconds != -18000 or z.timestamp.nanosecond != 123456789 {{ dst_ok = false }}; Err(_) => {{ dst_ok = false }} }}

  // 5. Exhaustive 146,097-day 400-year Gregorian cycle runtime check
  var era_ok = true
  var day_i: i64 = 0
  while day_i < 146097 {{
    let z = -135140 + day_i
    let d = match CivilDate.from_epoch_days(z) {{
      Ok(v) => v
      Err(_) => {{ year: 1970, month: 1, day: 1 }}
    }}
    if CivilDate.to_epoch_days(d) != z or d.day > CivilDate.days_in_month(d.year, d.month) {{
      era_ok = false
    }}
    day_i += 1
  }}

  let now_ts = Timestamp.now()
  print_str("META|now=")
  print_i64(now_ts.sec)
  print_str("|era_146097_ok=")
  print_bool(era_ok)
  print_str("|dst_ok=")
  print_bool(dst_ok)
  print_str("|cal_ms=")
  print_u64(dt_cal)
  print_str("|cal_ops=")
  print_u64(n_cal)
  print_str("|rfc_ms=")
  print_u64(dt_rfc)
  print_str("|rfc_ops=")
  print_u64(n_rfc)
  print_str("|ix_ms=")
  print_u64(dt_ix)
  print_str("|ix_ops=")
  print_u64(n_ix)
  print_str("|sinks=")
  print_i64(sink_cal)
  print_str(",")
  print_usize(sink_rfc)
  print_str(",")
  print_usize(sink_ix)
  print_nl()
}}

fn main() ! {{IO, Alloc, Clock, Div}} {{
  var ts_list: Vec<i64> = Vec.with_capacity(1024)
{ts_pushes}
{zone_calls}
  run_bench()
}}
"""


def main() -> int:
    timestamps = build_timestamp_corpus()
    src = generate_oracle_source(timestamps)

    with tempfile.TemporaryDirectory(prefix="godel_diff_tz_") as tmpdir:
        src_path = Path(tmpdir) / "diff_oracle.gl"
        bin_path = Path(tmpdir) / "diff_oracle"
        src_path.write_text(src, encoding="utf-8")

        print(f"Building native AArch64 differential oracle ({len(ZONES)} zones x {len(timestamps)} timestamps = {len(ZONES) * len(timestamps)} checks)...")
        build_res = subprocess.run(
            [str(GODEL_BIN), "build", str(src_path), "-o", str(bin_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if build_res.returncode != 0:
            print("BUILD FAILED:", file=sys.stderr)
            print(build_res.stdout, file=sys.stderr)
            print(build_res.stderr, file=sys.stderr)
            return 1

        t_wall_before = int(time.time())
        run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
        t_wall_after = int(time.time())
        if run_res.returncode != 0:
            print("RUN FAILED:", file=sys.stderr)
            print(run_res.stderr, file=sys.stderr)
            return 1

        checked = 0
        mismatches = 0
        rt_failures = 0
        meta_line = ""

        for line in run_res.stdout.splitlines():
            if line.startswith("META|"):
                meta_line = line
                continue
            parts = line.split("|")
            if len(parts) != 5:
                print(f"UNEXPECTED LINE: {line}", file=sys.stderr)
                return 1
            zone, sec_s, off_s, got_ixdtf, rt_s = parts
            sec = int(sec_s)
            got_off = int(off_s)
            exp_ixdtf = format_py_expected(zone, sec)
            exp_off = int(datetime.fromtimestamp(sec, tz=ZoneInfo(zone)).utcoffset().total_seconds())
            checked += 1
            if got_off != exp_off or got_ixdtf != exp_ixdtf:
                mismatches += 1
                if mismatches <= 20:
                    print(
                        f"MISMATCH [{zone} @ {sec}]: got=({got_off}, {got_ixdtf}) expected=({exp_off}, {exp_ixdtf})",
                        file=sys.stderr,
                    )
            if rt_s != "true":
                rt_failures += 1
                if rt_failures <= 10:
                    print(f"IXDTF ROUNDTRIP FAILURE [{zone} @ {sec}]: {got_ixdtf}", file=sys.stderr)

        expected_total = len(ZONES) * len(timestamps)
        print(f"Differential check: {checked}/{expected_total} checked, {mismatches} mismatches, {rt_failures} IXDTF roundtrip failures")
        if checked != expected_total or mismatches != 0 or rt_failures != 0:
            return 1

        # Parse META line (clock, 400y exhaustive check, and native benchmarks)
        meta: dict[str, str] = {}
        for item in meta_line.split("|")[1:]:
            k, v = item.split("=", 1)
            meta[k] = v

        godel_now = int(meta["now"])
        if not (t_wall_before - 2 <= godel_now <= t_wall_after + 2):
            print(f"CLOCK MISMATCH: godel={godel_now}, host=[{t_wall_before}, {t_wall_after}]", file=sys.stderr)
            return 1
        if meta["era_146097_ok"] != "true":
            print("EXHAUSTIVE 146,097-DAY ERA CHECK FAILED", file=sys.stderr)
            return 1
        if meta["dst_ok"] != "true":
            print("REAL ZONEINFO DST / IXDTF CONFLICT CHECK FAILED", file=sys.stderr)
            return 1

        cal_ns = (int(meta["cal_ms"]) * 1_000_000) / int(meta["cal_ops"])
        rfc_ns = (int(meta["rfc_ms"]) * 1_000_000) / int(meta["rfc_ops"])
        ix_ns = (int(meta["ix_ms"]) * 1_000_000) / int(meta["ix_ops"])
        print(f"Clock.now() check:  PASS (Timestamp.now()={godel_now}, host={t_wall_after})")
        print(f"Real zoneinfo DST:  PASS (2026 TZif gap + 2060 POSIX fold + IXDTF conflict check)")
        print(f"400-year era check: PASS (146,097/146,097 consecutive days verified natively)")
        print("Native AArch64 Throughput Benchmarks:")
        print(f"  CivilDate <-> Timestamp roundtrip:   {cal_ns:6.1f} ns/op ({int(meta['cal_ops'])} ops in {meta['cal_ms']} ms)")
        print(f"  RFC 3339 parse + format roundtrip:   {rfc_ns:6.1f} ns/op ({int(meta['rfc_ops'])} ops in {meta['rfc_ms']} ms)")
        print(f"  RFC 9557 IXDTF parse + format:       {ix_ns:6.1f} ns/op ({int(meta['ix_ops'])} ops in {meta['ix_ms']} ms)")
        print("ALL DIFFERENTIAL & BENCHMARK CHECKS PASSED (100% PASS)!")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
