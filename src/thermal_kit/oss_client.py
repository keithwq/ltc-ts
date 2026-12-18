"""Zero-dependency async Aliyun OSS client for MI1602 38,720-byte .bin frames.

Supports standard Aliyun OSS V1 HMAC-SHA1 request signing (or anonymous access for
public-read buckets) over aiohttp, automatic loading of `.env.local` / `.env`,
prefix/object listing, single-frame streaming download, and local sync into
`data/oss_cache/` for immediate replay & LTC analytics.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from email.utils import formatdate, parsedate_to_datetime
import hashlib
import hmac
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import quote, urlencode, urlparse
import xml.etree.ElementTree as ET

import aiohttp

from .protocol import SPI_FRAME_BYTES, ThermalFrame, parse_spi_frame


def load_local_env(repo_root: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from `.env` and `.env.local` without overriding real OS env vars."""
    root = repo_root or Path(__file__).resolve().parents[2]
    loaded: dict[str, str] = {}
    for fname in (".env", ".env.local"):
        fpath = root / fname
        if not fpath.is_file():
            continue
        for raw_line in fpath.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                loaded[key] = val
    # OS environment variables take highest precedence
    for key in list(loaded.keys()):
        if key in os.environ and os.environ[key] != "":
            loaded[key] = os.environ[key]
    for key in (
        "ALIYUN_OSS_REGION",
        "ALIYUN_OSS_ENDPOINT",
        "ALIYUN_OSS_BUCKET",
        "ALIYUN_OSS_PREFIX",
        "ALIYUN_OSS_ACCESS_KEY_ID",
        "ALIYUN_OSS_ACCESS_KEY_SECRET",
    ):
        if key in os.environ and os.environ[key] != "":
            loaded[key] = os.environ[key]
    return loaded


@dataclass(slots=True)
class AliyunOSSConfig:
    bucket: str = "anqiaokj-thermal-data"
    endpoint: str = "https://oss-cn-shanghai.aliyuncs.com"
    region: str = "cn-shanghai"
    access_key_id: str = ""
    access_key_secret: str = ""
    default_prefix: str = ""

    @property
    def host(self) -> str:
        parsed = urlparse(self.endpoint if "://" in self.endpoint else f"https://{self.endpoint}")
        netloc = parsed.netloc or parsed.path
        if netloc.startswith(f"{self.bucket}."):
            return netloc
        return f"{self.bucket}.{netloc}"

    @property
    def scheme(self) -> str:
        parsed = urlparse(self.endpoint if "://" in self.endpoint else f"https://{self.endpoint}")
        return parsed.scheme or "https"

    @property
    def has_access_key(self) -> bool:
        return bool(self.access_key_id.strip() and self.access_key_secret.strip())

    def masked_access_key_id(self) -> str:
        ak = self.access_key_id.strip()
        if not ak:
            return ""
        if len(ak) <= 8:
            return ak[:2] + "****"
        return f"{ak[:4]}****{ak[-4:]}"

    def public_status(self) -> dict[str, Any]:
        """Return safe non-secret status summary for API responses and UI."""
        return {
            "bucket": self.bucket,
            "region": self.region,
            "endpoint": self.endpoint,
            "host": self.host,
            "configured": self.has_access_key,
            "access_key_id_masked": self.masked_access_key_id(),
            "default_prefix": self.default_prefix,
        }

    @classmethod
    def from_local_env(cls, repo_root: Path | None = None) -> "AliyunOSSConfig":
        env = load_local_env(repo_root)
        return cls(
            bucket=env.get("ALIYUN_OSS_BUCKET") or "anqiaokj-thermal-data",
            endpoint=env.get("ALIYUN_OSS_ENDPOINT") or "https://oss-cn-shanghai.aliyuncs.com",
            region=env.get("ALIYUN_OSS_REGION") or "cn-shanghai",
            access_key_id=env.get("ALIYUN_OSS_ACCESS_KEY_ID", ""),
            access_key_secret=env.get("ALIYUN_OSS_ACCESS_KEY_SECRET", ""),
            default_prefix=env.get("ALIYUN_OSS_PREFIX", ""),
        )


@dataclass(slots=True)
class OSSObjectInfo:
    key: str
    size: int
    last_modified: str
    etag: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "size": self.size,
            "last_modified": self.last_modified,
            "etag": self.etag,
        }


def sign_oss_v1_headers(
    *,
    method: str,
    bucket: str,
    object_key: str,
    access_key_id: str,
    access_key_secret: str,
    date_gmt: str | None = None,
    content_type: str = "",
    content_md5: str = "",
    subresources: dict[str, str] | None = None,
) -> dict[str, str]:
    """Compute standard Aliyun OSS V1 Authorization and Date headers."""
    date_str = date_gmt or formatdate(usegmt=True)
    clean_key = object_key.lstrip("/")
    canonical_resource = f"/{bucket}/{clean_key}"
    if subresources:
        parts = []
        for k in sorted(subresources.keys()):
            v = subresources[k]
            parts.append(f"{k}={v}" if v != "" else k)
        canonical_resource = f"{canonical_resource}?{'&'.join(parts)}"
    string_to_sign = f"{method.upper()}\n{content_md5}\n{content_type}\n{date_str}\n{canonical_resource}"
    sig = base64.b64encode(
        hmac.new(
            access_key_secret.encode("utf-8"),
            string_to_sign.encode("utf-8"),
            hashlib.sha1,
        ).digest()
    ).decode("ascii")
    headers = {
        "Date": date_str,
        "Authorization": f"OSS {access_key_id}:{sig}",
    }
    if content_type:
        headers["Content-Type"] = content_type
    if content_md5:
        headers["Content-MD5"] = content_md5
    return headers


def parse_list_objects_v2_xml(xml_text: str) -> dict[str, Any]:
    """Parse Aliyun OSS ListObjectsV2 XML response into objects, common_prefixes, and pagination."""
    root = ET.fromstring(xml_text)

    def _strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    objects: list[OSSObjectInfo] = []
    prefixes: list[str] = []
    is_truncated = False
    next_token = ""

    for child in root:
        tag = _strip_ns(child.tag)
        if tag == "IsTruncated":
            is_truncated = (child.text or "").strip().lower() == "true"
        elif tag == "NextContinuationToken":
            next_token = (child.text or "").strip()
        elif tag == "CommonPrefixes":
            for sub in child:
                if _strip_ns(sub.tag) == "Prefix" and sub.text:
                    prefixes.append(sub.text)
        elif tag == "Contents":
            fields: dict[str, str] = {}
            for sub in child:
                fields[_strip_ns(sub.tag)] = (sub.text or "").strip()
            if "Key" in fields:
                objects.append(
                    OSSObjectInfo(
                        key=fields["Key"],
                        size=int(fields.get("Size", "0") or 0),
                        last_modified=fields.get("LastModified", ""),
                        etag=fields.get("ETag", "").strip('"'),
                    )
                )

    return {
        "objects": objects,
        "common_prefixes": prefixes,
        "is_truncated": is_truncated,
        "next_continuation_token": next_token,
    }


class AliyunOSSClient:
    """Async Aliyun OSS client for browsing, downloading, and syncing MI1602 .bin frames."""

    def __init__(self, config: AliyunOSSConfig | None = None) -> None:
        self.config = config or AliyunOSSConfig.from_local_env()
        self.last_server_clock_offset_s: float | None = None

    def _update_server_clock_offset(self, date_header: str | None) -> None:
        if not date_header:
            return
        try:
            srv_ts = parsedate_to_datetime(date_header).timestamp()
            sample = srv_ts - time.time()
            if self.last_server_clock_offset_s is None or abs(sample - self.last_server_clock_offset_s) > 3.0:
                self.last_server_clock_offset_s = sample
            else:
                self.last_server_clock_offset_s = 0.8 * self.last_server_clock_offset_s + 0.2 * sample
        except Exception:
            pass

    def _build_headers(
        self,
        method: str,
        object_key: str = "",
        *,
        subresources: dict[str, str] | None = None,
    ) -> dict[str, str]:
        if self.config.has_access_key:
            return sign_oss_v1_headers(
                method=method,
                bucket=self.config.bucket,
                object_key=object_key,
                access_key_id=self.config.access_key_id,
                access_key_secret=self.config.access_key_secret,
                subresources=subresources,
            )
        return {"Date": formatdate(usegmt=True)}

    async def list_objects(
        self,
        *,
        prefix: str = "",
        delimiter: str = "",
        max_keys: int = 100,
        continuation_token: str = "",
        start_after: str = "",
        session: aiohttp.ClientSession | None = None,
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> dict[str, Any]:
        params: dict[str, str] = {"list-type": "2", "max-keys": str(max(1, min(1000, max_keys)))}
        subresources: dict[str, str] = {}
        if prefix:
            params["prefix"] = prefix
        if delimiter:
            params["delimiter"] = delimiter
        if start_after:
            params["start-after"] = start_after
        if continuation_token:
            params["continuation-token"] = continuation_token
            subresources["continuation-token"] = continuation_token

        url = f"{self.config.scheme}://{self.config.host}/?{urlencode(params)}"
        headers = self._build_headers("GET", "", subresources=subresources or None)

        own_session = session is None
        sess = session or aiohttp.ClientSession(timeout=timeout or aiohttp.ClientTimeout(total=15))
        req_kwargs: dict[str, Any] = {"headers": headers}
        if timeout is not None and not own_session:
            req_kwargs["timeout"] = timeout
        try:
            async with sess.get(url, **req_kwargs) as resp:
                self._update_server_clock_offset(resp.headers.get("Date"))
                text = await resp.text()
                if resp.status != 200:
                    raise PermissionError(f"OSS ListObjectsV2 failed (HTTP {resp.status}): {text[:400]}")
                return parse_list_objects_v2_xml(text)
        finally:
            if own_session:
                await sess.close()

    async def get_object_bytes(
        self,
        object_key: str,
        *,
        session: aiohttp.ClientSession | None = None,
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> bytes:
        clean_key = object_key.lstrip("/")
        quoted_key = quote(clean_key, safe="/-_.~")
        url = f"{self.config.scheme}://{self.config.host}/{quoted_key}"
        headers = self._build_headers("GET", clean_key)

        own_session = session is None
        sess = session or aiohttp.ClientSession(timeout=timeout or aiohttp.ClientTimeout(total=20))
        req_kwargs: dict[str, Any] = {"headers": headers}
        if timeout is not None and not own_session:
            req_kwargs["timeout"] = timeout
        try:
            async with sess.get(url, **req_kwargs) as resp:
                self._update_server_clock_offset(resp.headers.get("Date"))
                data = await resp.read()
                if resp.status != 200:
                    raise PermissionError(
                        f"OSS GetObject '{clean_key}' failed (HTTP {resp.status}): {data[:300].decode('utf-8', 'replace')}"
                    )
                return data
        finally:
            if own_session:
                await sess.close()

    async def download_frame(
        self,
        object_key: str,
        *,
        verify_crc: bool = True,
        session: aiohttp.ClientSession | None = None,
    ) -> ThermalFrame:
        raw = await self.get_object_bytes(object_key, session=session)
        return parse_spi_frame(raw, verify_crc=verify_crc, source_name=object_key)

    async def list_devices_and_dates(
        self,
        *,
        root_prefix: str = "thermal/",
        session: aiohttp.ClientSession | None = None,
    ) -> list[dict[str, Any]]:
        """Discover devices and date folders under `thermal/<DEVICE>/<YYYYMMDD>/`."""
        own_session = session is None
        sess = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20))
        try:
            top = await self.list_objects(prefix=root_prefix, delimiter="/", max_keys=200, session=sess)
            dev_prefixes = sorted(top["common_prefixes"])

            async def _list_dates(dev_pref: str) -> dict[str, Any]:
                dev_id = dev_pref[len(root_prefix) :].strip("/")
                res = await self.list_objects(prefix=dev_pref, delimiter="/", max_keys=200, session=sess)
                dates = []
                for dp in sorted(res["common_prefixes"], reverse=True):
                    dname = dp[len(dev_pref) :].strip("/")
                    if dname:
                        dates.append({"date": dname, "prefix": dp})
                return {"device_id": dev_id, "prefix": dev_pref, "dates": dates}

            if not dev_prefixes:
                return []
            return list(await asyncio.gather(*(_list_dates(p) for p in dev_prefixes)))
        finally:
            if own_session:
                await sess.close()

    async def find_latest_hhmm(
        self,
        prefix: str,
        *,
        session: aiohttp.ClientSession,
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> str | None:
        """Locate the latest HHMM bucket under a `.../YYYYMMDD/` prefix in ~4 parallel waves."""
        norm = prefix if not prefix or prefix.endswith("/") else prefix + "/"

        async def _has_after(hhmm: str) -> bool:
            res = await self.list_objects(
                prefix=norm,
                start_after=f"{norm}{hhmm}",
                max_keys=1,
                session=session,
                timeout=timeout,
            )
            objs = res["objects"]
            if not objs:
                return False
            # Digits ('0'..'9') sort before ASCII letters; ignore non-timestamped files like manifest.json
            rel = objs[0].key[len(norm) :] if objs[0].key.startswith(norm) else objs[0].key
            return len(rel) >= 6 and rel[:6].isdigit()

        # Wave 1: 6-hour blocks
        blocks = [18, 12, 6, 0]
        b_res = await asyncio.gather(*(_has_after(f"{h:02d}") for h in blocks))
        base_h = None
        for h, ok in zip(blocks, b_res):
            if ok:
                base_h = h
                break
        if base_h is None:
            return None

        # Wave 2: 6 hours in block
        hours = [base_h + k for k in range(5, -1, -1) if base_h + k <= 23]
        h_res = await asyncio.gather(*(_has_after(f"{h:02d}") for h in hours))
        latest_h = next((h for h, ok in zip(hours, h_res) if ok), base_h)

        # Wave 3: 10-minute buckets in latest_h
        tens = [50, 40, 30, 20, 10, 0]
        t_res = await asyncio.gather(*(_has_after(f"{latest_h:02d}{m:02d}") for m in tens))
        latest_ten = next((m for m, ok in zip(tens, t_res) if ok), 0)

        # Wave 4: single minutes in latest_ten..latest_ten+9
        mins = [latest_ten + k for k in range(9, -1, -1)]
        m_res = await asyncio.gather(*(_has_after(f"{latest_h:02d}{m:02d}") for m in mins))
        latest_m = next((m for m, ok in zip(mins, m_res) if ok), latest_ten)
        return f"{latest_h:02d}{latest_m:02d}"

    async def scan_day_periods(
        self,
        prefix: str,
        *,
        slot_minutes: int = 30,
        concurrency: int = 16,
        session: aiohttp.ClientSession | None = None,
    ) -> dict[str, Any]:
        """Fast O(48) B-tree probe discovering all recorded time periods within a date folder."""
        t0 = time.perf_counter()
        norm = prefix if not prefix or prefix.endswith("/") else prefix + "/"
        slot_min = max(10, min(120, int(slot_minutes)))
        total_slots = (1440 + slot_min - 1) // slot_min

        own_session = session is None
        sess = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15))
        sem = asyncio.Semaphore(max(1, min(24, int(concurrency))))

        def _extract_valid_hhmmss(objs: list[OSSObjectInfo], lo_bound: str, hi_bound: str) -> str:
            for obj in objs:
                rel = obj.key[len(norm) :] if obj.key.startswith(norm) else obj.key
                if (
                    len(rel) >= 6
                    and rel[:6].isdigit()
                    and rel.lower().endswith(".bin")
                    and lo_bound <= rel[:6] < hi_bound
                ):
                    return rel[:6]
            return ""

        async def _probe_slot(idx: int) -> dict[str, Any]:
            m_start = idx * slot_min
            m_end = min(1440, (idx + 1) * slot_min)
            start_hhmmss = f"{m_start // 60:02d}{m_start % 60:02d}00"
            end_hhmmss = "240000" if m_end >= 1440 else f"{m_end // 60:02d}{m_end % 60:02d}00"
            async with sem:
                page = await self.list_objects(
                    prefix=norm,
                    start_after=f"{norm}{start_hhmmss}",
                    max_keys=1,
                    session=sess,
                )
            hit = _extract_valid_hhmmss(page["objects"], start_hhmmss, end_hhmmss)
            return {
                "index": idx,
                "start_hhmm": start_hhmmss[:4],
                "end_hhmm": "2400" if m_end >= 1440 else f"{m_end // 60:02d}{m_end % 60:02d}",
                "start_time": f"{start_hhmmss[0:2]}:{start_hhmmss[2:4]}",
                "active": bool(hit),
                "first_hhmmss": hit,
            }

        try:
            slots = list(await asyncio.gather(*(_probe_slot(i) for i in range(total_slots))))

            # Merge contiguous active slots into continuous intervals
            runs: list[tuple[int, int]] = []
            run_start: int | None = None
            for i, sl in enumerate(slots):
                if sl["active"]:
                    if run_start is None:
                        run_start = i
                elif run_start is not None:
                    runs.append((run_start, i - 1))
                    run_start = None
            if run_start is not None:
                runs.append((run_start, len(slots) - 1))

            # Converge each contiguous run's trailing minute via bounded binary search
            async def _resolve_period(s_idx: int, e_idx: int) -> dict[str, Any]:
                first_hhmmss = str(slots[s_idx]["first_hhmmss"])
                tail_first = str(slots[e_idx]["first_hhmmss"])
                m_slot_lo = e_idx * slot_min
                tail_min = int(tail_first[0:2]) * 60 + int(tail_first[2:4])
                lo_min = max(m_slot_lo, tail_min)
                hi_min = min(1439, (e_idx + 1) * slot_min - 1)
                m_end_bound = min(1440, (e_idx + 1) * slot_min)
                hi_bound = "240000" if m_end_bound >= 1440 else f"{m_end_bound // 60:02d}{m_end_bound % 60:02d}00"
                best_hhmmss = tail_first

                steps = 0
                while lo_min < hi_min and steps < 6:
                    steps += 1
                    mid = (lo_min + hi_min + 1) // 2
                    mid_hhmmss = f"{mid // 60:02d}{mid % 60:02d}00"
                    async with sem:
                        page = await self.list_objects(
                            prefix=norm,
                            start_after=f"{norm}{mid_hhmmss}",
                            max_keys=1,
                            session=sess,
                        )
                    hit = _extract_valid_hhmmss(page["objects"], mid_hhmmss, hi_bound)
                    if hit:
                        best_hhmmss = hit
                        cand_min = int(hit[0:2]) * 60 + int(hit[2:4])
                        lo_min = max(mid, min(hi_min, cand_min))
                    else:
                        hi_min = mid - 1

                end_hhmm = f"{lo_min // 60:02d}{lo_min % 60:02d}"
                start_hhmm = first_hhmmss[:4]
                return {
                    "start_slot": s_idx,
                    "end_slot": e_idx,
                    "start_hhmm": start_hhmm,
                    "end_hhmm": end_hhmm,
                    "first_hhmmss": first_hhmmss,
                    "last_hhmmss": best_hhmmss,
                    "start_time": f"{first_hhmmss[0:2]}:{first_hhmmss[2:4]}:{first_hhmmss[4:6]}",
                    "end_time": f"{end_hhmm[0:2]}:{end_hhmm[2:4]}",
                    "label": f"{start_hhmm[0:2]}:{start_hhmm[2:4]}~{end_hhmm[0:2]}:{end_hhmm[2:4]}",
                }

            periods = list(await asyncio.gather(*(_resolve_period(s, e) for s, e in runs)))
        finally:
            if own_session:
                await sess.close()

        active_slots = sum(1 for sl in slots if sl["active"])
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "prefix": norm,
            "slot_minutes": slot_min,
            "active_slots": active_slots,
            "total_slots": total_slots,
            "first_hhmmss": periods[0]["first_hhmmss"] if periods else "",
            "latest_hhmm": periods[-1]["end_hhmm"] if periods else None,
            "periods": periods,
            "slots": slots,
            "elapsed_ms": elapsed_ms,
        }

    async def collect_bin_objects(
        self,
        *,
        prefix: str,
        max_files: int = 300,
        start_after: str = "",
        tail_latest: bool = False,
        session: aiohttp.ClientSession,
    ) -> list[OSSObjectInfo]:
        """Collect up to `max_files` 38,720-byte .bin objects from OSS (either forward or tail-latest)."""
        norm = prefix
        effective_start = start_after

        if tail_latest and not effective_start:
            latest_hhmm = await self.find_latest_hhmm(norm, session=session)
            if latest_hhmm:
                # Step backwards progressively until we gather at least max_files frames
                latest_total_min = int(latest_hhmm[:2]) * 60 + int(latest_hhmm[2:])
                collected: list[OSSObjectInfo] = []
                for lookback_min in (3, 10, 30, 120, 1440):
                    start_min = max(0, latest_total_min - lookback_min)
                    cand_start = "" if start_min == 0 else f"{norm}{start_min // 60:02d}{start_min % 60:02d}"
                    collected = []
                    token = ""
                    pages = 0
                    while True:
                        page = await self.list_objects(
                            prefix=norm,
                            start_after=cand_start if not token else "",
                            continuation_token=token,
                            max_keys=1000,
                            session=session,
                        )
                        pages += 1
                        for obj in page["objects"]:
                            if obj.size == SPI_FRAME_BYTES and obj.key.lower().endswith(".bin"):
                                collected.append(obj)
                        if not page["is_truncated"] or not page["next_continuation_token"]:
                            break
                        token = page["next_continuation_token"]
                        if pages >= 30:
                            break
                    if len(collected) >= max_files or start_min == 0:
                        break
                return collected[-max_files:] if len(collected) > max_files else collected

        # Forward listing from prefix / start_after
        collected = []
        token = ""
        while len(collected) < max_files:
            page = await self.list_objects(
                prefix=norm,
                start_after=effective_start if not token else "",
                continuation_token=token,
                max_keys=min(1000, max(100, max_files - len(collected) + 32)),
                session=session,
            )
            for obj in page["objects"]:
                if obj.size == SPI_FRAME_BYTES and obj.key.lower().endswith(".bin"):
                    collected.append(obj)
                    if len(collected) >= max_files:
                        break
            if not page["is_truncated"] or not page["next_continuation_token"]:
                break
            token = page["next_continuation_token"]
        return collected

    async def sync_prefix_to_local(
        self,
        *,
        prefix: str = "",
        dest_dir: Path,
        max_files: int = 500,
        start_after: str = "",
        tail_latest: bool = False,
        concurrency: int = 12,
    ) -> dict[str, Any]:
        """Download up to `max_files` 38,720-byte .bin objects under `prefix` into `dest_dir` concurrently."""
        t0 = time.perf_counter()
        dest_dir.mkdir(parents=True, exist_ok=True)
        downloaded = 0
        skipped = 0
        failed = 0

        connector = aiohttp.TCPConnector(limit=max(4, min(24, concurrency + 4)))
        async with aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as sess:
            targets = await self.collect_bin_objects(
                prefix=prefix,
                max_files=max_files,
                start_after=start_after,
                tail_latest=tail_latest,
                session=sess,
            )
            sem = asyncio.Semaphore(max(1, min(16, concurrency)))

            async def _fetch_one(obj: OSSObjectInfo) -> str:
                rel = obj.key[len(prefix) :].lstrip("/") if prefix and obj.key.startswith(prefix) else obj.key.lstrip("/")
                # Flatten basename into dest_dir when syncing a date folder to avoid nested empty trees
                safe_name = Path(rel).name if "/" not in rel else rel
                local_path = dest_dir / safe_name
                if local_path.exists() and local_path.stat().st_size == SPI_FRAME_BYTES:
                    return "skipped"
                local_path.parent.mkdir(parents=True, exist_ok=True)
                async with sem:
                    try:
                        raw = await self.get_object_bytes(obj.key, session=sess)
                        if len(raw) == SPI_FRAME_BYTES:
                            local_path.write_bytes(raw)
                            return "downloaded"
                        return "failed"
                    except Exception:
                        return "failed"

            results = await asyncio.gather(*(_fetch_one(o) for o in targets))
            for r in results:
                if r == "downloaded":
                    downloaded += 1
                elif r == "skipped":
                    skipped += 1
                else:
                    failed += 1

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "bucket": self.config.bucket,
            "prefix": prefix,
            "dest_dir": str(dest_dir),
            "matched": len(targets),
            "downloaded": downloaded,
            "skipped_existing": skipped,
            "failed": failed,
            "first_key": targets[0].key if targets else "",
            "last_key": targets[-1].key if targets else "",
            "elapsed_ms": elapsed_ms,
        }
