from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from bs4 import BeautifulSoup
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright

logger = logging.getLogger(__name__)

BSE_TOP_GAINERS_URL = (
    "https://www.bseindia.com/markets/equity/EQReports/mktwatchR.html"
    "?filter=gainer*all$all$"
)
IST = timezone(timedelta(hours=5, minutes=30))


@dataclass(frozen=True)
class GainerRecord:
    security_code: str
    company_name: str
    ltp: str
    pct_change: str


@dataclass
class ScrapeResult:
    records: list[GainerRecord]
    scraped_at_ist: str
    source_url: str
    from_cache: bool = False
    stale: bool = False
    notice: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": [asdict(r) for r in self.records],
            "count": len(self.records),
            "scraped_at_ist": self.scraped_at_ist,
            "source_url": self.source_url,
            "from_cache": self.from_cache,
            "stale": self.stale,
            "notice": self.notice,
        }


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _is_numeric_like(value: str) -> bool:
    cleaned = value.replace(",", "").replace("%", "").replace("+", "").replace("-", "").strip()
    if not cleaned:
        return False
    try:
        float(cleaned)
        return True
    except ValueError:
        return False


def _detect_column_indices(header_cells: list[str]) -> dict[str, int]:
    """Map semantic fields to column indices from normalized table headers."""
    normalized = [_clean_text(h).lower() for h in header_cells]
    mapping: dict[str, int] = {}

    for idx, text in enumerate(normalized):
        if "code" in text or "symbol" in text or text == "scrip":
            mapping.setdefault("security_code", idx)
        elif "name" in text or "company" in text or "security" in text:
            if idx != mapping.get("security_code"):
                mapping.setdefault("company_name", idx)
        elif "ltp" in text or "last" in text or "price" in text or "close" in text:
            if "prev" not in text and "open" not in text and "high" not in text and "low" not in text:
                mapping.setdefault("ltp", idx)
        elif "%" in text or "chg" in text or "change" in text:
            if "%" in text or "pct" in text or "per" in text:
                mapping["pct_change"] = idx
            else:
                mapping.setdefault("pct_change", idx)

    return mapping


def parse_bse_gainers_html(html: str) -> list[GainerRecord]:
    """Parse BSE Top Gainers table from rendered DOM HTML."""
    soup = BeautifulSoup(html, "lxml")
    tables = soup.find_all("table")
    best_records: list[GainerRecord] = []

    for table in tables:
        rows = table.find_all("tr")
        if len(rows) < 2:
            continue

        header_idx = -1
        col_map: dict[str, int] = {}

        for i, row in enumerate(rows[:5]):
            cells = [_clean_text(c.get_text(" ", strip=True)) for c in row.find_all(["th", "td"])]
            if len(cells) < 4:
                continue
            candidate_map = _detect_column_indices(cells)
            if {"security_code", "company_name", "ltp", "pct_change"}.issubset(candidate_map):
                header_idx = i
                col_map = candidate_map
                break

        if header_idx == -1:
            continue

        records: list[GainerRecord] = []
        for row in rows[header_idx + 1 :]:
            td_elements = row.find_all("td")
            cols = [_clean_text(td.get_text(" ", strip=True)) for td in td_elements]
            if len(cols) <= max(col_map.values()):
                continue

            raw_code = cols[col_map["security_code"]]
            company_td = td_elements[col_map["company_name"]]
            cell_company = cols[col_map["company_name"]]
            ltp = cols[col_map["ltp"]]
            pct_change = cols[col_map["pct_change"]]

            title_attr = company_td.get("title")
            if not title_attr:
                anchor = company_td.find("a")
                title_attr = anchor.get("title") if anchor else None
            full_company_name = _clean_text(str(title_attr)) if title_attr else ""

            if (
                full_company_name
                and cell_company
                and full_company_name.lower() != cell_company.lower()
            ):
                security_code = f"{raw_code} / {cell_company}" if raw_code else cell_company
                company_name = full_company_name
            else:
                security_code = raw_code
                company_name = full_company_name or cell_company

            if not security_code or not company_name or not _is_numeric_like(ltp):
                continue

            if pct_change and not pct_change.endswith("%") and _is_numeric_like(pct_change):
                pct_change = f"{pct_change}%"

            records.append(
                GainerRecord(
                    security_code=security_code,
                    company_name=company_name,
                    ltp=ltp,
                    pct_change=pct_change,
                )
            )

        if len(records) > len(best_records):
            best_records = records

    return best_records


class BSETopGainersScraper:
    """Async Playwright scraper with TTL caching and stale-if-error fallback."""

    def __init__(self, cache_ttl_seconds: int = 60, timeout_ms: int = 30000) -> None:
        self.cache_ttl_seconds = cache_ttl_seconds
        self.timeout_ms = timeout_ms
        self._cache: ScrapeResult | None = None
        self._cache_timestamp: float = 0.0
        self._lock = asyncio.Lock()

    async def get_top_gainers(self, force_refresh: bool = False) -> ScrapeResult:
        now = time.monotonic()
        if (
            not force_refresh
            and self._cache is not None
            and (now - self._cache_timestamp) < self.cache_ttl_seconds
        ):
            return ScrapeResult(
                records=self._cache.records,
                scraped_at_ist=self._cache.scraped_at_ist,
                source_url=self._cache.source_url,
                from_cache=True,
                stale=False,
                notice=self._cache.notice,
            )

        async with self._lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._cache is not None
                and (now - self._cache_timestamp) < self.cache_ttl_seconds
            ):
                return ScrapeResult(
                    records=self._cache.records,
                    scraped_at_ist=self._cache.scraped_at_ist,
                    source_url=self._cache.source_url,
                    from_cache=True,
                    stale=False,
                    notice=self._cache.notice,
                )

            try:
                html = await self._fetch_rendered_html()
                records = parse_bse_gainers_html(html)
                timestamp_ist = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")

                notice = None
                if not records:
                    notice = (
                        "No gainer rows were returned by BSE at this time. "
                        "Markets may be closed or the exchange table is temporarily empty."
                    )

                result = ScrapeResult(
                    records=records,
                    scraped_at_ist=timestamp_ist,
                    source_url=BSE_TOP_GAINERS_URL,
                    from_cache=False,
                    stale=False,
                    notice=notice,
                )
                if records or self._cache is None:
                    self._cache = result
                    self._cache_timestamp = time.monotonic()
                return result

            except Exception as exc:
                logger.exception("Failed to scrape BSE Top Gainers: %s", exc)
                if self._cache is not None:
                    return ScrapeResult(
                        records=self._cache.records,
                        scraped_at_ist=self._cache.scraped_at_ist,
                        source_url=self._cache.source_url,
                        from_cache=True,
                        stale=True,
                        notice=f"Showing cached snapshot because live refresh failed: {exc}",
                    )
                raise

    async def _wait_for_table_hydration(self, page: Any) -> str:
        """Wait for Angular DOM hydration without evaluating scripts under strict CSP."""
        deadline = time.monotonic() + (self.timeout_ms / 1000.0)
        try:
            await page.locator("table").first.wait_for(
                state="attached",
                timeout=self.timeout_ms,
            )
        except PlaywrightTimeoutError:
            pass

        last_html = await page.content()
        while time.monotonic() < deadline:
            last_html = await page.content()
            title = (await page.title()).strip().lower()
            if "access denied" in title:
                raise RuntimeError("BSE blocked automated access (Access Denied).")
            if parse_bse_gainers_html(last_html):
                return last_html
            lower_html = last_html.lower()
            if "no record found" in lower_html or "no data found" in lower_html:
                return last_html
            await page.wait_for_timeout(350)

        try:
            await page.wait_for_load_state("networkidle", timeout=5000)
            last_html = await page.content()
        except PlaywrightTimeoutError:
            pass
        return last_html

    async def _fetch_rendered_html(self) -> str:
        async with async_playwright() as p:
            launch_kwargs: dict[str, Any] = {
                "headless": True,
                "ignore_default_args": ["--enable-automation"],
                "args": [
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                ],
            }
            try:
                browser = await p.chromium.launch(channel="chromium", **launch_kwargs)
            except Exception:
                browser = await p.chromium.launch(**launch_kwargs)

            context = await browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                viewport={"width": 1366, "height": 900},
                locale="en-IN",
                timezone_id="Asia/Kolkata",
                extra_http_headers={
                    "Accept-Language": "en-IN,en;q=0.9",
                },
            )

            try:
                page = await context.new_page()
                await page.add_init_script(
                    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
                )

                response = await page.goto(
                    BSE_TOP_GAINERS_URL,
                    wait_until="domcontentloaded",
                    timeout=self.timeout_ms,
                )
                if response is not None and response.status >= 400:
                    raise RuntimeError(
                        f"BSE returned HTTP {response.status} ({response.status_text or 'Error'})."
                    )

                title = (await page.title()).strip().lower()
                if "access denied" in title:
                    raise RuntimeError("BSE blocked automated access (Access Denied).")

                return await self._wait_for_table_hydration(page)
            finally:
                await context.close()
                await browser.close()


def create_scraper_from_env() -> BSETopGainersScraper:
    ttl = int(os.getenv("BSE_CACHE_TTL_SECONDS", "60"))
    timeout_ms = int(os.getenv("BSE_SCRAPE_TIMEOUT_MS", "30000"))
    return BSETopGainersScraper(cache_ttl_seconds=ttl, timeout_ms=timeout_ms)
