from __future__ import annotations

import logging
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from project1_bse_scraper.scraper import create_scraper_from_env

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(title="BSE India Live Top Gainers Scraper")
scraper = create_scraper_from_env()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/gainers")
async def api_gainers(refresh: bool = Query(default=False)) -> JSONResponse:
    try:
        result = await scraper.get_top_gainers(force_refresh=refresh)
        return JSONResponse(content=result.to_dict())
    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={"error": f"Unable to fetch BSE Top Gainers: {exc}"},
        )


@app.get("/", response_class=HTMLResponse)
async def index(request: Request, refresh: bool = Query(default=False)) -> HTMLResponse:
    error_message = None
    data = None

    try:
        data = await scraper.get_top_gainers(force_refresh=refresh)
    except Exception as exc:
        error_message = f"Unable to fetch live data from BSE India: {exc}"

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "data": data,
            "error_message": error_message,
        },
    )
