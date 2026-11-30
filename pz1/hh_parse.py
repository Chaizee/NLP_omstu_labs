from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import aiohttp
import pandas as pd
from bs4 import BeautifulSoup

from text_preprocessing import preprocess_descriptions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

SEARCH_URL = "https://hh.ru/search/vacancy"
VACANCY_URL = "https://hh.ru/vacancy/{}"
ID_RE = re.compile(r"hh\.ru/vacancy/(\d+)")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.7",
}


def _qa(soup: BeautifulSoup, name: str) -> str:
    el = soup.find(attrs={"data-qa": name})
    return el.get_text(" ", strip=True) if el else ""


def _format_salary(comp: dict[str, Any], soup: BeautifulSoup) -> str:
    if comp.get("noCompensation"):
        return ""
    parts = []
    if comp.get("from") is not None:
        parts.append(f"от {comp['from']}")
    if comp.get("to") is not None:
        parts.append(f"до {comp['to']}")
    if parts and comp.get("currencyCode"):
        parts.append(comp["currencyCode"])
    if parts and comp.get("gross") is not None:
        parts.append("(до вычета налогов)" if comp["gross"] else "(на руки)")
    return " ".join(parts) or _qa(soup, "vacancy-salary")


def parse_vacancy_html(vid: str, html_text: str) -> dict[str, Any] | None:
    if not html_text:
        return None
    soup = BeautifulSoup(html_text, "html.parser")
    tpl = soup.find("template", id="HH-Lux-InitialState")
    vac = None
    if tpl and tpl.text:
        try:
            vac = json.loads(tpl.text)["vacancyView"]["vacancyFull"]["vacancy"]
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    if vac:
        comp = {} if (vac.get("compensation") or {}).get("noCompensation") else (vac.get("compensation") or {})
        company = vac.get("company") or {}
        exp = vac.get("workExperience")
        return {
            "vacancy_id": vid,
            "title": vac.get("name") or "",
            "url": VACANCY_URL.format(vid),
            "employer_id": str(company["id"]) if company.get("id") is not None else None,
            "employer_name": company.get("visibleName") or company.get("name") or "",
            "employer_trusted": company.get("trusted"),
            "salary_from": comp.get("from"),
            "salary_to": comp.get("to"),
            "salary_currency": comp.get("currencyCode"),
            "salary_gross": comp.get("gross"),
            "salary_mode": comp.get("mode"),
            "salary_text": _format_salary(comp, soup),
            "area": (vac.get("area") or {}).get("name") or "",
            "work_experience": (exp.get("name") or exp.get("id") or "") if isinstance(exp, dict) else str(exp or ""),
            "key_skills": ", ".join(str(s) for s in (vac.get("keySkills") or []) if s),
            "published_at": vac.get("publicationTimeIso") or "",
            "description_raw": vac.get("description") or "",
        }

    title = _qa(soup, "vacancy-title")
    if not title:
        return None
    desc_el = soup.find(attrs={"data-qa": "vacancy-description"})
    return {
        "vacancy_id": vid, "title": title, "url": VACANCY_URL.format(vid),
        "employer_id": None, "employer_name": _qa(soup, "vacancy-company-name"), "employer_trusted": None,
        "salary_from": None, "salary_to": None, "salary_currency": None, "salary_gross": None, "salary_mode": None,
        "salary_text": _qa(soup, "vacancy-salary"),
        "area": _qa(soup, "vacancy-view-location"), "work_experience": _qa(soup, "vacancy-experience"),
        "key_skills": "", "published_at": "", "description_raw": str(desc_el) if desc_el else "",
    }


async def fetch_text(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    url: str,
    params: dict[str, Any] | None = None,
    retries: int = 3,
    delay: float = 0.25,
) -> str | None:
    for attempt in range(1, retries + 1):
        try:
            async with sem:
                if delay > 0:
                    await asyncio.sleep(delay)
                async with session.get(url, params=params) as resp:
                    if resp.status == 200:
                        return await resp.text()
                    if resp.status not in (429, 500, 502, 503, 504):
                        return None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        await asyncio.sleep(1.2 * attempt)
    return None


async def scrape_vacancies(
    queries: list[str], pages: int, concurrency: int, workers: int, delay: float
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=20)
    async with aiohttp.ClientSession(headers=HEADERS, timeout=timeout, connector=aiohttp.TCPConnector(limit=concurrency)) as session:
        search_pages = await asyncio.gather(*(
            fetch_text(session, sem, SEARCH_URL, {"text": q, "page": p}, delay=delay)
            for q in queries for p in range(pages)
        ))
        vids = list(dict.fromkeys(vid for html in search_pages if html for vid in ID_RE.findall(html)))
        log.info("Найдено уникальных вакансий: %d", len(vids))
        if not vids:
            return []
        pages_html = await asyncio.gather(*(fetch_text(session, sem, VACANCY_URL.format(v), delay=delay) for v in vids))

    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parsed = await asyncio.gather(*(
            loop.run_in_executor(pool, parse_vacancy_html, vid, html)
            for vid, html in zip(vids, pages_html) if html
        ))
    return [r for r in parsed if r]


def main() -> None:
    p = argparse.ArgumentParser(description="Парсер вакансий hh.ru с предобработкой текста")
    p.add_argument("--queries", nargs="+", default=["Python", "Data Scientist", "NLP"])
    p.add_argument("--pages", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--delay", type=float, default=0.25)
    p.add_argument("--output-prefix", default="vacancies_dataset")
    args = p.parse_args()

    records = asyncio.run(scrape_vacancies(args.queries, args.pages, args.concurrency, args.workers, args.delay))
    if not records:
        log.error("Не удалось собрать вакансии.")
        return

    df = pd.DataFrame(records)
    df["description_clean"], df["description_lemmas"] = preprocess_descriptions(
        df["description_raw"].fillna(""), max_workers=args.workers
    )
    out = Path(__file__).resolve().parent
    df.to_csv(out / f"{args.output_prefix}.csv", index=False, encoding="utf-8-sig")
    df.to_parquet(out / f"{args.output_prefix}.parquet", index=False)
    log.info(
        "Сохранено %d вакансий (с зарплатой: %d, работодателей: %d)",
        len(df), df["salary_text"].astype(bool).sum(), df["employer_name"].nunique(),
    )


if __name__ == "__main__":
    main()
