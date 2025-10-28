# scraper.py
import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
from urllib.parse import urljoin
import os
import feedparser
#this is mine web scraping module (scraper.py). It collects verified claims from trusted sources (FactCheck.lk and AltNews) and saves them into a CSV file.

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) FakeNewsVerifierBot/0.1"}
#✅ Explanation:
#Sets a fake browser user agent header so websites don’t block the script (many sites deny access to bots if no header is provided).

def scrape_factcheck_lk_rss(limit=30):
    url = "https://factcheck.lk/feed/"
    feed = feedparser.parse(url)
    items = []
    for entry in feed.entries[:limit]:
        title = entry.title
        link = entry.link
        # Some entries include summary text
        summary = entry.get("summary", "")
        items.append({
            "id": None,
            "source": "FactCheck.lk",
            "claim": title,
            "verdict": "",
            "language": "en",
            "url": link,
            "full_text": summary
        })
    print(f"✅ Scraped {len(items)} items from FactCheck.lk RSS feed")
    return items
#✅ Handles errors gracefully (skips broken pages).
#✅ Moves to next page and waits before new request.  

def scrape_altnews(limit=30):
    base = "https://www.altnews.in"
    items = []
    try:
        r = requests.get(base, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return items
        soup = BeautifulSoup(r.text, "html.parser")
        cards = soup.select("article")[:limit]
        for c in cards:
            a = c.find("a", href=True)
            if not a:
                continue
            link = urljoin(base, a["href"])
            try:
                rr = requests.get(link, headers=HEADERS, timeout=15)
                ss = BeautifulSoup(rr.text, "html.parser")
                title = ss.find("h1").get_text(strip=True) if ss.find("h1") else ""
                paragraphs = " ".join([p.get_text(strip=True) for p in ss.select("div.entry-content p")])
                items.append({"id": None, "source": "AltNews", "claim": title,
                              "verdict": "", "language": "en", "url": link, "full_text": paragraphs})
                time.sleep(0.3)
            except Exception:
                continue
    except Exception:
        pass
    return items

#save the items to a csv file, checks if anything was scraped -exist if not
def save_to_csv(items, out="trusted_sources.csv"):
    if not items:
        print("No items scraped.")
        return
    #Converts items list into a Pandas DataFrame and assigns unique IDs for each record.
    df = pd.DataFrame(items)
    if "id" not in df.columns or df["id"].isnull().all():
        df["id"] = df.reset_index().index + 1
    # ensure output folder exists
    out_dir = os.path.dirname(out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} rows to {out}")

if __name__ == "__main__":
    print("Scraping FactCheck.lk (Rss)...")
    items = scrape_factcheck_lk_rss(limit=10)
    print("Scraping AltNews (sample)...")
    items += scrape_altnews(limit=10)
    save_to_csv(items, out="trusted_sources.csv")

#✅ When you run the file (python scraper.py):
#Scrapes 20 articles from FactCheck.lk.
#Scrapes 10 from AltNews.
#Saves combined results into one file — trusted_sources.csv.
