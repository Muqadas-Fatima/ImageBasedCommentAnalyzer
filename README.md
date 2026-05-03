# Instagram Scam & Sentiment Analyzer

A full ML pipeline that scrapes an Instagram profile, runs BERT-based
sentiment analysis on comments, and computes a **Trust Score (0–100)**
using statistical scam detection.

---

## Features

| Module | What it does |
|---|---|
| **Instaloader scraper** | Fetches posts + comments (no API key needed) |
| **BERT Sentiment (RoBERTa)** | Classifies each comment: POSITIVE / NEUTRAL / NEGATIVE |
| **Bot pattern detector** | Regex-based detection of spam/scam phrases |
| **Statistical anomaly engine** | Z-score, chi-square, engagement rate analysis |
| **Trust Score (0–100)** | Combined score with verdict: LOW / MEDIUM / HIGH risk |

---

## Installation

```bash
pip install -r requirements.txt
```

> First run downloads the `cardiffnlp/twitter-roberta-base-sentiment-latest`
> model (~500MB). It is cached locally after that.

---

## Usage

### Option A — Edit and run directly

Open `analyzer.py`, scroll to the bottom, and configure:

```python
TARGET_PROFILE  = "some_account"   # Instagram username (no @)
IG_USERNAME     = None             # Your IG login (optional but recommended)
IG_PASSWORD     = None             # Your IG password
MAX_POSTS       = 10
MAX_COMMENTS    = 30
OUTPUT_DIR      = "./reports"
```

Then run:
```bash
python analyzer.py
```

### Option B — Import as a module

```python
from analyzer import analyze_instagram_profile

report = analyze_instagram_profile(
    target_username="some_account",
    ig_username="your_ig_user",   # optional
    ig_password="your_ig_pass",   # optional
    max_posts=10,
    max_comments_per_post=30,
    output_dir="./reports"
)

print(report["trust_score"])   # e.g. 73.5
print(report["verdict"])       # e.g. ⚠️  SUSPICIOUS
```

---

## Trust Score Breakdown

The score starts at **100** and deductions are made for:

| Signal | Max Deduction |
|---|---|
| High spam comment rate (>30%) | −25 |
| High comment repetition (bots) | −20 |
| Anomalous engagement rate | −15 |
| Inflated positive sentiment | −15 |
| High generic/short comments | −15 |
| Suspicious follower ratio | −10 |
| Negative community sentiment | −10 |
| Like count spike (Z > 3) | −10 |
| Emoji overload | −8 |
| Non-uniform comment distribution (χ²) | −8 |

### Risk Levels

| Score | Risk | Verdict |
|---|---|---|
| 75–100 | LOW | ✅ Likely Legitimate |
| 50–74 | MEDIUM | ⚠️ Suspicious |
| 0–49 | HIGH | 🚨 High Scam Risk |

---

## Output Files

After analysis, two files are saved to `OUTPUT_DIR`:

- `{username}_report.json` — full structured report
- `{username}_comments.csv` — all scraped comments with sentiment labels

---

## Notes on Login

- **Anonymous scraping** works for public profiles but is rate-limited
  and may fail on large profiles.
- **Logging in** with your own Instagram account increases reliability
  significantly.
- Instagram may temporarily block IPs that scrape aggressively.
  Use reasonable `MAX_POSTS` and `MAX_COMMENTS` values.

---

## Statistical Methods Used

1. **Z-score** — detects outlier posts with abnormally high likes
   (possible bought engagement)
2. **Chi-square test** — tests whether comment distribution across
   posts is uniform or artificially concentrated
3. **Engagement rate** — calculated as `(avg_likes + avg_comments) / followers × 100`.
   Industry normal: 1–5%. >10% or <0.1% is flagged.
4. **Follower/Following ratio** — extreme ratios (>100 or <0.01)
   indicate either bought followers or bot accounts.
