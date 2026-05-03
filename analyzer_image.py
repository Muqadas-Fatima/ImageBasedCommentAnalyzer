"""
Instagram Comment Image Analyzer
==================================
NO Instagram login / scraping needed.

How it works:
  1. You screenshot the comments section of any Instagram post/profile
  2. Drop the image(s) into the 'input_images/' folder
  3. Run this script
  4. OCR extracts the text, BERT analyzes sentiment,
     statistical engine produces a scam/trust score
  5. A full HTML report + CSV are saved to 'reports/'

Requirements:
  pip install -r requirements.txt
  Also install Tesseract OCR:
    Windows : https://github.com/UB-Mannheim/tesseract/wiki  (add to PATH)
    Mac     : brew install tesseract
    Linux   : sudo apt install tesseract-ocr
"""

import os
import sys
import re
import json
import time
import warnings
import glob
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from PIL import Image
import pytesseract
from transformers import pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────

INPUT_DIR   = "input_images"   # put your screenshots here
OUTPUT_DIR  = "reports"
PROFILE_NAME = "candycloset_pk"   # label for the report (no scraping done)

# If Tesseract is not in PATH on Windows, set the full path:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ─────────────────────────────────────────────────────────────────
# 1. OCR — Extract comments from screenshot images
# ─────────────────────────────────────────────────────────────────

class CommentOCR:
    """
    Extracts comment text from Instagram screenshot images using Tesseract OCR.
    Applies preprocessing to improve accuracy on typical Instagram UI screenshots.
    """

    SUPPORTED = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def __init__(self, input_dir: str = INPUT_DIR):
        self.input_dir = input_dir
        self._check_tesseract()

    def _check_tesseract(self):
        try:
            pytesseract.get_tesseract_version()
        except Exception:
            print("❌ Tesseract OCR not found!")
            print("   Windows : https://github.com/UB-Mannheim/tesseract/wiki")
            print("   Mac     : brew install tesseract")
            print("   Linux   : sudo apt install tesseract-ocr")
            print()
            print("   After installing, if it's still not found on Windows add:")
            print('   pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"')
            print("   at the top of this script (line ~40)")
            sys.exit(1)

    def _preprocess(self, img: Image.Image) -> Image.Image:
        """Upscale + convert to greyscale for better OCR accuracy."""
        # Upscale small images (Tesseract works better at higher DPI)
        w, h = img.size
        if w < 1000:
            scale = 2
            img = img.resize((w * scale, h * scale), Image.LANCZOS)
        # Convert to greyscale
        img = img.convert("L")
        return img

    def _parse_lines(self, raw_text: str) -> list[str]:
        """
        Turn raw OCR text into a list of candidate comment strings.
        Filters out UI chrome (like counts, timestamps, usernames).
        """
        lines = [l.strip() for l in raw_text.splitlines()]
        comments = []
        skip_patterns = [
            r"^\d+[,\d]*\s*(likes?|comments?|views?|shares?)?$",  # pure numbers
            r"^(reply|replies|more replies|view\s+\d+)$",
            r"^\d+[smhdw]$",           # timestamps like "2h" "5d"
            r"^@[\w.]+$",              # lone @username lines
            r"^[\W\s]{0,3}$",          # empty / punctuation-only
        ]
        skip_re = [re.compile(p, re.IGNORECASE) for p in skip_patterns]

        for line in lines:
            if len(line) < 4:
                continue
            if any(r.match(line) for r in skip_re):
                continue
            comments.append(line)

        return comments

    def extract_from_image(self, image_path: str) -> list[str]:
        """Run OCR on a single image and return cleaned comment lines."""
        img = Image.open(image_path)
        img = self._preprocess(img)

        # PSM 6 = assume a uniform block of text (good for comment sections)
        config = "--psm 6 --oem 3"
        raw = pytesseract.image_to_string(img, config=config, lang="eng")
        comments = self._parse_lines(raw)
        return comments

    def extract_all(self) -> pd.DataFrame:
        """Process every image in input_dir and return a unified DataFrame."""
        if not os.path.exists(self.input_dir):
            os.makedirs(self.input_dir)
            print(f"📁 Created '{self.input_dir}/' folder.")
            print(f"   Put your Instagram screenshot images there, then run again.\n")
            sys.exit(0)

        images = [
            f for f in glob.glob(os.path.join(self.input_dir, "*"))
            if Path(f).suffix.lower() in self.SUPPORTED
        ]

        if not images:
            print(f"❌ No images found in '{self.input_dir}/'")
            print(f"   Supported formats: {self.SUPPORTED}")
            print(f"   Screenshot the Instagram comments and drop the image there.\n")
            sys.exit(0)

        print(f"🖼️  Found {len(images)} image(s) in '{self.input_dir}/'")
        all_rows = []

        for img_path in images:
            print(f"   🔍 OCR → {os.path.basename(img_path)} ...", end=" ")
            try:
                comments = self.extract_from_image(img_path)
                print(f"{len(comments)} comments extracted")
                for c in comments:
                    all_rows.append({
                        "source_image": os.path.basename(img_path),
                        "comment_text": c,
                    })
            except Exception as e:
                print(f"❌ Error: {e}")

        df = pd.DataFrame(all_rows)
        print(f"\n✅ Total comments extracted: {len(df)}\n")
        return df


# ─────────────────────────────────────────────────────────────────
# 2. BERT Sentiment Analyzer
# ─────────────────────────────────────────────────────────────────

class SentimentAnalyzer:
    def __init__(self):
        print("🤖 Loading BERT sentiment model (first run downloads ~500 MB)...")
        self.model = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            truncation=True,
            max_length=128,
        )
        print("✅ Model ready.\n")

    def analyze(self, texts: list) -> pd.DataFrame:
        if not texts:
            return pd.DataFrame()

        label_map = {
            "positive": "POSITIVE", "neutral": "NEUTRAL", "negative": "NEGATIVE",
            "label_0": "NEGATIVE",  "label_1": "NEUTRAL",  "label_2": "POSITIVE",
        }
        results = []
        batch_size = 16

        for i in range(0, len(texts), batch_size):
            batch = [str(t)[:512] for t in texts[i:i+batch_size] if str(t).strip()]
            try:
                preds = self.model(batch)
                for text, pred in zip(batch, preds):
                    results.append({
                        "text":       text,
                        "sentiment":  label_map.get(pred["label"].lower(), pred["label"].upper()),
                        "confidence": round(pred["score"], 4),
                    })
            except Exception as e:
                print(f"  ⚠️  Batch error: {e}")

        return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────
# 3. Scam / Bot Detector
# ─────────────────────────────────────────────────────────────────

class ScamDetector:

    SPAM_PATTERNS = [
        r"follow\s*(me|back|for\s*follow)",
        r"check\s*(my|out\s*my)\s*(page|profile|link|bio)",
        r"dm\s*(me|for|us)",
        r"make\s*\$?\d+\s*(a\s*day|daily|weekly|per\s*(day|week|month))",
        r"bit\.ly|tinyurl|goo\.gl|t\.co|wa\.me",
        r"free\s*(followers|likes|money|gift|iphone|cash)",
        r"(click|visit|go\s*to)\s*(my|the|this)\s*(link|bio|profile)",
        r"i\s*(just\s*)?(earned|made|got)\s*\$",
        r"work\s*from\s*home",
        r"crypto|bitcoin|forex|investment\s*opportunity",
        r"only\s*\d+\s*spots?\s*(left|available|remaining)",
        r"limited\s*(time|offer)",
        r"(100|1000)%\s*(legit|real|genuine|authentic)",
        r"contact\s*(me|us)\s*(on|via|through)?\s*(whatsapp|telegram|watsapp)",
        r"withdraw(al)?\s*\$?\d+",
        r"passive\s*income",
        r"guaranteed\s*(profit|return|income)",
    ]

    def __init__(self):
        self.patterns = [re.compile(p, re.IGNORECASE) for p in self.SPAM_PATTERNS]

    def _is_spam(self, text: str) -> bool:
        return any(p.search(str(text)) for p in self.patterns)

    def _repetition_score(self, comments: list) -> float:
        if not comments: return 0.0
        counts = Counter(str(c).strip().lower() for c in comments)
        repeated = sum(v for v in counts.values() if v > 1)
        return round(repeated / len(comments), 4)

    def _emoji_overload(self, texts: list) -> float:
        ep = re.compile(
            "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]+", flags=re.UNICODE
        )
        if not texts: return 0.0
        counts = [len(ep.findall(str(t))) for t in texts]
        return round(min(np.mean(counts) / 5.0, 1.0), 4)

    def _generic_rate(self, texts: list) -> float:
        generic = {"nice","great","amazing","love this","beautiful","awesome",
                   "cool","wow","fire","love it","so good","perfect","superb",
                   "excellent","brilliant","fantastic","incredible","lovely"}
        if not texts: return 0.0
        n = sum(1 for t in texts if str(t).strip().lower() in generic or len(str(t).strip()) < 6)
        return round(n / len(texts), 4)

    def _randomness_score(self, texts: list) -> dict:
        """
        Statistical tests to detect non-human (bot) comment patterns.

        1. Shannon entropy of character n-grams — bots reuse phrases → low entropy
        2. Runs test on comment length sequence — random humans vary length naturally;
           bots produce suspiciously uniform or alternating lengths
        3. Z-score distribution of word counts
        """
        result = {}
        if len(texts) < 5:
            result["entropy_score"]     = None
            result["runs_test_pvalue"]  = None
            result["length_zscore_max"] = None
            result["randomness_verdict"] = "insufficient data"
            return result

        # 1. Character bigram entropy
        all_text = " ".join(str(t) for t in texts).lower()
        bigrams = [all_text[i:i+2] for i in range(len(all_text)-1)]
        freq = Counter(bigrams)
        total = sum(freq.values())
        probs = np.array([v/total for v in freq.values()])
        entropy = float(-np.sum(probs * np.log2(probs + 1e-9)))
        # Normalise: typical human text ~8-12 bits; bots ~3-6
        entropy_norm = round(min(entropy / 12.0, 1.0), 4)
        result["bigram_entropy"]  = round(entropy, 3)
        result["entropy_score"]   = entropy_norm

        # 2. Wald-Wolfowitz runs test on comment lengths (proxy for randomness)
        lengths = np.array([len(str(t)) for t in texts])
        median  = np.median(lengths)
        binary  = (lengths > median).astype(int)
        # Count runs
        runs = 1 + np.sum(binary[1:] != binary[:-1])
        n1, n2 = np.sum(binary), np.sum(1 - binary)
        if n1 > 0 and n2 > 0:
            mu  = (2 * n1 * n2) / (n1 + n2) + 1
            var = (2 * n1 * n2 * (2*n1*n2 - n1 - n2)) / ((n1+n2)**2 * (n1+n2-1))
            if var > 0:
                z = (runs - mu) / np.sqrt(var)
                p = float(2 * (1 - stats.norm.cdf(abs(z))))
                result["runs_test_z"]      = round(float(z), 3)
                result["runs_test_pvalue"] = round(p, 4)
                # Low p = length pattern is NOT random = suspicious
                result["runs_test_suspicious"] = p < 0.05
            else:
                result["runs_test_pvalue"] = None
                result["runs_test_suspicious"] = False
        else:
            result["runs_test_pvalue"] = None
            result["runs_test_suspicious"] = False

        # 3. Z-scores on word counts per comment
        word_counts = np.array([len(str(t).split()) for t in texts])
        if word_counts.std() > 0:
            zs = np.abs(stats.zscore(word_counts))
            result["length_zscore_max"] = round(float(zs.max()), 3)
            result["length_outliers"]   = int(np.sum(zs > 3))
        else:
            result["length_zscore_max"] = 0.0
            result["length_outliers"]   = 0

        # Overall randomness verdict
        flags = 0
        if entropy_norm < 0.5:                          flags += 1
        if result.get("runs_test_suspicious"):          flags += 1
        if result.get("length_zscore_max", 0) > 3:     flags += 1

        result["randomness_verdict"] = (
            "HIGH BOT PROBABILITY"   if flags >= 2 else
            "MODERATE SUSPICION"     if flags == 1 else
            "APPEARS HUMAN/NATURAL"
        )
        return result

    def analyze(self, df: pd.DataFrame) -> dict:
        texts = df["comment_text"].tolist() if not df.empty else []
        spam_flags = [self._is_spam(t) for t in texts]

        return {
            "total_comments":        len(texts),
            "spam_comment_rate":     round(sum(spam_flags)/len(texts), 4) if texts else 0.0,
            "spam_comments":         [t for t, f in zip(texts, spam_flags) if f],
            "repetition_rate":       self._repetition_score(texts),
            "emoji_overload_score":  self._emoji_overload(texts),
            "generic_comment_rate":  self._generic_rate(texts),
            **self._randomness_score(texts),
        }


# ─────────────────────────────────────────────────────────────────
# 4. Trust Score Engine
# ─────────────────────────────────────────────────────────────────

class TrustScoreEngine:
    def compute(self, sentiment_df: pd.DataFrame, scam: dict) -> dict:
        score   = 100.0
        reasons = []

        # Sentiment signals
        if not sentiment_df.empty:
            dist  = sentiment_df["sentiment"].value_counts(normalize=True)
            pos   = dist.get("POSITIVE", 0)
            neg   = dist.get("NEGATIVE", 0)
            conf  = sentiment_df["confidence"].mean()
            if pos > 0.85 and conf > 0.90:
                score -= 15
                reasons.append(f"⚠️  Unnaturally high positivity ({pos*100:.0f}%) — possible bot inflation")
            if neg > 0.5:
                score -= 12
                reasons.append(f"⚠️  High negative community sentiment ({neg*100:.0f}%)")

        # Spam patterns
        sr = scam.get("spam_comment_rate", 0)
        if sr > 0.3:
            score -= 25
            reasons.append(f"🚨 High spam rate: {sr*100:.1f}% of comments match scam patterns")
        elif sr > 0.1:
            score -= 12
            reasons.append(f"⚠️  Moderate spam: {sr*100:.1f}%")

        rr = scam.get("repetition_rate", 0)
        if rr > 0.4:
            score -= 20
            reasons.append(f"🚨 High repetition ({rr*100:.1f}%) — likely bot comments")
        elif rr > 0.2:
            score -= 8
            reasons.append(f"⚠️  Some repeated comments ({rr*100:.1f}%)")

        gr = scam.get("generic_comment_rate", 0)
        if gr > 0.5:
            score -= 12
            reasons.append(f"⚠️  {gr*100:.1f}% of comments are generic/one-word")

        if scam.get("emoji_overload_score", 0) > 0.6:
            score -= 6
            reasons.append("⚠️  Excessive emoji usage (bot signal)")

        # Statistical randomness
        verdict = scam.get("randomness_verdict", "")
        if "HIGH BOT" in verdict:
            score -= 20
            reasons.append(f"🚨 Statistical analysis: {verdict}")
            ent = scam.get("bigram_entropy")
            if ent:
                reasons.append(f"   (Bigram entropy {ent:.2f} bits — low diversity indicates copy-paste bots)")
        elif "MODERATE" in verdict:
            score -= 8
            reasons.append(f"⚠️  Statistical analysis: {verdict}")

        if scam.get("runs_test_suspicious"):
            p = scam.get("runs_test_pvalue", 1)
            score -= 8
            reasons.append(f"⚠️  Comment length pattern non-random (Runs test p={p:.4f})")

        score = max(0, min(100, score))

        if score >= 75:   risk, verdict_str = "LOW",    "✅ LIKELY LEGITIMATE"
        elif score >= 50: risk, verdict_str = "MEDIUM", "⚠️  SUSPICIOUS — PROCEED WITH CAUTION"
        else:             risk, verdict_str = "HIGH",   "🚨 HIGH SCAM RISK — DO NOT TRUST"

        return {
            "trust_score": round(score, 1),
            "risk_level":  risk,
            "verdict":     verdict_str,
            "reasons":     reasons or ["No suspicious signals detected."],
        }


# ─────────────────────────────────────────────────────────────────
# 5. HTML Report Generator
# ─────────────────────────────────────────────────────────────────

def generate_html_report(profile_name, sentiment_df, scam, trust, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Sentiment bar data
    if not sentiment_df.empty:
        counts = sentiment_df["sentiment"].value_counts()
        total  = len(sentiment_df)
        pos_pct = round(counts.get("POSITIVE", 0) / total * 100, 1)
        neu_pct = round(counts.get("NEUTRAL",  0) / total * 100, 1)
        neg_pct = round(counts.get("NEGATIVE", 0) / total * 100, 1)
        sample_pos = sentiment_df[sentiment_df.sentiment=="POSITIVE"]["text"].head(4).tolist()
        sample_neg = sentiment_df[sentiment_df.sentiment=="NEGATIVE"]["text"].head(4).tolist()
    else:
        pos_pct = neu_pct = neg_pct = 0
        sample_pos = sample_neg = []

    score      = trust["trust_score"]
    risk       = trust["risk_level"]
    verdict    = trust["verdict"]
    score_color = "#22c55e" if risk=="LOW" else "#f59e0b" if risk=="MEDIUM" else "#ef4444"
    reasons_html = "".join(f"<li>{r}</li>" for r in trust["reasons"])
    spam_html    = "".join(
        f'<div class="spam-item">"{c}"</div>'
        for c in scam.get("spam_comments", [])[:6]
    ) or "<p style='color:#888'>None detected</p>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Analysis: @{profile_name}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;800&display=swap');
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  :root {{
    --bg: #0a0a0f; --surface: #13131a; --border: #222230;
    --text: #e8e8f0; --muted: #7070a0;
    --green: #22c55e; --yellow: #f59e0b; --red: #ef4444; --blue: #60a5fa;
    --accent: {score_color};
  }}
  body {{ background: var(--bg); color: var(--text); font-family: 'DM Sans', sans-serif;
          min-height: 100vh; padding: 2rem; }}
  h1, h2, h3 {{ font-family: 'Space Mono', monospace; }}

  .header {{ text-align: center; margin-bottom: 3rem; }}
  .header h1 {{ font-size: clamp(1.4rem,4vw,2.2rem); color: var(--text);
                letter-spacing: -1px; }}
  .header .profile {{ color: var(--blue); font-size: 1.1rem; margin-top:.4rem; }}
  .header .subtitle {{ color: var(--muted); font-size:.85rem; margin-top:.3rem; }}

  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px,1fr));
           gap: 1.2rem; max-width: 1100px; margin: 0 auto 2rem; }}

  .card {{ background: var(--surface); border: 1px solid var(--border);
           border-radius: 12px; padding: 1.5rem; }}
  .card h3 {{ font-size: .75rem; text-transform: uppercase; letter-spacing: 2px;
              color: var(--muted); margin-bottom: 1rem; }}

  /* Trust score */
  .trust-card {{ border-color: var(--accent); grid-column: span 2; }}
  @media(max-width:640px){{ .trust-card{{ grid-column: span 1; }} }}
  .score-row {{ display: flex; align-items: center; gap: 2rem; }}
  .score-num {{ font-family: 'Space Mono', monospace; font-size: 4.5rem;
                color: var(--accent); line-height: 1; }}
  .score-meta .verdict {{ font-size: 1.1rem; font-weight: 700; color: var(--accent); }}
  .score-meta .risk-badge {{
    display: inline-block; margin-top:.5rem;
    padding: .25rem .75rem; border-radius: 99px; font-size: .75rem; font-weight: 700;
    background: var(--accent); color: #000; letter-spacing: 1px;
  }}

  /* Sentiment bars */
  .bar-row {{ margin-bottom: .8rem; }}
  .bar-label {{ display: flex; justify-content: space-between;
                font-size: .82rem; margin-bottom: .3rem; }}
  .bar-bg {{ background: var(--border); border-radius: 99px; height: 8px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; transition: width .6s ease; }}
  .bar-pos {{ background: var(--green); }}
  .bar-neu {{ background: var(--blue); }}
  .bar-neg {{ background: var(--red); }}

  /* Stats grid */
  .stat-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: .8rem; }}
  .stat-item {{ background: var(--bg); border-radius: 8px; padding: .8rem; }}
  .stat-item .val {{ font-family: 'Space Mono', monospace; font-size: 1.3rem;
                     color: var(--text); }}
  .stat-item .lbl {{ font-size: .7rem; color: var(--muted); margin-top:.2rem; }}

  /* Signals */
  .signals ul {{ list-style: none; display: flex; flex-direction: column; gap: .6rem; }}
  .signals li {{ font-size: .88rem; padding: .6rem .9rem;
                 background: var(--bg); border-radius: 8px;
                 border-left: 3px solid var(--yellow); line-height: 1.4; }}
  .signals li:has(🚨) {{ border-color: var(--red); }}
  .signals li:has(✅) {{ border-color: var(--green); }}

  /* Spam examples */
  .spam-item {{ font-size: .82rem; color: var(--red); padding: .5rem .8rem;
                background: var(--bg); border-radius: 6px; margin-bottom: .5rem;
                font-style: italic; }}

  /* Comment samples */
  .comment-list {{ display: flex; flex-direction: column; gap: .5rem; }}
  .comment-bubble {{ padding: .6rem .9rem; border-radius: 8px; font-size: .83rem;
                     line-height: 1.5; }}
  .comment-bubble.pos {{ background: rgba(34,197,94,.12); border-left: 3px solid var(--green); }}
  .comment-bubble.neg {{ background: rgba(239,68,68,.12); border-left: 3px solid var(--red); }}

  .footer {{ text-align: center; color: var(--muted); font-size: .75rem; margin-top: 3rem; }}
</style>
</head>
<body>

<div class="header">
  <h1>INSTAGRAM COMMENT ANALYZER</h1>
  <div class="profile">@{profile_name}</div>
  <div class="subtitle">Image-based OCR analysis · No Instagram login required</div>
</div>

<div class="grid">

  <!-- Trust Score -->
  <div class="card trust-card">
    <h3>Overall Trust Score</h3>
    <div class="score-row">
      <div class="score-num">{score}</div>
      <div class="score-meta">
        <div class="verdict">{verdict}</div>
        <div class="risk-badge">RISK: {risk}</div>
        <div style="margin-top:.8rem;font-size:.82rem;color:var(--muted);">
          {scam.get('total_comments',0)} comments analyzed · {scam.get('spam_comment_rate',0)*100:.1f}% spam rate
        </div>
      </div>
    </div>
  </div>

  <!-- Sentiment -->
  <div class="card">
    <h3>Sentiment Distribution</h3>
    <div class="bar-row">
      <div class="bar-label"><span>✅ Positive</span><span>{pos_pct}%</span></div>
      <div class="bar-bg"><div class="bar-fill bar-pos" style="width:{pos_pct}%"></div></div>
    </div>
    <div class="bar-row">
      <div class="bar-label"><span>➡️ Neutral</span><span>{neu_pct}%</span></div>
      <div class="bar-bg"><div class="bar-fill bar-neu" style="width:{neu_pct}%"></div></div>
    </div>
    <div class="bar-row">
      <div class="bar-label"><span>❌ Negative</span><span>{neg_pct}%</span></div>
      <div class="bar-bg"><div class="bar-fill bar-neg" style="width:{neg_pct}%"></div></div>
    </div>
  </div>

  <!-- Stats -->
  <div class="card">
    <h3>Statistical Signals</h3>
    <div class="stat-grid">
      <div class="stat-item">
        <div class="val">{scam.get('repetition_rate',0)*100:.1f}%</div>
        <div class="lbl">Repeated comments</div>
      </div>
      <div class="stat-item">
        <div class="val">{scam.get('generic_comment_rate',0)*100:.1f}%</div>
        <div class="lbl">Generic/short</div>
      </div>
      <div class="stat-item">
        <div class="val">{scam.get('bigram_entropy','N/A') if scam.get('bigram_entropy') else 'N/A'}</div>
        <div class="lbl">Bigram entropy (bits)</div>
      </div>
      <div class="stat-item">
        <div class="val">{scam.get('randomness_verdict','—').split()[0]}</div>
        <div class="lbl">Bot probability</div>
      </div>
    </div>
  </div>

  <!-- Signals -->
  <div class="card signals" style="grid-column: span 2">
    <h3>Detected Signals</h3>
    <ul>{reasons_html}</ul>
  </div>

  <!-- Spam examples -->
  <div class="card">
    <h3>Flagged Spam Comments (sample)</h3>
    {spam_html}
  </div>

  <!-- Positive samples -->
  <div class="card">
    <h3>Sample Positive Comments</h3>
    <div class="comment-list">
      {"".join(f'<div class="comment-bubble pos">{c}</div>' for c in sample_pos) or "<p style='color:var(--muted)'>None found</p>"}
    </div>
  </div>

  <!-- Negative samples -->
  <div class="card">
    <h3>Sample Negative Comments</h3>
    <div class="comment-list">
      {"".join(f'<div class="comment-bubble neg">{c}</div>' for c in sample_neg) or "<p style='color:var(--muted)'>None found</p>"}
    </div>
  </div>

</div>

<div class="footer">Generated by Instagram Comment Image Analyzer · No Instagram login used</div>
</body></html>"""

    path = os.path.join(output_dir, f"{profile_name}_report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


# ─────────────────────────────────────────────────────────────────
# 6. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────

def run(profile_name=PROFILE_NAME, input_dir=INPUT_DIR, output_dir=OUTPUT_DIR):
    print("=" * 60)
    print("  INSTAGRAM COMMENT IMAGE ANALYZER")
    print("  (No login · No scraping · OCR-based)")
    print("=" * 60 + "\n")

    # Step 1 – OCR
    ocr = CommentOCR(input_dir)
    df  = ocr.extract_all()

    # Step 2 – Sentiment
    analyzer     = SentimentAnalyzer()
    sentiment_df = analyzer.analyze(df["comment_text"].tolist())

    # Step 3 – Scam detection
    detector = ScamDetector()
    scam     = detector.analyze(df)

    # Step 4 – Trust score
    engine = TrustScoreEngine()
    trust  = engine.compute(sentiment_df, scam)

    # Step 5 – Save outputs
    os.makedirs(output_dir, exist_ok=True)

    csv_path  = os.path.join(output_dir, f"{profile_name}_comments.csv")
    json_path = os.path.join(output_dir, f"{profile_name}_stats.json")
    html_path = generate_html_report(profile_name, sentiment_df, scam, trust, output_dir)

    if not sentiment_df.empty:
        merged = df.copy()
        merged["sentiment"]  = sentiment_df["sentiment"].values[:len(df)]
        merged["confidence"] = sentiment_df["confidence"].values[:len(df)]
        merged.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"trust": trust, "scam_stats": {k:v for k,v in scam.items() if k!="spam_comments"}}, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"  🎯 Trust Score : {trust['trust_score']} / 100")
    print(f"  ⚠️  Risk Level  : {trust['risk_level']}")
    print(f"  📋 Verdict     : {trust['verdict']}")
    if not sentiment_df.empty:
        dist = sentiment_df["sentiment"].value_counts()
        tot  = len(sentiment_df)
        print(f"\n  💬 Sentiment ({tot} comments):")
        for lbl, cnt in dist.items():
            print(f"     {lbl:10s} {cnt:4d}  ({cnt/tot*100:.1f}%)")
    print(f"\n  📌 Signals:")
    for r in trust["reasons"]:
        print(f"     {r}")
    print(f"\n  📁 HTML Report : {html_path}")
    print(f"  📁 Comments CSV: {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    run()
