import base64
import html
import os
import random
from urllib.parse import urlparse

import feedparser
import joblib
import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import clean_text

# ================================================================ STYLE SETTINGS
# Change these colours to restyle the whole website
PRIMARY = "#14B8A6"
TEXT = "#E6EDF5"
MUTED = "#9AA7B8"
GREEN = "#4CD08A"
AMBER = "#F5B942"
RED = "#FF6B5E"

SITE_TITLE = "AI-Based Fake News & Misinformation Detector"
AUTHOR = "Developed by Sayanjit Dey"
SITE_TAGLINE = "Paste an article or a link. We check the writing style, the source, and whether trusted outlets report the same story."

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered",
                   initial_sidebar_state="expanded")

@st.cache_data
def background_image():
    """Use background.jpg/png from the project folder if present, else a generated newspaper-style picture."""
    for name in ("background.jpg", "background.jpeg", "background.png", "background.webp"):
        if os.path.exists(name):
            ext = name.rsplit(".", 1)[1].replace("jpg", "jpeg")
            with open(name, "rb") as f:
                return f"data:image/{ext};base64," + base64.b64encode(f.read()).decode()
    rnd = random.Random(7)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
             '<rect width="1600" height="900" fill="#0B111C"/>',
             '<rect x="40" y="24" width="1520" height="4" fill="#9FB4C8" opacity="0.14"/>']
    for col in range(8):
        x = 40 + col * 195
        parts.append(f'<rect x="{x}" y="50" width="170" height="26" fill="#9FB4C8" opacity="0.12"/>')
        y = 100
        while y < 870:
            w = rnd.choice([170, 150, 160, 120])
            parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="6" fill="#9FB4C8" opacity="0.08"/>')
            y += 14
            if rnd.random() < 0.12:
                y += 26
    parts.append('<g transform="rotate(-18 800 450)"><rect x="330" y="340" width="940" height="220" rx="18" fill="none" '
                 'stroke="#FF6B5E" stroke-width="12" opacity="0.30"/><text x="800" y="500" text-anchor="middle" '
                 'font-family="Impact, Arial Black, sans-serif" font-size="150" fill="#FF6B5E" opacity="0.30">FAKE NEWS</text></g>')
    parts.append('<g opacity="0.25" stroke="#2DD4BF" stroke-width="14" fill="none"><circle cx="1240" cy="240" r="95"/>'
                 '<line x1="1308" y1="308" x2="1390" y2="390" stroke-linecap="round"/></g>')
    parts.append('</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode("".join(parts).encode()).decode()


CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.stApp {background-image: linear-gradient(rgba(8,13,22,.80), rgba(8,13,22,.92)), url("%BG%"); background-size: cover; background-position: center; background-attachment: fixed;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: rgba(13,20,33,.94); border-right: 1px solid #22304A;}
.block-container {padding-top: 2rem; max-width: 820px;}
.hero {background: linear-gradient(135deg, rgba(18,35,64,.96), rgba(30,74,110,.92)); border: 1px solid #2C4A6E; border-radius: 16px; padding: 2rem 2rem 1.5rem; margin-bottom: 1.5rem;}
.hero h1 {color: #FFFFFF; font-size: 1.9rem; line-height: 1.25; margin: 0 0 .5rem 0; padding: 0;}
.byline {color: #9FB4C8; font-size: .9rem; margin: 0 0 .8rem 0;}
.hero p {color: #CFE8E4; margin: 0 0 1rem 0; font-size: 1rem;}
.pill {display: inline-block; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.26); color: #FFFFFF; padding: .25rem .8rem; border-radius: 999px; font-size: .82rem; margin: 0 .4rem .3rem 0;}
.verdict {border-radius: 14px; padding: 1.1rem 1.3rem; margin: .5rem 0 1.2rem 0; border-left: 8px solid;}
.verdict .label {font-size: 1.35rem; font-weight: 700; margin: 0;}
.verdict .desc {margin: .3rem 0 0 0; font-size: .97rem; color: %TEXT%;}
.v-green {background: rgba(76,208,138,.14); border-color: %GREEN%;} .v-green .label {color: %GREEN%;}
.v-amber {background: rgba(245,185,66,.14); border-color: %AMBER%;} .v-amber .label {color: %AMBER%;}
.v-red {background: rgba(255,107,94,.15); border-color: %RED%;} .v-red .label {color: %RED%;}
.v-blue {background: rgba(90,160,230,.15); border-color: #5AA0E6;} .v-blue .label {color: #7DB8F0;}
.card {background: rgba(20,31,48,.92); border: 1px solid #25344D; border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: .8rem; color: %TEXT%;}
.section-title {font-size: 1.1rem; font-weight: 700; color: %TEXT%; margin: 1.5rem 0 .5rem 0;}
.row {display: flex; justify-content: space-between; align-items: center; gap: 1rem;}
.bar {background: #25344D; border-radius: 999px; height: 12px; overflow: hidden; margin-top: .6rem;}
.bar > div {height: 100%; border-radius: 999px;}
.chip {display: inline-block; padding: .2rem .65rem; border-radius: 999px; font-size: .85rem; margin: 0 .3rem .35rem 0;}
.chip-fake {background: rgba(255,107,94,.16); color: %RED%;}
.chip-real {background: rgba(76,208,138,.16); color: %GREEN%;}
.chip-warn {background: rgba(245,185,66,.16); color: %AMBER%;}
.small-label {font-size: .8rem; font-weight: 600; color: %MUTED%; margin: .4rem 0 .3rem 0; text-transform: uppercase; letter-spacing: .04em;}
.tag {background: rgba(20,184,166,.18); color: #5EEAD4; border-radius: 6px; padding: .1rem .5rem; font-size: .78rem; font-weight: 600; margin-right: .5rem;}
.score {font-weight: 700; color: %TEXT%; white-space: nowrap; font-size: .9rem;}
.card a {color: #7FD6C8; text-decoration: none; font-weight: 600;}
.card a:hover {text-decoration: underline;}
.note {color: %MUTED%; font-size: .85rem; margin-top: 1.2rem;}
.stButton > button {border-radius: 10px; font-weight: 600; padding: .55rem 1.5rem;}
</style>
"""
CSS = CSS.replace("%BG%", background_image())
for key, val in {"%TEXT%": TEXT, "%MUTED%": MUTED, "%GREEN%": GREEN, "%AMBER%": AMBER, "%RED%": RED}.items():
    CSS = CSS.replace(key, val)
st.markdown(CSS, unsafe_allow_html=True)

# ================================================================ SETTINGS
TRUSTED_DOMAINS = [
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org",
    "theguardian.com", "nytimes.com", "washingtonpost.com", "aljazeera.com",
    "thehindu.com", "indianexpress.com", "ndtv.com", "hindustantimes.com",
    "timesofindia.indiatimes.com", "pib.gov.in",
]

RSS_FEEDS = {
    "BBC News": "http://feeds.bbci.co.uk/news/rss.xml",
    "BBC World": "http://feeds.bbci.co.uk/news/world/rss.xml",
    "BBC India": "http://feeds.bbci.co.uk/news/world/asia/india/rss.xml",
    "The Hindu (National)": "https://www.thehindu.com/news/national/feeder/default.rss",
    "The Hindu (World)": "https://www.thehindu.com/news/international/feeder/default.rss",
    "NDTV": "https://feeds.feedburner.com/ndtvnews-top-stories",
    "Indian Express": "https://indianexpress.com/section/india/feed/",
    "Times of India": "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
    "NPR": "https://feeds.npr.org/1001/rss.xml",
}

STRONG_MATCH = 0.30
WEAK_MATCH = 0.18
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

EXAMPLES = {
    "Sensational conspiracy": "BREAKING: You won't believe what the government is hiding from you! Insiders reveal a shocking secret plot that the mainstream media refuses to report. Share this before they delete it! Thousands are waking up to the truth while corrupt elites try to silence anyone who dares to speak out against this massive cover up.",
    "Forwarded scam message": "URGENT: The government has announced free laptops for all students who share this message with 10 friends. Click the link below and enter your details before midnight to claim yours. Forward this to every group now, offer ends tonight, don't miss this chance!",
    "Calm but invented story": "The central bank said on Tuesday that it would keep interest rates unchanged, citing stable inflation and steady economic growth. Officials told reporters that the decision was unanimous and that policymakers would review new data before their next meeting in December.",
}


# ================================================================ MODEL
@st.cache_resource
def load_artifacts():
    return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")


model, vectorizer = load_artifacts()
feature_names = np.array(vectorizer.get_feature_names_out())


# ================================================================ HELPERS
def get_domain(url):
    domain = urlparse(url).netloc.lower()
    return domain[4:] if domain.startswith("www.") else domain


def is_trusted(domain):
    return any(domain == d or domain.endswith("." + d) for d in TRUSTED_DOMAINS)


def fetch_article(url):
    response = requests.get(url, headers=HEADERS, timeout=10)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    body = " ".join(p for p in paragraphs if len(p.split()) > 5)
    return title, body


@st.cache_data(ttl=900, show_spinner=False)
def load_headlines():
    items, failed = [], []
    for source, feed_url in RSS_FEEDS.items():
        try:
            response = requests.get(feed_url, headers=HEADERS, timeout=8)
            response.raise_for_status()
            feed = feedparser.parse(response.content)
            if not feed.entries:
                failed.append(source)
                continue
            for entry in feed.entries[:40]:
                summary = BeautifulSoup(entry.get("summary", ""), "html.parser").get_text(" ", strip=True)
                items.append({"source": source, "title": entry.get("title", "").strip(),
                              "summary": summary, "link": entry.get("link", "")})
        except Exception:
            failed.append(source)
    return items, failed


def find_matches(text, items, top_n=3):
    if not items:
        return []
    query = " ".join(text.split()[:50])
    docs = [it["title"] + " " + it["summary"] for it in items]
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = tfidf.fit_transform(docs + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1])[0]
    best = np.argsort(scores)[::-1][:top_n]
    return [{**items[i], "score": float(scores[i])} for i in best if scores[i] >= WEAK_MATCH]


def html_out(markup):
    st.markdown(markup, unsafe_allow_html=True)


def verdict(kind, label, desc):
    html_out(f'<div class="verdict v-{kind}"><p class="label">{label}</p><p class="desc">{desc}</p></div>')


def section(title):
    html_out(f'<div class="section-title">{title}</div>')


def chips(words, cls):
    return "".join(f'<span class="chip {cls}">{html.escape(str(w))}</span>' for w in words)


def show_final(ml_label, strong, trusted):
    if strong:
        names = ", ".join(sorted({m["source"] for m in strong}))
        desc = f"Similar stories were found at {html.escape(names)}."
        if ml_label == "fake":
            desc += " The writing style looks sensational, so open those articles and check that the details match."
        verdict("green", "✅ Corroborated", desc)
    elif ml_label == "fake":
        verdict("red", "🚨 High risk", "Sensational writing style and no trusted outlet is reporting this story.")
    elif trusted:
        verdict("blue", "ℹ️ Trusted site, not in today's feeds",
                "Published on a trusted website, but not found in the current feeds (it may be older or local news).")
    else:
        verdict("amber", "⚠️ Unverified",
                "No trusted outlet in the feeds is reporting this yet. That does not prove it is fake. Check it manually.")


def run_all(text, domain=None):
    if len(text.split()) < 20:
        verdict("amber", "⚠️ Text too short", "Please provide at least 20 words for a reliable result.")
        return

    vec = vectorizer.transform([clean_text(text)])
    proba = model.predict_proba(vec)[0]
    fake_p = proba[1]
    ml_label = "fake" if fake_p >= 0.65 else ("real" if fake_p <= 0.35 else "uncertain")
    trusted = domain is not None and is_trusted(domain)

    with st.spinner("Checking trusted news feeds..."):
        items, failed = load_headlines()
    matches = find_matches(text, items)
    strong = [m for m in matches if m["score"] >= STRONG_MATCH]

    section("Final assessment")
    show_final(ml_label, strong, trusted)

    # ---- 1. writing style
    section("1 · Writing style (ML model)")
    color = {"fake": RED, "real": GREEN, "uncertain": AMBER}[ml_label]
    label = {"fake": "Likely FAKE style", "real": "Likely REAL style", "uncertain": "Uncertain"}[ml_label]
    row = vec.toarray()[0]
    nonzero = np.nonzero(row)[0]
    words_html = ""
    if len(nonzero) > 0:
        contrib = row * model.coef_[0]
        order = nonzero[np.argsort(contrib[nonzero])]
        words_html = (
            '<div class="small-label">Words pushing toward fake</div>' + chips(feature_names[order[::-1][:7]], "chip-fake")
            + '<div class="small-label">Words pushing toward real</div>' + chips(feature_names[order[:7]], "chip-real")
        )
    html_out(
        f'<div class="card"><div class="row"><b style="color:{color}">{label}</b>'
        f'<span>Fake probability: <b>{fake_p * 100:.1f}%</b></span></div>'
        f'<div class="bar"><div style="width:{fake_p * 100:.1f}%;background:{color}"></div></div>'
        f'{words_html}</div>'
    )

    # ---- 2. source
    section("2 · Source check")
    if domain is None:
        body = '<span style="color:#9AA7B8">Not available for pasted text. Use the Enter URL tab to check the website.</span>'
    elif trusted:
        body = f'<span class="chip chip-real">🏅 Trusted source</span> <b>{html.escape(domain)}</b>'
    else:
        body = f'<span class="chip chip-warn">Not on the trusted list</span> <b>{html.escape(domain)}</b>'
    html_out(f'<div class="card">{body}</div>')

    # ---- 3. cross-check
    section("3 · Cross-check with trusted outlets")
    if not items:
        verdict("amber", "Could not load news feeds", "Check your internet connection and try again.")
    else:
        html_out(f'<div style="color:#9AA7B8;font-size:.85rem;margin-bottom:.5rem">Compared with {len(items)} recent headlines from {len(RSS_FEEDS) - len(failed)} feeds.</div>')
        if matches:
            for m in matches:
                kind = "Same story" if m["score"] >= STRONG_MATCH else "Possibly related"
                link = html.escape(m["link"], quote=True)
                html_out(
                    f'<div class="card"><div class="row"><div><span class="tag">{html.escape(m["source"])}</span>'
                    f'<a href="{link}" target="_blank">{html.escape(m["title"])}</a></div>'
                    f'<div class="score">{kind} · {m["score"] * 100:.0f}%</div></div></div>'
                )
        else:
            html_out('<div class="card">No similar story found in the trusted feeds.</div>')
        if failed:
            html_out(f'<div style="color:#9AA7B8;font-size:.8rem">Feeds not loaded: {html.escape(", ".join(failed))}</div>')

    html_out('<div class="note">This tool gives hints, not proof. The ML model reads writing style, the cross-check matches topics '
             '(a similar topic does not guarantee the same claims), and RSS feeds only hold recent stories. Always read the original sources.</div>')


# ================================================================ SIDEBAR
with st.sidebar:
    st.markdown("### How it works")
    st.markdown(
        "**1. Writing style**  \nA machine learning model scores how much the text reads like fake news.\n\n"
        "**2. Source check**  \nThe website is compared with a list of trusted outlets.\n\n"
        "**3. Cross-check**  \nLive headlines from BBC, The Hindu, NDTV, NPR and others are searched for the same story."
    )
    with st.expander("Trusted sources list"):
        st.write(", ".join(TRUSTED_DOMAINS))
    st.caption("Decision aid only, not a fact-check.")

# ================================================================ MAIN PAGE
html_out(
    f'<div class="hero"><h1>📰 {SITE_TITLE}</h1><div class="byline">{AUTHOR}</div><p>{SITE_TAGLINE}</p>'
    '<span class="pill">Writing style</span><span class="pill">Source check</span><span class="pill">Cross-verification</span></div>'
)

if "news_text" not in st.session_state:
    st.session_state["news_text"] = ""


def load_example():
    choice = st.session_state["example"]
    if choice in EXAMPLES:
        st.session_state["news_text"] = EXAMPLES[choice]


mode = st.radio("Input type", ["Paste text", "Enter URL"], horizontal=True, label_visibility="collapsed")

if mode == "Paste text":
    st.selectbox("Try an example", ["Choose an example..."] + list(EXAMPLES), key="example", on_change=load_example)
    text = st.text_area("News text", height=220, key="news_text", placeholder="Paste the headline and article here...")
    if st.button("Check", type="primary"):
        run_all(text)
else:
    url = st.text_input("Article URL", placeholder="https://www.bbc.com/news/articles/...")
    if st.button("Fetch & Check", type="primary"):
        url = url.strip()
        if not url:
            verdict("amber", "⚠️ No link entered", "Please paste an article link.")
        else:
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            try:
                with st.spinner("Downloading article..."):
                    title, body = fetch_article(url)
            except requests.RequestException as e:
                verdict("red", "Could not download this page",
                        "The site may block automated access, need a login, or be offline. Try the Paste text option instead.")
                st.caption(f"Technical detail: {e}")
            else:
                with st.expander("Text extracted from the page"):
                    st.write(f"**{title}**")
                    st.write(body[:1500] + ("..." if len(body) > 1500 else ""))
                run_all(title + " " + body, domain=get_domain(url))