"""Verify -> Trace -> Size. Run: streamlit run app.py  (educational tool, not investment advice)"""
import os, re, glob, subprocess, tempfile, urllib.parse
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd, requests, streamlit as st
import networkx as nx, plotly.graph_objects as go

# Links from the team's FCM report (shares of supplier revenue from Maruti, FY25-26)
LINKS = pd.DataFrame([
    ["Jay Bharat Maruti", "Maruti Suzuki", 0.81, 0.0, "Disclosed"],
    ["Subros", "Maruti Suzuki", 0.80, 0.0, "Estimated"],
    ["Bharat Seats", "Maruti Suzuki", 0.64, 0.0, "Disclosed"],
], columns=["company", "depends_on", "dependence", "cash_absorbs", "status"])
TICKERS = {"Maruti Suzuki": "MARUTI.NS", "Jay Bharat Maruti": "JAYBARMARU.NS",
           "Subros": "SUBROS.NS", "Bharat Seats": "BHARATSE.NS"}
FLAGS = {"Promises a return": r"guarante|assured|sure[- ]?shot|100 ?%|risk[- ]?free|no loss",
         "Pushes urgency": r"hurry|last chance|buy now|today only|before it",
         "Claims secret knowledge": r"insider|operator|secret|confirmed news",
         "Big price promise": r"double|triple|multibagger|\d+ ?x\b|rocket",
         "Moves you to a private group": r"telegram|whatsapp|dm me|join (my|our)"}

# ---------- Stage 1: extraction ----------
def ocr(path):
    import pytesseract
    from PIL import Image
    return pytesseract.image_to_string(Image.open(path))

@st.cache_resource
def whisper_model():
    from faster_whisper import WhisperModel
    return WhisperModel("base", compute_type="int8")

def transcribe(path):
    segments, _ = whisper_model().transcribe(path)
    return " ".join(s.text for s in segments)

def extract(upload):
    ext = os.path.splitext(upload.name)[1].lower()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "in" + ext)
        with open(p, "wb") as f:
            f.write(upload.getvalue())
        if ext in (".png", ".jpg", ".jpeg", ".webp"):
            return ocr(p)
        if ext == ".pdf":
            import pdfplumber
            with pdfplumber.open(p) as pdf:
                out = []
                for page in pdf.pages:
                    text = page.extract_text()
                    if not text:  # scanned page: OCR it
                        import pytesseract
                        text = pytesseract.image_to_string(page.to_image(resolution=200).original)
                    out.append(text)
                return "\n".join(out)
        if ext == ".docx":
            import docx
            doc = docx.Document(p)
            cells = [c.text for t in doc.tables for r in t.rows for c in r.cells]
            return "\n".join([x.text for x in doc.paragraphs] + cells)
        if ext in (".mp3", ".wav", ".m4a", ".ogg"):
            return transcribe(p)
        # video: on-screen text (one frame every 5 s) plus speech
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-vf", "fps=1/5", os.path.join(d, "f%04d.png")], check=True)
        screen = "\n".join(dict.fromkeys(ocr(f) for f in sorted(glob.glob(os.path.join(d, "f*.png")))))
        try:
            speech = transcribe(p)
        except Exception as e:
            speech = f"[speech not transcribed: {e}]"
        return screen + "\n" + speech

# ---------- live data ----------
@st.cache_data(ttl=60, show_spinner=False)
def prices(ticker):
    import yfinance as yf
    return yf.Ticker(ticker).history(period="5y")["Close"].dropna()

@st.cache_data(ttl=300, show_spinner=False)
def news(query):
    url = "https://news.google.com/rss/search?hl=en-IN&gl=IN&ceid=IN:en&q=" + urllib.parse.quote(query)
    root = ET.fromstring(requests.get(url, timeout=10).content)
    return [(i.findtext("title"), i.findtext("link"), i.findtext("pubDate")) for i in root.findall(".//item")[:8]]

# ---------- Stage 2: contagion ----------
def propagate(links, source, shock):
    """stress = partner stress x dependence x (1 - cash absorption), iterated through the network"""
    stress = {n: 0.0 for n in set(links.company) | set(links.depends_on)}
    stress[source] = shock
    for _ in range(len(stress)):
        new = {n: 0.0 for n in stress}
        for r in links.itertuples():
            new[r.company] += stress[r.depends_on] * r.dependence * (1 - r.cash_absorbs)
        stress = {n: shock if n == source else min(1.0, v) for n, v in new.items()}
    return stress

def simulate(links, source, shock, runs=500):
    """Monte Carlo: Estimated/Unknown links are less certain, so vary them more"""
    rng = np.random.default_rng(1)
    spread = links.status.map({"Disclosed": 0.02, "Estimated": 0.08}).fillna(0.2).to_numpy()
    out = []
    for _ in range(runs):
        dep = np.clip(links.dependence + rng.normal(0, spread), 0, 1)
        out.append(propagate(links.assign(dependence=dep), source, shock))
    return pd.DataFrame(out)

def graph(links, stress):
    g = nx.DiGraph([(r.depends_on, r.company) for r in links.itertuples()])
    pos = nx.spring_layout(g, seed=4)
    fig = go.Figure()
    for a, b in g.edges():
        fig.add_annotation(x=pos[b][0], y=pos[b][1], ax=pos[a][0], ay=pos[a][1], xref="x", yref="y",
                           axref="x", ayref="y", text="", arrowhead=3, standoff=22, arrowcolor="#8894a8")
    nodes = list(g.nodes)
    fig.add_scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                    text=[f"{n}<br>{stress[n]:.0%}" for n in nodes], textposition="bottom center",
                    marker=dict(size=38, color=[stress[n] for n in nodes], cmin=0, cmax=0.5,
                                colorscale=[[0, "#2a9d8f"], [0.5, "#e9c46a"], [1, "#c1121f"]]))
    fig.update_layout(height=460, showlegend=False, xaxis=dict(visible=False, range=[-1.4, 1.4]),
                      yaxis=dict(visible=False, range=[-1.5, 1.3]), margin=dict(l=0, r=0, t=0, b=0))
    return fig

# ---------- Stage 3: history and Kelly ----------
def base_rate(close, gain, loss, days):
    """How often did the target come before the stop in past windows of this length?"""
    v, wins = close.to_numpy(), []
    for i in range(len(v) - days):
        path = v[i + 1:i + days + 1] / v[i] - 1
        up, down = np.flatnonzero(path >= gain), np.flatnonzero(path <= -loss)
        wins.append(up.size > 0 and (down.size == 0 or up[0] < down[0]))
    return float(np.mean(wins)) if wins else None

def kelly(p, gain, loss):
    b = gain / loss
    f = (p * b - (1 - p)) / b        # share of capital to put at risk
    return max(0.0, f), max(0.0, f / loss)  # position size if the stop limits the loss

# ---------- screen ----------
st.set_page_config("Verify, Trace, Size", layout="wide")
st.title("Verify, trace, size")
st.caption("An educational calculator, not a buy or sell recommendation.")
company = st.sidebar.selectbox("Company", list(TICKERS))
ticker = st.sidebar.text_input("NSE ticker", TICKERS[company])

@st.fragment(run_every="60s")
def quote():
    try:
        c = prices(ticker)
        st.metric(ticker, f"₹{c.iloc[-1]:,.2f}", f"{c.iloc[-1] / c.iloc[-2] - 1:+.2%}")
        st.caption(f"Yahoo Finance, may be delayed. Last bar {c.index[-1]:%d %b %Y}")
    except Exception as e:
        st.warning(f"No price data: {e}")
with st.sidebar:
    quote()

t1, t2, t3 = st.tabs(["1. Verify the claim", "2. Trace contagion", "3. Size the position"])

with t1:
    up = st.file_uploader("Screenshot, report, audio or video",
                          type="png jpg jpeg webp pdf docx mp3 wav m4a ogg mp4 mov mkv".split())
    if up and st.session_state.get("file") != up.file_id:
        try:
            with st.spinner("Reading the file"):
                st.session_state.claim = extract(up)
            st.session_state.file = up.file_id
        except Exception as e:
            st.error(f"Could not read this file: {e}")
    claim = st.text_area("Claim text (check and correct what was read)", key="claim", height=160)
    hits = [k for k, rx in FLAGS.items() if re.search(rx, claim, re.I)]
    if claim:
        if hits:
            st.error("Warning signs: " + ", ".join(hits))
        else:
            st.info("No warning phrases found. That does not make it true.")
        nums = re.findall(r"(?:₹|Rs\.?|target)\s*[\d,]+|\d+(?:\.\d+)?\s*%", claim, re.I)
        if nums:
            st.write("Figures to check:", ", ".join(nums))
    st.markdown(f"Check against [NSE filings](https://www.nseindia.com/companies-listing/corporate-filings-announcements), "
                "[BSE announcements](https://www.bseindia.com/corporates/ann.html) and "
                "[SEBI's registered intermediaries](https://www.sebi.gov.in/sebiweb/other/OtherAction.do?doRecognised=yes).")
    checked = st.checkbox("I found this claim supported by an official filing")
    try:
        st.subheader(f"Latest news on {company}")
        for title, link, date in news(f"{company} share"):
            st.markdown(f"- [{title}]({link}) ({date[:16]})")
    except Exception as e:
        st.warning(f"News unavailable: {e}")

with t2:
    links = st.data_editor(LINKS, num_rows="dynamic", key="links").dropna()
    names = sorted(set(links.company) | set(links.depends_on))
    if not names:
        st.info("Add at least one link to run the simulation.")
        st.stop()
    source = st.selectbox("Shock starts at", names, index=names.index("Maruti Suzuki") if "Maruti Suzuki" in names else 0)
    shock = st.slider("Size of shock (%)", 0, 100, 20) / 100
    stress = propagate(links, source, shock)
    st.plotly_chart(graph(links, stress))
    sim = simulate(links, source, shock)
    st.dataframe(pd.DataFrame({"stress %": pd.Series(stress), "low (5th) %": sim.quantile(0.05),
                               "high (95th) %": sim.quantile(0.95)}).mul(100).round(1))

with t3:
    a, b_, c_ = st.columns(3)
    gain = a.number_input("Target gain (%)", 1, 500, 20) / 100
    loss = b_.number_input("Stop loss (%)", 1, 100, 10) / 100
    days = c_.number_input("Holding period (trading days)", 5, 750, 120)
    try:
        hist = base_rate(prices(ticker), gain, loss, int(days))
    except Exception:
        hist = None
    if hist is None:
        st.warning("Not enough price history. Enter your own probability.")
    else:
        st.write(f"In past windows, the target came before the stop **{hist:.0%}** of the time.")
    p = st.slider("Win probability before contagion (%)", 0, 100, int(round((hist if hist is not None else 0.5) * 100))) / 100
    hit = stress.get(company, 0.0)
    p_adj = p * (1 - hit)
    fraction = st.select_slider("Kelly fraction", [0.25, 0.5, 1.0], 0.5)
    cap = st.slider("Most you would put in one stock (%)", 1, 100, 10) / 100
    risk, position = kelly(p_adj, gain, loss)
    size = min(cap, position * fraction)
    blocked = "Promises a return" in hits or (bool(claim) and not checked)
    if blocked:
        size = 0.0
        st.error("0%: the claim promises a return or is not yet supported by a filing.")
    m = st.columns(3)
    m[0].metric("Adjusted win probability", f"{p_adj:.0%}", f"-{p - p_adj:.0%} contagion", delta_color="inverse")
    m[1].metric("Full Kelly, capital at risk", f"{risk:.1%}")
    m[2].metric("Position size after limits", f"{size:.1%}")
    st.caption("Assumptions: p is reduced in proportion to stress; past frequency is not a forecast; "
               "overlapping windows overstate confidence; price gaps can jump past a stop.")
