"""
app/theme.py: look and feel of the dashboard.

Idea: the pitch is the picture. A calm page in the colours of a cricket ground (turf green for
controls, the ball's red only for the bounce, the length-zone colours only for lengths), big
scoreboard-style numbers, and graphics drawn as SVG so they are sharp and follow light/dark mode.

Light (default)                         Dark
  page     #F3F5F2                        #0E1311
  surface  #FFFFFF  cards, list           #161C19
  raised   #EEF2EE  inputs, hover         #1E2622
  line     #DFE5E0                        #29322D
  ink      #121A16  text                  #E9EEEA
  muted    #5E6A63                        #98A49D
  turf     #1E5E44  buttons, selection    #6CC79A
  red      #C23B2E  the bounce only       #EF5A4C
  yellow   #F2C14E  small highlights (brand bar, focus ring)
Type: Barlow (text), Barlow Semi Condensed (headings), Barlow Condensed (numbers).
"""

from html import escape

PALETTES = {
    "light": dict(page="#F3F5F2", surface="#FFFFFF", raised="#EEF2EE", line="#DFE5E0", ink="#121A16",
                  muted="#5E6A63", turf="#1E5E44", on_turf="#FFFFFF", red="#C23B2E", sel="#E6F0E9",
                  grass="#D5E5CB", clay="#EADFC2", crease="#FFFFFF", halo="#FFFFFF",
                  shadow="0 1px 2px rgba(18,26,22,.05), 0 6px 20px rgba(18,26,22,.05)", band=0.30),
    "dark": dict(page="#0E1311", surface="#161C19", raised="#1E2622", line="#29322D", ink="#E9EEEA",
                 muted="#98A49D", turf="#6CC79A", on_turf="#0E1311", red="#EF5A4C", sel="#1F2B25",
                 grass="#1D3226", clay="#3B3527", crease="#D9DED9", halo="#F1F4F1",
                 shadow="0 1px 0 rgba(255,255,255,.03)", band=0.42),
}
YELLOW = "#F2C14E"
SCREEN, SCREEN_INK, SCREEN_MUTED = "#0B0F0D", "#F1F4F1", "#9DA8A2"

# Length-zone colours (fills): bounce.ZONE_HEX. Text in a zone colour on the page uses these.
ZONE_TEXT = {
    "dark": {"yorker": "#E58DA3", "full": "#EBA955", "good length": "#6CC48C", "short": "#86AAEA"},
    "light": None,
}

# older code imported these names
GREEN, INK, MUTED, RED, CHALK, CLAY, SURFACE = "#1E5E44", "#121A16", "#5E6A63", "#C23B2E", "#F3F5F2", "#EADFC2", "#FFFFFF"


def chart_colours(mode: str) -> dict:
    """Matplotlib colours for the charts still drawn by bounce.py / accuracy_study.py."""
    p = PALETTES[mode]
    pre = "#7FB2E8" if mode == "dark" else "#2F64B3"
    return dict(C_SURFACE=p["surface"], C_TEXT=p["ink"], C_MUTED=p["muted"], C_GRID=p["line"],
                C_SPINE=p["line"], C_HOLLOW=p["muted"], C_PRE=pre, C_POST=p["red"], ZONE_TEXT=ZONE_TEXT[mode])


def css(mode: str = "light") -> str:
    p = PALETTES[mode]
    v = (f"--page:{p['page']};--surface:{p['surface']};--raised:{p['raised']};--line:{p['line']};"
         f"--ink:{p['ink']};--muted:{p['muted']};--turf:{p['turf']};--on-turf:{p['on_turf']};"
         f"--red:{p['red']};--sel:{p['sel']};--shadow:{p['shadow']};--yellow:{YELLOW};"
         f"--screen:{SCREEN};--screen-ink:{SCREEN_INK};--screen-muted:{SCREEN_MUTED};")
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&family=Barlow+Semi+Condensed:wght@500;600;700&display=swap');
:root {{ {v} color-scheme: {mode}; }}

html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, select {{
  font-family: 'Barlow', system-ui, sans-serif; }}
.stApp {{ background: var(--page); color: var(--ink); }}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp summary, .stApp h1, .stApp h2, .stApp h3 {{ color: var(--ink); }}
h1, h2, h3, h4 {{ font-family: 'Barlow Semi Condensed', 'Arial Narrow', sans-serif !important;
  font-weight: 600 !important; letter-spacing: 0; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{
  display: none !important; }}
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stToolbarActions"],
[data-testid="stDecoration"] {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; height: 2.4rem; pointer-events: none; }}
[data-testid="stToolbar"] {{ pointer-events: none; }}
[data-testid="stStatusWidget"], [data-testid="stStatusWidget"] * {{ pointer-events: auto; color: var(--muted) !important; }}
.block-container {{ padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1440px; }}
:focus-visible {{ outline: 2px solid var(--yellow) !important; outline-offset: 2px; }}

/* ---- header: brand on the left, settings on the right, nothing boxed */
.st-key-topbar {{ padding: 0 0 0.9rem; margin-bottom: 1.1rem; border-bottom: 1px solid var(--line); }}
.brand {{ display: flex; align-items: center; gap: 0.75rem; }}
.brand svg {{ flex: none; }}
.brand .name {{ font-family: 'Barlow Semi Condensed', sans-serif; font-weight: 700; font-size: 1.45rem;
  line-height: 1.05; color: var(--ink); white-space: nowrap; }}
.brand .tag {{ font-size: 0.88rem; color: var(--muted); line-height: 1.3; margin-top: 0.1rem; }}
.brand .tag b {{ color: var(--ink); font-weight: 600; }}

/* ---- inputs follow the mode (react-aria and baseweb, depending on the widget) */
.react-aria-ComboBox > div[role="group"], [data-baseweb="select"] > div, [data-baseweb="input"],
[data-baseweb="input"] > div, [data-testid="stNumberInputContainer"], .stNumberInput input, .stTextInput input {{
  background: var(--surface) !important; border-color: var(--line) !important; color: var(--ink) !important;
  border-radius: 10px !important; }}
.react-aria-ComboBox input, [data-baseweb="select"] * {{ color: var(--ink) !important; background: transparent !important; }}
.react-aria-ComboBox button, [data-baseweb="select"] svg {{ color: var(--muted) !important; fill: var(--muted) !important;
  background: transparent !important; }}
.react-aria-ComboBox > div[role="group"][data-disabled] input {{ color: var(--muted) !important; }}
[role="listbox"], .react-aria-Popover, [data-baseweb="popover"] ul, [data-baseweb="menu"] {{
  background: var(--surface) !important; border-color: var(--line) !important; border-radius: 10px !important; }}
[role="option"], [data-baseweb="popover"] li {{ color: var(--ink) !important; background: transparent; }}
[role="option"] * {{ color: var(--ink) !important; }}
[role="option"][data-focused], [role="option"]:hover, [role="option"][data-selected="true"],
[data-baseweb="popover"] li:hover {{ background: var(--sel) !important; }}
[data-testid="stPopoverBody"] {{ background: var(--surface) !important; border: 1px solid var(--line) !important;
  border-radius: 14px !important; box-shadow: 0 12px 40px rgba(0,0,0,.18) !important; min-width: 340px; }}
[data-testid="stNumberInput"] button {{ background: var(--surface) !important; color: var(--ink) !important;
  border-color: var(--line) !important; }}
[data-testid="stNumberInput"] button svg {{ fill: var(--ink) !important; color: var(--ink) !important; }}
[data-testid="stTooltipIcon"] svg {{ stroke: var(--muted) !important; color: var(--muted) !important; }}
label p {{ font-size: 0.84rem !important; color: var(--muted) !important; font-weight: 500 !important; }}
[data-testid="stCheckbox"] label > div:first-of-type {{ background: color-mix(in srgb, var(--ink) 25%, var(--surface)) !important; }}
[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {{ background: var(--turf) !important; }}
[data-testid="stCheckbox"] label p {{ color: var(--ink) !important; font-size: 0.92rem !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: var(--surface) !important; border: 1px dashed var(--line) !important;
  border-radius: 12px !important; }}
[data-testid="stFileUploaderDropzone"] * {{ color: var(--muted) !important; }}
.stProgress > div > div > div > div, [data-testid="stProgress"] [role="progressbar"] > div > div {{ background: var(--turf) !important; }}
.stAlert {{ background: var(--surface) !important; border: 1px solid var(--line); border-radius: 12px; }}

/* ---- tabs: a segmented control */
.stTabs [data-baseweb="tab-list"] {{ gap: 0.25rem; background: var(--raised); padding: 0.3rem; border-radius: 12px;
  width: fit-content; max-width: 100%; overflow-x: auto; border: 1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ font-family: 'Barlow Semi Condensed', sans-serif; font-size: 1rem; font-weight: 600;
  padding: 0.38rem 0.95rem; background: transparent; border-radius: 9px; height: auto; }}
.stTabs [data-baseweb="tab"] p {{ color: var(--muted); font-size: 1rem; }}
.stTabs [aria-selected="true"] {{ background: var(--surface); box-shadow: 0 1px 3px rgba(0,0,0,.12); }}
.stTabs [aria-selected="true"] p {{ color: var(--ink); }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 1.1rem; }}
.stTabs [role="tablist"] {{ gap: 0.25rem; background: var(--raised); padding: 0.3rem; border-radius: 12px;
  width: fit-content; max-width: 100%; overflow-x: auto; border: 1px solid var(--line); box-shadow: none; }}
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before {{ display: none !important; }}
.stTabs [data-testid="stTab"] {{ padding: 0.4rem 1rem; border-radius: 9px; background: transparent; margin: 0;
  border: none !important; transition: background .12s; }}
.stTabs [data-testid="stTab"] p {{ font-family: 'Barlow Semi Condensed', sans-serif; font-size: 1rem; font-weight: 600;
  color: var(--muted); }}
.stTabs [data-testid="stTab"]:hover p {{ color: var(--ink); }}
.stTabs [data-testid="stTab"][aria-selected="true"] {{ background: var(--surface); box-shadow: 0 1px 3px rgba(0,0,0,.14); }}
.stTabs [data-testid="stTab"][aria-selected="true"] p {{ color: var(--ink); }}
.stTabs .react-aria-SelectionIndicator {{ display: none !important; }}
.stTabs [role="tabpanel"] {{ padding-top: 1.1rem; }}

/* ---- delivery list (left) */
.st-key-rail {{ background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 0.9rem 0.6rem 0.7rem;
  box-shadow: var(--shadow); }}
.rail-head {{ display: flex; justify-content: space-between; align-items: baseline; padding: 0.15rem 0.45rem 0.35rem; }}
.rail-head b {{ font-family: 'Barlow Semi Condensed', sans-serif; font-size: 1.1rem; font-weight: 600; color: var(--ink); }}
.rail-head span {{ font-size: 0.82rem; color: var(--muted); background: var(--raised); border-radius: 99px; padding: 0 0.5rem; }}
.st-key-rail [data-testid="stRadio"] > label {{ display: none; }}
.st-key-rail [data-testid="stElementContainer"]:has([data-testid="stRadio"]), .st-key-rail [data-testid="stRadio"] {{
  width: 100% !important; }}
.st-key-rail [role="radiogroup"] {{ display: flex; gap: 2px; flex-direction: column; flex-wrap: nowrap; width: 100%; }}
.st-key-rail [role="radiogroup"] > div {{ position: relative; width: 100%; border-radius: 10px; transition: background .12s; }}
.st-key-rail [data-testid="stRadioOption"] {{ width: 100%; margin: 0; padding: 0.55rem 0.7rem; cursor: pointer; }}
.st-key-rail [data-testid="stRadioOption"] > div > div:not([data-testid]) {{ display: none; }}
.st-key-rail [data-testid="stRadioOption"] p {{ font-size: 0.95rem; font-variant-numeric: tabular-nums; margin: 0; }}
.st-key-rail [role="radiogroup"] > div:hover {{ background: var(--raised); }}
.st-key-rail [role="radiogroup"] > div[data-selected="true"] {{ background: var(--sel); box-shadow: inset 3px 0 0 var(--turf); }}
.st-key-rail [role="radiogroup"] > div[data-selected="true"] p {{ font-weight: 600; }}
.st-key-rail [role="radiogroup"] > div:has(input:focus-visible) {{ outline: 2px solid var(--yellow); outline-offset: -2px; }}
.st-key-rail [role="radiogroup"] > div::after {{ content: var(--res, ""); position: absolute; right: 0.7rem; top: 50%;
  transform: translateY(-50%); font-size: 0.8rem; color: var(--muted); white-space: nowrap; pointer-events: none;
  padding-left: 0.9rem; background: radial-gradient(circle at 0.3rem 50%, var(--zone, transparent) 0.26rem, transparent 0.3rem); }}
.st-key-rail [role="radiogroup"] > div[data-selected="true"]::after {{ color: var(--ink); }}
.st-key-rail .stButton button {{ margin-top: 0.4rem; }}

/* ---- cards and the video screen */
[class*="st-key-card"] {{ background: var(--surface); border: 1px solid var(--line) !important; border-radius: 16px !important;
  box-shadow: var(--shadow); padding: 0.6rem 0.7rem; }}
[class*="st-key-screen"] {{ background: var(--screen); border: none !important; border-radius: 16px !important; padding: 0.6rem 0.7rem; }}
[class*="st-key-screen"] .section, [class*="st-key-screen"] p {{ color: var(--screen-ink) !important; }}
[class*="st-key-screen"] .caption {{ color: var(--screen-muted) !important; }}
[class*="st-key-screen"] video, [class*="st-key-card"] video {{ max-height: 62vh; width: auto !important; max-width: 100%;
  display: block; margin: 0 auto; border-radius: 10px; background: #000; }}
[data-testid="stExpander"] details {{ background: var(--surface); border: 1px solid var(--line); border-radius: 16px; }}
[data-testid="stExpander"] summary p {{ font-family: 'Barlow Semi Condensed', sans-serif; font-weight: 600; font-size: 1.05rem; }}
[data-testid="stExpander"] summary svg {{ fill: var(--muted); color: var(--muted); }}

/* ---- buttons */
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button {{ border-radius: 10px; font-weight: 600;
  border: 1px solid var(--line) !important; color: var(--ink) !important; background: var(--surface) !important;
  min-height: 2.5rem; }}
.stButton button *, .stDownloadButton button *, [data-testid="stPopover"] button * {{ color: inherit !important; }}
.stButton button:hover, .stDownloadButton button:hover, [data-testid="stPopover"] button:hover {{
  border-color: var(--turf) !important; }}
.stButton button[kind="primary"] {{ background: var(--turf) !important; border-color: var(--turf) !important;
  color: var(--on-turf) !important; }}

/* ---- the result: one big number, then the details */
.hero {{ display: grid; grid-template-columns: auto 1fr; gap: 0.3rem 2rem; align-items: end; background: var(--surface);
  border: 1px solid var(--line); border-radius: 16px; padding: 1.1rem 1.4rem 1.15rem; box-shadow: var(--shadow);
  margin: 0 0 1rem; position: relative; overflow: hidden; }}
.hero::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--zone, var(--line)); }}
.hero .lab {{ font-size: 0.84rem; color: var(--muted); }}
.hero .big {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 700; font-size: 4.4rem; line-height: 0.92;
  color: var(--ink); font-variant-numeric: tabular-nums; white-space: nowrap; }}
.hero .big small {{ font-size: 0.42em; font-weight: 500; color: var(--muted); margin-left: 0.25rem; }}
.hero .cls {{ display: inline-flex; align-items: center; gap: 0.55rem; margin-top: 0.45rem; padding: 0.3rem 0.85rem 0.3rem 0.6rem;
  border-radius: 99px; background: color-mix(in srgb, var(--zone) 16%, var(--surface)); color: var(--ink);
  font-family: 'Barlow Semi Condensed', sans-serif; font-weight: 600; font-size: 1.25rem; }}
.hero .cls i {{ width: 0.8rem; height: 0.8rem; border-radius: 50%; background: var(--zone); }}
.hero .stats {{ display: flex; flex-wrap: wrap; gap: 0; justify-content: flex-end; align-self: center; }}
.hero .stat {{ padding: 0.2rem 1.2rem; border-left: 1px solid var(--line); min-width: 8.5rem; }}
.hero .stat .v {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 600; font-size: 1.75rem; line-height: 1.1;
  color: var(--ink); font-variant-numeric: tabular-nums; white-space: nowrap; }}
.hero .stat .s {{ font-size: 0.78rem; color: var(--muted); line-height: 1.3; max-width: 12rem; }}

/* ---- stat band (summaries on the other tabs) */
.strip {{ display: flex; flex-wrap: wrap; background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
  box-shadow: var(--shadow); overflow: hidden; margin: 0.4rem 0 1rem; }}
.strip .cell {{ flex: 1 1 140px; min-width: 0; padding: 0.85rem 1.2rem 0.9rem; border-right: 1px solid var(--line); }}
.strip .cell:last-child {{ border-right: none; }}
.strip .cell.hero-cell {{ flex: 1.4 1 200px; }}
.strip .lab {{ font-size: 0.82rem; color: var(--muted); margin-bottom: 0.2rem; }}
.strip .val {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 600; color: var(--ink); line-height: 1;
  font-size: 2.1rem; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.strip .hero-cell .val {{ font-size: 2.9rem; font-weight: 700; }}
.strip .unit {{ font-size: 0.5em; font-weight: 500; color: var(--muted); margin-left: 0.2rem; }}
.strip .sub {{ font-size: 0.78rem; color: var(--muted); margin-top: 0.35rem; line-height: 1.3; }}
.strip .zone {{ display: inline-flex; align-items: center; gap: 0.5rem; }}
.strip .zone i {{ width: 0.75rem; height: 0.75rem; border-radius: 50%; background: var(--zone); flex: none; }}

/* ---- headings, notes, small print */
.head {{ display: flex; align-items: baseline; gap: 0.9rem; flex-wrap: wrap; margin: 0 0 0.8rem; }}
.head h1 {{ font-size: 2rem; margin: 0; padding: 0; color: var(--ink); }}
.head .meta {{ color: var(--muted); font-size: 0.93rem; }}
.note {{ border: 1px solid var(--line); background: var(--surface); color: var(--ink); display: flex; gap: 0.6rem;
  padding: 0.6rem 0.95rem; border-radius: 12px; font-size: 0.93rem; margin: 0 0 0.9rem; line-height: 1.45; }}
.note::before {{ content: ""; flex: none; width: 0.5rem; height: 0.5rem; margin-top: 0.42rem; border-radius: 50%; background: var(--turf); }}
.note.warn::before {{ background: var(--red); }}
.section {{ font-family: 'Barlow Semi Condensed', sans-serif; font-size: 1.12rem; font-weight: 600; color: var(--ink);
  margin: 0.15rem 0 0.5rem; }}
.caption {{ color: var(--muted); font-size: 0.86rem; line-height: 1.45; margin-top: 0.4rem; }}
.foot {{ color: var(--muted); font-size: 0.8rem; border-top: 1px solid var(--line); padding-top: 0.8rem; margin-top: 2rem; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 0.3rem 0.9rem; font-size: 0.84rem; color: var(--muted); margin: 0 0 0.4rem; }}
.legend i {{ display: inline-block; width: 0.7rem; height: 0.7rem; border-radius: 50%; margin-right: 0.35rem; vertical-align: -0.05rem; }}
.facts {{ font-size: 0.88rem; color: var(--muted); line-height: 1.55; border-top: 1px solid var(--line); padding-top: 0.6rem; margin-top: 0.5rem; }}
.facts b {{ color: var(--ink); font-weight: 600; }}
.step {{ font-family: 'Barlow Semi Condensed', sans-serif; font-weight: 600; font-size: 1.02rem; color: var(--ink); margin: 0.2rem 0 0.35rem; }}
.step .n {{ display: inline-block; width: 1.45rem; height: 1.45rem; line-height: 1.45rem; text-align: center; border-radius: 50%;
  background: var(--turf); color: var(--on-turf); font-size: 0.82rem; margin-right: 0.45rem; }}
.svgwrap svg {{ display: block; width: 100%; height: auto; }}
.svgwrap.pitch svg {{ max-width: 340px; margin: 0 auto; }}

/* ---- tables */
.tbl-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 16px; background: var(--surface); margin: 0.3rem 0 0.8rem; }}
table.tbl {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; font-variant-numeric: tabular-nums; }}
table.tbl th {{ text-align: left; font-weight: 600; color: var(--muted); font-size: 0.8rem; padding: 0.65rem 0.9rem;
  border-bottom: 1px solid var(--line); white-space: nowrap; background: var(--raised); }}
table.tbl td {{ padding: 0.5rem 0.9rem; border-bottom: 1px solid var(--line); color: var(--ink); white-space: nowrap; }}
table.tbl tr:last-child td {{ border-bottom: none; }}
table.tbl tbody tr:hover td {{ background: var(--raised); }}
table.tbl td.num {{ text-align: right; }}
table.tbl .chip {{ display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.1rem 0.6rem 0.1rem 0.45rem; border-radius: 99px;
  background: color-mix(in srgb, var(--zone) 14%, transparent); }}
table.tbl .chip i {{ width: 0.6rem; height: 0.6rem; border-radius: 50%; background: var(--zone); }}

@media (max-width: 1100px) {{ .hero {{ grid-template-columns: 1fr; }} .hero .stats {{ justify-content: flex-start; }}
  .hero .stat:first-child {{ border-left: none; padding-left: 0; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


BRAND_SVG = (
    '<svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">'
    '<rect x="0" y="0" width="40" height="40" rx="11" fill="#1E5E44"/>'
    '<circle cx="20" cy="20" r="11" fill="#C23B2E"/>'
    '<path d="M14.2 11.6c2.6 2.3 3.9 5.1 3.9 8.4s-1.3 6.1-3.9 8.4M25.8 11.6c-2.6 2.3-3.9 5.1-3.9 8.4s1.3 6.1 3.9 8.4" '
    'fill="none" stroke="#fff" stroke-width="1.4" stroke-dasharray="1.8 1.8" stroke-linecap="round"/>'
    '<rect x="5" y="33" width="30" height="2.5" rx="1.25" fill="#F2C14E"/></svg>')


def brand(name: str, tag_html: str) -> str:
    return (f'<div class="brand">{BRAND_SVG}<div><div class="name">{escape(name)}</div>'
            f'<div class="tag">{tag_html}</div></div></div>')


def hero(distance_m: float, length: str, zone_hex: str, stats: list, sub: str = "from the batter’s stumps") -> str:
    """The delivery result: the pitching distance big, its length class, and a few smaller facts.
    stats: [(label, value, small print), ...]"""
    st = "".join(f'<div class="stat"><div class="lab">{escape(l)}</div><div class="v">{escape(v)}</div>'
                 f'<div class="s">{escape(s)}</div></div>' for l, v, s in stats)
    z = f' style="--zone:{zone_hex}"' if zone_hex else ""
    return (f'<div class="hero"{z}><div><div class="lab">Pitched {escape(sub)}</div>'
            f'<div class="big">{distance_m:.2f}<small>m</small></div>'
            f'<div class="cls"><i></i>{escape(length.capitalize())}</div></div>'
            f'<div class="stats">{st}</div></div>')


def board(cells: list) -> str:
    """
    A band of summary numbers. cells: list of dicts {label, value, unit?, sub?, kind?, chip?}
    kind: 'hero' (bigger number) or 'class' (a length, shown with its zone colour from `chip`).
    """
    parts = ['<div class="strip">']
    for c in cells:
        kind = c.get("kind")
        zone = c.get("chip")
        cls = "cell" + (" hero-cell" if kind == "hero" else "")
        style = f' style="--zone:{zone}"' if zone else ""
        inner = f'<div class="lab">{escape(c["label"])}</div>'
        if kind == "class":
            dot = "<i></i>" if zone else ""
            inner += f'<div class="val"><span class="zone">{dot}{escape(c["value"])}</span></div>'
        else:
            unit = f'<span class="unit">{escape(c["unit"])}</span>' if c.get("unit") else ""
            inner += f'<div class="val">{escape(c["value"])}{unit}</div>'
        if c.get("sub"):
            inner += f'<div class="sub">{escape(c["sub"])}</div>'
        parts.append(f'<div class="{cls}"{style}>{inner}</div>')
    parts.append("</div>")
    return "".join(parts)


strip = board


# --------------------------------------------------------------------------- graphics (SVG)
def pitch_svg(results: list, zone_hex: dict, thresholds, mode: str = "light", highlight=None,
              max_m: float = 12.0, classify=None) -> str:
    """
    The batter's end of the pitch seen from above, the way the TV camera sees it (batter at the
    top, right = right on screen). Length zones as bands; each delivery a dot at its bounce.
    highlight: clip_id drawn big and red with its distance; others hollow. None: every dot in its zone colour.
    The pitch is drawn 1.6x wider than it really is so the line differences can be seen.
    """
    p = PALETTES[mode]
    S, WX = 34.0, 1.6 * 34.0               # px per metre down the pitch / across it
    x0, top = 200.0, 34.0                  # middle stump, y of the stumps
    hw = 1.525 * WX                        # half the pitch width
    H = top + max_m * S + 26
    y = lambda m: top + m * S
    x = lambda m: x0 + m * WX
    out = [f'<svg viewBox="0 0 320 {H:.0f}" role="img" aria-label="Pitch map: where the deliveries bounced, '
           f'measured from the batter’s stumps" font-family="Barlow, sans-serif">']
    out.append(f'<rect x="{x0 - hw - 14:.1f}" y="0" width="{2 * hw + 28:.1f}" height="{H:.0f}" rx="14" fill="{p["grass"]}"/>')
    out.append(f'<rect x="{x0 - hw:.1f}" y="{y(-0.75):.1f}" width="{2 * hw:.1f}" height="{y(max_m) - y(-0.75) + 10:.1f}" '
               f'fill="{p["clay"]}"/>')
    lo = 0.0
    for i, (name, hi) in enumerate(thresholds):
        hi_c = min(hi, max_m)
        col = zone_hex.get(name, "#999")
        out.append(f'<rect x="{x0 - hw:.1f}" y="{y(lo):.1f}" width="{2 * hw:.1f}" height="{y(hi_c) - y(lo):.1f}" '
                   f'fill="{col}" fill-opacity="{p["band"]}"/>')
        if hi_c < max_m:
            out.append(f'<line x1="{x0 - hw:.1f}" x2="{x0 + hw:.1f}" y1="{y(hi_c):.1f}" y2="{y(hi_c):.1f}" '
                       f'stroke="{p["crease"]}" stroke-width="1" stroke-dasharray="4 3" opacity=".8"/>')
        mid = (y(lo) + y(hi_c)) / 2
        out.append(f'<circle cx="16" cy="{mid - 4:.1f}" r="5" fill="{col}"/>'
                   f'<text x="26" y="{mid:.1f}" font-size="13" font-weight="600" fill="{p["ink"]}">{escape(name)}</text>')
        lo = hi_c
        if hi_c >= max_m:
            break
    # creases and stumps
    cr = f'stroke="{p["crease"]}" stroke-width="2"'
    out.append(f'<line x1="{x0 - hw:.1f}" x2="{x0 + hw:.1f}" y1="{y(1.22):.1f}" y2="{y(1.22):.1f}" {cr}/>')
    out.append(f'<line x1="{x(-1.32):.1f}" x2="{x(1.32):.1f}" y1="{y(0):.1f}" y2="{y(0):.1f}" {cr}/>')
    for xr in (-1.32, 1.32):
        out.append(f'<line x1="{x(xr):.1f}" x2="{x(xr):.1f}" y1="{y(-0.75):.1f}" y2="{y(1.22):.1f}" {cr}/>')
    out.append(f'<rect x="{x(-0.114):.1f}" y="{y(0) - 3:.1f}" width="{x(0.114) - x(-0.114):.1f}" height="6" rx="1.5" fill="#3B2F1E"/>')
    # metres down the right side
    for m in range(0, int(max_m) + 1, 2):
        out.append(f'<text x="{x0 + hw + 22:.1f}" y="{y(m) + 4:.1f}" font-size="11" fill="{p["muted"]}">{m}</text>')
    out.append(f'<text x="{x0 + hw + 22:.1f}" y="{H - 6:.0f}" font-size="11" fill="{p["muted"]}">m</text>')
    # the deliveries
    cur = None
    for r in results:
        bx, by = r["bounce_pitch_m"]
        if by > max_m + 0.3 or by < -0.75:
            continue
        cx, cy = x(max(-1.6, min(1.6, bx))), y(by)
        cls = r.get("length_class") or (classify(by) if classify else None)
        tip = f'<title>{escape(str(r.get("clip_id", "")))}: {by:.2f} m, {escape(str(cls or ""))}, line {bx:+.2f} m</title>'
        if highlight is not None and r.get("clip_id") == highlight:
            cur = (cx, cy, by, tip)
        elif highlight is None:
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{zone_hex.get(cls, "#777")}" '
                       f'stroke="{p["halo"]}" stroke-width="2">{tip}</circle>')
        else:
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="none" stroke="{p["ink"]}" '
                       f'stroke-opacity=".55" stroke-width="1.6">{tip}</circle>')
    if cur:
        cx, cy, by, tip = cur
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="16" fill="{p["red"]}" fill-opacity=".18"/>'
                   f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8.5" fill="{p["red"]}" stroke="#FFFFFF" stroke-width="2.5">{tip}</circle>')
        lx = cx + 16 if cx < x0 + hw - 50 else cx - 16
        anchor = "start" if lx > cx else "end"
        out.append(f'<text x="{lx:.1f}" y="{cy + 5:.1f}" text-anchor="{anchor}" font-family="Barlow Condensed, sans-serif" '
                   f'font-size="17" font-weight="700" fill="#121A16" stroke="#FFFFFF" stroke-width="3.5" '
                   f'paint-order="stroke">{by:.2f} m</text>')
    out.append("</svg>")
    return '<div class="svgwrap pitch">' + "".join(out) + "</div>"


def mix_svg(classes: list, zone_hex: dict, thresholds, mode: str = "light") -> str:
    """Length mix: one bar split by length class, with the count and share of each underneath."""
    p = PALETTES[mode]
    names = [n for n, _ in thresholds]
    n = len(classes)
    if not n:
        return ""
    counts = [classes.count(k) for k in names]
    W, x = 600.0, 0.0
    out = [f'<svg viewBox="0 0 {W:.0f} {40 + 30 * len(names):.0f}" role="img" aria-label="Length mix" '
           f'font-family="Barlow, sans-serif">']
    for k, c in zip(names, counts):
        if not c:
            continue
        w = W * c / n
        out.append(f'<rect x="{x + 1:.1f}" y="0" width="{max(0.0, w - 2):.1f}" height="26" rx="5" fill="{zone_hex.get(k, "#999")}">'
                   f'<title>{escape(k)}: {c}</title></rect>')
        x += w
    for i, (k, c) in enumerate(zip(names, counts)):
        yy = 52 + 30 * i
        pct = 100 * c / n
        out.append(f'<circle cx="7" cy="{yy - 5}" r="6" fill="{zone_hex.get(k, "#999")}"/>'
                   f'<text x="22" y="{yy}" font-size="15" fill="{p["ink"]}">{escape(k.capitalize())}</text>'
                   f'<rect x="170" y="{yy - 12}" width="{340 * c / n:.1f}" height="10" rx="5" fill="{zone_hex.get(k, "#999")}" opacity=".35"/>'
                   f'<text x="{W - 52:.0f}" y="{yy}" text-anchor="end" font-size="16" fill="{p["ink"]}" '
                   f'font-family="Barlow Condensed, sans-serif" font-weight="600">{c}</text>'
                   f'<text x="{W:.0f}" y="{yy}" text-anchor="end" font-size="15" fill="{p["muted"]}">{pct:.0f}%</text>')
    out.append("</svg>")
    return '<div class="svgwrap">' + "".join(out) + "</div>"


def rail_css(rows: list) -> str:
    """Result text and zone colour for each row of the delivery list. rows: [(text, hex or None), ...]
    in the same order as the radio options."""
    rules = []
    for i, (text, colour) in enumerate(rows, start=1):
        if not text and not colour:
            continue
        t = (text or "").replace("\\", "").replace('"', "'")
        rule = f'--res:"{t}";' + (f"--zone:{colour};" if colour else "")
        rules.append(f'.st-key-rail [role="radiogroup"] > div:nth-child({i}) {{ {rule} }}')
    return "<style>" + "\n".join(rules) + "</style>"


def table(df, zone_col: str = "Length", zones: dict = None) -> str:
    """A pandas DataFrame as an HTML table that follows the light/dark mode."""
    import math
    zones = zones or {}
    head = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    body = []
    for _, row in df.iterrows():
        tds = []
        for c in df.columns:
            v = row[c]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                tds.append('<td class="num">-</td>' if df[c].dtype.kind in "fi" else "<td>-</td>")
                continue
            if c in (zone_col, "Length from clicks") and str(v) in zones:
                tds.append(f'<td><span class="chip" style="--zone:{zones[str(v)]}"><i></i>{escape(str(v))}</span></td>')
            elif isinstance(v, bool):
                tds.append(f"<td>{'yes' if v else 'no'}</td>")
            elif isinstance(v, (int, float)):
                tds.append(f'<td class="num">{v:g}</td>')
            else:
                tds.append(f"<td>{escape(str(v))}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def legend(items) -> str:
    """Colour legend: items = [(label, hex), ...]."""
    return '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{escape(l)}</span>'
                                             for l, c in items) + "</div>"


def step(n: int, title: str) -> str:
    return f'<div class="step"><span class="n">{n}</span>{escape(title)}</div>'


def head(title: str, meta: str = "") -> str:
    m = f'<span class="meta">{escape(meta)}</span>' if meta else ""
    return f'<div class="head"><h1>{escape(title)}</h1>{m}</div>'


def note(text_html: str, warn: bool = False) -> str:
    return f'<div class="note{" warn" if warn else ""}"><div>{text_html}</div></div>'


def section(title: str) -> str:
    return f'<div class="section">{escape(title)}</div>'
