"""
app/app.py — Cricket Delivery Analytics dashboard (Streamlit)

Run it with 10_dashboard.bat (Windows) or:
    python -m streamlit run app/app.py

Pick a delivery -> the trained model finds and tracks the ball -> the bounce point is
mapped to metres from the stumps -> length class, tracked video and pitch map.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(APP))
import importlib  # noqa: E402
import bounce as B  # noqa: E402
import ball_track  # noqa: E402
import crease_detect  # noqa: E402
import deliveries  # noqa: E402
import pipeline as P  # noqa: E402
import theme as TH  # noqa: E402
import camera_motion  # noqa: E402
import accuracy_study as S  # noqa: E402
import spell_report as SR  # noqa: E402

# Streamlit keeps imported files in memory; reload them so updated code is used
# without restarting the dashboard.
for _m in (B, ball_track, camera_motion, crease_detect, deliveries, P, S, SR, TH):
    importlib.reload(_m)

st.set_page_config(page_title="Cricket Delivery Analytics", page_icon="🏏", layout="wide",
                   initial_sidebar_state="collapsed")

# Light (default) or dark: the toggle in the top bar; remembered in the address (?mode=dark) across refreshes
if "dark" not in st.session_state:
    st.session_state.dark = st.query_params.get("mode", "light") == "dark"
MODE = "dark" if st.session_state.dark else "light"
st.markdown(TH.css(MODE), unsafe_allow_html=True)

# Chart colours to match the mode
for _k, _v in TH.chart_colours(MODE).items():
    setattr(B, _k, _v)


def _mode_changed():
    st.query_params["mode"] = "dark" if st.session_state.dark else "light"


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


def show_img(x):
    """Full-width image on old and new Streamlit versions."""
    try:
        st.image(x, use_container_width=True)
    except TypeError:
        st.image(x, use_column_width=True)


def fig_png(fig) -> bytes:
    """Matplotlib figure -> PNG bytes (st.image works the same on every Streamlit version)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


try:
    import ultralytics  # noqa: F401
    HAVE_YOLO = True
except Exception:
    HAVE_YOLO = False
HAVE_MODEL = P.DEFAULT_MODEL.exists()

# --------------------------------------------------------------------------- top bar
clips = P.all_clips()
if not clips:
    st.error("No deliveries yet. Download clips with 3_download_clips.bat or add one in the "
             "“Add a delivery” tab.")
    st.stop()
# which deliveries have hand clicks / marked crease points (needed for the choices below)
if "clip" not in st.session_state or st.session_state.clip not in clips:
    st.session_state.clip = clips[0]
clip = st.session_state.clip
_ann = P.load_ann(clip)
has_clicks = bool(_ann["ball"])
has_marked = len(_ann["pitch_points"]) >= 4

with st.container(key="topbar"):
    c_brand, c_set, c_mode = st.columns([6, 1.3, 1.05], gap="medium", vertical_alignment="center")
    sources = []
    if HAVE_YOLO and HAVE_MODEL:
        sources.append("Trained model")
    if has_clicks or not sources:
        sources.append("Hand clicks")
    models = P.available_models()
    model_path = P.DEFAULT_MODEL
    with c_set:
        with st.popover("Settings", use_container_width=True):
            html('<div class="section">How to measure</div>')
            source_label = st.selectbox("Find the ball with", sources)
            source = "model" if source_label == "Trained model" else "clicks"
            if source == "model" and len(models) > 1:
                names = [m.stem.replace("_best", "") for m in models]
                pick = st.selectbox("Model version", names, help="Newest first.")
                model_path = models[names.index(pick)]
            crease_opts = ["Automatic"] + (["Marked by hand"] if has_marked else [])
            crease_label = st.selectbox("Crease points", crease_opts)
            motion = st.toggle("Follow the camera zoom", value=True, key="motion",
                               help="TV cameras zoom in right after the ball is released. When on, every ball "
                                    "position is moved back onto the first (wide) frame before measuring.")
            html('<div class="section" style="margin-top:0.9rem">Length zones</div>')
            z1, z2, z3 = st.columns(3)
            y_max = z1.number_input("Yorker to (m)", 0.5, 10.0, 3.0, 0.1)
            f_max = z2.number_input("Full to (m)", 0.5, 12.0, 5.5, 0.1)
            g_max = z3.number_input("Good to (m)", 0.5, 15.0, 7.5, 0.1)
            html('<div class="caption">Measured from the base of the batter’s stumps. Beyond the '
                 'last value is short. Defaults follow an IPL ball-tracking study (NHSJS, 2026); '
                 'there is no official standard.</div>')
    crease = "auto" if crease_label == "Automatic" else "marked"
    with c_mode:
        st.toggle("Dark mode", key="dark", on_change=_mode_changed)
    with c_brand:
        how = (f"Model <b>{model_path.stem.replace('_best', '')}</b>" if source == "model" else "<b>Hand clicks</b>")
        how += ", crease " + ("<b>found automatically</b>" if crease == "auto" else "<b>marked by hand</b>")
        how += ", camera zoom " + ("<b>followed</b>" if motion else "<b>not followed</b>")
        html(TH.brand("Cricket Delivery Analytics", how))
if not (HAVE_YOLO and HAVE_MODEL):
    html(TH.note("The trained model needs a model in weights/ (ball_v1_best.pt) and the YOLO library. "
                 "Run 8_detect_ball.bat once to install it.", warn=True))
if not (y_max < f_max < g_max):
    st.error("Each length zone must end further from the stumps than the one before it.")
    st.stop()
thresholds = [("yorker", y_max), ("full", f_max), ("good length", g_max), ("short", 99.0)]

# --------------------------------------------------------------------------- analysis, cached per session
if "results" not in st.session_state:
    st.session_state.results = {}
if "notes" not in st.session_state:
    st.session_state.notes = {}
zones = tuple(thresholds)


def run(clip_id, src, crease_mode=None):
    crease_mode = crease_mode or crease
    mp = model_path if src == "model" else None
    k = (clip_id, src, zones, crease_mode, str(mp), motion)
    if k not in st.session_state.results:
        try:
            r = P.analyse(clip_id, src, model_path=mp or P.DEFAULT_MODEL, thresholds=thresholds,
                          crease=crease_mode, motion=motion)
        except Exception as e:
            st.session_state.notes[k] = "full toss" if "Full toss" in str(e) else "no result"
            raise
        st.session_state.notes.pop(k, None)
        r["video_out"] = P.annotated_video(r, thresholds=thresholds)
        st.session_state.results[k] = r
    return st.session_state.results[k]


def key_for(clip_id, src):
    return (clip_id, src, zones, crease, str(model_path if src == "model" else None), motion)


def analyse_many(ids, label="Analysing"):
    """Run every delivery in `ids` (the ones not done yet) with a progress bar."""
    todo = [c for c in ids if key_for(c, source) not in st.session_state.results
            and key_for(c, source) not in st.session_state.notes]
    if not todo:
        return
    bar = st.progress(0.0)
    for i, cid in enumerate(todo):
        bar.progress(i / len(todo), text=f"{label} {cid} ({i + 1} of {len(todo)})")
        try:
            run(cid, source)
        except Exception:
            pass
    bar.empty()


def done_for(src):
    """Latest result per clip for this ball source and these zones."""
    out = {}
    for k, v in st.session_state.results.items():
        if k[1] == src and k[2] == zones and k[-1] == motion and (src != "model" or k[4] == str(model_path)):
            out[k[0]] = v
    return list(out.values())


LOG = ROOT / "data" / "output" / "results" / "dashboard_error.txt"


def guarded(fn):
    """Run one tab; if it fails, show the error there (other tabs still work) and log it."""
    try:
        fn()
    except Exception:
        import traceback
        err = traceback.format_exc()
        try:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            LOG.write_text(err)
        except OSError:
            pass
        html(TH.note("Something went wrong on this tab. The details are below and were saved to "
                     "data/output/results/dashboard_error.txt.", warn=True))
        st.code(err)


# --------------------------------------------------------------------------- delivery list + main area
def _group(cid):
    m = re.match(r"^(.*)_d\d+$", cid)
    return f"From {m.group(1)}" if m else "Single clips"


groups = {}
for _c in clips:
    groups.setdefault(_group(_c), []).append(_c)
group_names = sorted(groups, key=lambda g: (g != "Single clips", g))

rail, main = st.columns([1, 3.6], gap="medium")
with rail:
    rail_box = st.container(key="rail")
with rail_box:
    if "group" not in st.session_state or st.session_state.group not in groups:
        st.session_state.group = _group(clip) if _group(clip) in groups else group_names[0]
    if len(group_names) > 1:
        st.selectbox("Show", group_names, key="group", label_visibility="collapsed")
    group = st.session_state.group
    in_group = groups[group]
    html(f'<div class="rail-head"><b>Deliveries</b><span>{len(in_group)}</span></div>')
    _list_box = dict(height=560) if len(in_group) > 12 else {}
    with st.container(border=False, **_list_box):
        pick = st.radio("Delivery", in_group, key=f"pick_{group}",
                        index=in_group.index(clip) if clip in in_group else 0,
                        label_visibility="collapsed")
    if pick != st.session_state.clip:
        st.session_state.clip = pick
        st.rerun()
    analyse_list = st.button(f"Analyse all {len(in_group)}", use_container_width=True,
                             help="Fills in the length of every delivery in this list.")

with main:
    if analyse_list:
        analyse_many(in_group)
    tab_one, tab_all, tab_rep, tab_acc, tab_long, tab_add = st.tabs(
        ["Delivery", "All deliveries", "Bowler report", "Accuracy", "Long videos", "Add a delivery"])

# --------------------------------------------------------------------------- one delivery
def render_delivery():
    try:
        with st.spinner("Finding the ball and the bounce. The first run of a clip takes 10 to 30 seconds."):
            r = run(clip, source)
    except Exception as e:
        html(TH.head(clip))
        if "Full toss" in str(e):
            html(TH.board([{"label": "Length", "value": "Full toss", "kind": "class",
                            "sub": "no bounce before the bat"}]))
            html(TH.note("The ball reached the batter without touching the pitch, so it has no "
                         "pitching length. Check the ball path in the video below."))
            try:
                html(TH.section("Video"))
                st.video(str(P.CLIPS / f"{clip}.mp4"))
            except Exception:
                pass
            return
        html(TH.note(f"This delivery could not be analysed: {e}", warn=True))
        return

    how = f"trained model ({r['model']})" if source == "model" else "hand clicks"
    cr = r["crease"]
    if cr["used"] == "automatic":
        crease_how = (f"crease found automatically ({len(cr['pitch_points'])} points agree within "
                      f"{100 * cr['check_m']:.1f} cm)" if cr["check_m"] is not None
                      else "crease found automatically (4 points, not double-checked)")
    else:
        crease_how = "crease marked by hand"
    cam_how = " Camera zoom corrected." if r.get("camera_moved") else ""
    html(TH.head(clip, f"Ball found by the {how}. {crease_how[0].upper() + crease_how[1:]}.{cam_how}"))

    cls = r["length_class"] or "-"
    n_used = r["frames_used"]
    stats = [("Line", f"{r['line_m']:+.2f} m", "from middle stump, + = right on screen"),
             ("Ball tracked", f"{n_used} frames",
              f"{len(r['filled_frames'])} filled in from the video" if r.get("filled_frames") else "release to batter")]
    if source == "model" and "manual_m" in r:
        stats.append(("Check vs hand clicks", f"{r['diff_m']:.2f} m", f"ball found in {r['found']} of {r['clicked']} frames"))
    html(TH.hero(r["distance_m"], cls, B.ZONE_HEX.get(cls), stats))
    if cr["note"]:
        html(TH.note(cr["note"], warn=cr["used"] == "automatic"))
    if r["res"].get("estimated"):
        html(TH.note(r["res"]["note"]))
    if r.get("filled_frames"):
        html(TH.note(f"The detector lost the ball in {len(r['filled_frames'])} frame"
                     f"{'s' if len(r['filled_frames']) != 1 else ''} around the bounce, so those were found by "
                     "searching the video for the ball’s picture near where it had to be."))
    nearest = min(abs(r["distance_m"] - lim) for _, lim in thresholds[:3])
    if nearest < 0.25:
        html(TH.note(f"This ball pitched {nearest:.2f} m from a zone boundary, so a small "
                     "measurement error could change its length class.", warn=True))

    w, h = r["ann"].get("frame_size", [16, 9])
    portrait = h > w

    c_vid, c_map = st.columns([1.2, 1] if portrait else [1.9, 1], gap="medium")
    with c_vid, st.container(border=True, key="screen_video"):
        html(TH.section("Tracked delivery"))
        st.video(str(r["video_out"]))
        html('<div class="caption" style="padding:0 0.3rem 0.2rem">White: the ball from release to the '
             'bounce. Red mark: where it pitched; red line: the ball after the bounce, up to the batter.</div>')
    with c_map, st.container(border=True, key="card_map"):
        html(TH.section("Where it pitched"))
        html(TH.pitch_svg(done_for(source) or [r], B.ZONE_HEX, thresholds, MODE, highlight=clip))
        others = len(done_for(source)) - 1
        html('<div class="facts">'
             f'<b>{r["distance_m"]:.2f} m</b> from the stumps, <b>{abs(r["line_m"]):.2f} m</b> '
             f'{"right" if r["line_m"] >= 0 else "left"} of middle stump (as seen on screen). '
             'The pitch is drawn 1.6 times wider than it is.<br>'
             + (f'Rings: the other {others} deliveries analysed in this session.' if others > 0
                else 'Press “Analyse all” under the list to compare every delivery here.') + '</div>')

    with st.expander("How the system measured this ball", expanded=False):
        if "explain" not in r:
            try:
                r["explain"] = P.explain_images(r)
            except Exception as e:  # never break the page for the explainer
                r["explain"] = {"error": str(e)}
        ex = r["explain"]
        if "error" in ex:
            html(TH.note(f"The step-by-step pictures could not be made for this clip: {ex['error']}", warn=True))
        else:
            c1, c2, c3, c4 = st.columns([1, 1, 1.35, 0.75], gap="medium")
            with c1:
                html(TH.step(1, "Detect"))
                if "detect" in ex:
                    show_img(ex["detect"])
                n = ex.get("detect_n")
                html('<div class="caption">' + (f'The model drew {n} box{"es" if n != 1 else ""} on this frame '
                     '(white). The red circle is the one the tracker kept as the ball.' if n is not None
                     else 'With hand clicks there is no detector: the red circle is the click.') + '</div>')
            with c2:
                html(TH.step(2, "Track"))
                if "track" in ex:
                    show_img(ex["track"])
                html('<div class="caption">The ball followed frame by frame. Jumps, still objects and '
                     'the ball in the bowler’s hand are dropped.</div>')
            with c3:
                html(TH.step(3, "Find the bounce"))
                fig = B.plot_trajectory(r["ann"], r["res"], figsize=(5.2, 4.2))
                fig.axes[0].set_title("", loc="left")
                show_img(fig_png(fig))
                html('<div class="caption">Height on screen against time. The bounce is the sharp corner '
                     'where the ball turns upward.</div>')
            with c4:
                html(TH.step(4, "Map to the pitch"))
                if "topdown" in ex:
                    show_img(ex["topdown"])
                html('<div class="caption">The crease lines turn the camera view into a view from above '
                     '(a homography). The red dot is the bounce.</div>')


with tab_one:
    guarded(render_delivery)

# --------------------------------------------------------------------------- all deliveries
def render_all():
    html(TH.head("All deliveries", f"{len(clips)} clips"))
    html('<div class="caption" style="margin-bottom:0.9rem">Every delivery analysed with the method chosen '
         'in the top bar. With the trained model, each result is checked against the hand clicks: this '
         'is the accuracy table for the report.</div>')
    if st.button(f"Analyse all {len(clips)} deliveries", type="primary"):
        analyse_many(clips)
    rows = []
    for cid in clips:
        k = key_for(cid, source)
        rr = st.session_state.results.get(k)
        if rr is None:
            if k in st.session_state.notes:
                rows.append({"Delivery": cid, "Length": st.session_state.notes[k]})
            continue
        c = rr["crease"]
        row = {"Delivery": cid,
               "Crease": c["used"] + (f" ({c['confidence']})" if c["confidence"] else ""),
               "Pitched (m)": round(rr["distance_m"], 2),
               "Length": rr["length_class"], "Line (m)": round(rr["line_m"], 2)}
        if "manual_m" in rr:
            row.update({"Hand clicks (m)": round(rr["manual_m"], 2),
                        "Difference (m)": round(rr["diff_m"], 2),
                        "Length from clicks": rr["manual_class"],
                        "Ball found": f"{rr['found']}/{rr['clicked']}",
                        "Error (px)": round(rr["error_px"], 1)})
        rows.append(row)
    if not rows:
        html(TH.note("No results yet. Press the button above, or “Analyse all” under the delivery list."))
        return
    df = pd.DataFrame(rows)
    cells = [{"label": "Deliveries analysed", "value": f"{len(df)} of {len(clips)}"}]
    if "Difference (m)" in df:
        d = df["Difference (m)"].dropna()
        has = df["Length from clicks"].notna()
        agree = (df.loc[has, "Length"] == df.loc[has, "Length from clicks"]).mean() if has.any() else None
        cells += [{"label": "Median difference", "value": f"{d.median():.2f}", "unit": "m", "kind": "hero",
                   "sub": "trained model vs hand clicks"},
                  {"label": "Length class agrees", "value": f"{100 * agree:.0f}%" if agree is not None else "-",
                   "sub": "with the hand clicks"}]
    html(TH.board(cells))
    done = done_for(source)
    if done:
        ca, cb = st.columns([1, 1.3], gap="medium")
        with ca, st.container(border=True, key="card_allmap"):
            html(TH.section("Where they pitched"))
            html(TH.pitch_svg(done, B.ZONE_HEX, thresholds, MODE))
        with cb, st.container(border=True, key="card_mix"):
            html(TH.section("Length mix"))
            html(TH.mix_svg([d["length_class"] for d in done], B.ZONE_HEX, thresholds, MODE))
            html(f'<div class="caption">{len(done)} deliveries with a measured length. Full tosses '
                 'and deliveries that could not be measured are listed in the table only.</div>')
    html(TH.section("Results"))
    html(TH.table(df, zones=B.ZONE_HEX))
    st.download_button("Download table (CSV)", df.to_csv(index=False), "all_deliveries.csv", "text/csv")


with tab_all:
    guarded(render_all)

# --------------------------------------------------------------------------- bowler report
def render_report():
    bowlers = SR.load_bowlers()
    names = sorted({v for k, v in bowlers.items() if k in clips})
    html(TH.head("Bowler report", f"{len(names)} bowler{'s' if len(names) != 1 else ''} named"))
    html('<div class="caption" style="margin-bottom:0.9rem">Everything one bowler bowled in your clips: '
         'how full or short, how consistent, and where in line, on one page you can download.</div>')
    own = "Choose deliveries myself"
    c1, c2 = st.columns([1, 2], gap="medium", vertical_alignment="bottom")
    with c1:
        who = st.selectbox("Bowler", names + [own], key="rep_who")
    if who == own:
        with c2:
            sel = st.multiselect("Deliveries", clips, key="rep_sel")
        name = st.text_input("Name on the report", key="rep_name")
    else:
        sel = [c for c in clips if bowlers.get(c) == who]
        name = who
        with c2:
            html(f'<div class="caption">{len(sel)} deliveries: {", ".join(sel)}</div>')
    with st.expander("Who bowled which delivery"):
        html('<div class="caption">Set the bowler for one or more deliveries. Saved in '
             'data/annotations/bowlers.json. The names already there were read from the TV name graphics.</div>')
        e1, e2, e3 = st.columns([2, 1.2, 0.8], vertical_alignment="bottom")
        pick = e1.multiselect("Deliveries", clips, key="rep_edit_clips")
        new = e2.text_input("Bowler", key="rep_edit_name")
        if e3.button("Save", use_container_width=True) and pick and new.strip():
            bowlers.update({c: new.strip() for c in pick})
            SR.save_bowlers(bowlers)
            st.rerun()
    if not sel:
        html(TH.note("Pick a bowler, or choose the deliveries yourself."))
        return
    if st.button(f"Make the report ({len(sel)} deliveries)", type="primary"):
        analyse_many(sel, label="Measuring")
    results, notes = [], {}
    for c in sel:
        k = key_for(c, source)
        if k in st.session_state.results and st.session_state.results[k].get("length_class"):
            results.append(st.session_state.results[k])
        elif k in st.session_state.notes:
            notes[c] = st.session_state.notes[k]
    if not results and not notes:
        html(TH.note("Press the button to measure these deliveries (about 10–30 seconds each the first time)."))
        return
    s = SR.summarise(results, thresholds, notes)
    f = lambda v, p=2: "-" if v is None else f"{v:.{p}f}"
    html(TH.board([
        {"label": "Deliveries", "value": f"{s['measured']} of {s['deliveries']}", "sub": "with a measured length"},
        {"label": "Average length", "value": f(s["mean_m"]), "unit": "m", "kind": "hero", "sub": "from the batter’s stumps"},
        {"label": "Consistency", "value": f(s["spread_m"]), "unit": "m", "sub": "spread of lengths, lower is tighter"},
        {"label": "Good length", "value": f(s["good_length_pct"], 0), "unit": "%",
         "sub": f"most common: {s['most_common'] or '-'}"},
        {"label": "In line", "value": f(s["at_stumps_pct"], 0), "unit": "%", "sub": "pitched in line with the stumps"},
    ]))
    if results:
        a, b = st.columns([1, 1.3], gap="medium")
        with a, st.container(border=True, key="card_repmap"):
            html(TH.section("Where the balls pitched"))
            html(TH.pitch_svg(results, B.ZONE_HEX, thresholds, MODE))
        with b, st.container(border=True, key="card_repmix"):
            html(TH.section("Length mix"))
            html(TH.mix_svg([r["length_class"] for r in results], B.ZONE_HEX, thresholds, MODE))
            html(f'<div class="caption">{f(s["at_stumps_pct"], 0)}% pitched in line with the stumps '
                 f'(sideways spread {f(s["line_spread_m"])} m).</div>')
    rows = [{"Delivery": r["clip_id"], "Pitched (m)": round(r["distance_m"], 2), "Length": r["length_class"],
             "Line (m)": round(r["line_m"], 2)} for r in results]
    rows += [{"Delivery": c, "Length": why} for c, why in notes.items()]
    df = pd.DataFrame(rows)
    html(TH.section("Every delivery"))
    html(TH.table(df, zones=B.ZONE_HEX))
    pdf = SR.make_pdf(name, results, ROOT / "data" / "output" / "reports" / f"{(name or 'bowler').replace(' ', '_')}.pdf",
                      thresholds, notes, source="Cricket Delivery Analytics")
    d1, d2 = st.columns([1, 1])
    d1.download_button("Download the report (PDF)", pdf.read_bytes(), pdf.name, "application/pdf", use_container_width=True)
    d2.download_button("Download the table (CSV)", df.to_csv(index=False), pdf.stem + ".csv", "text/csv",
                       use_container_width=True)


with tab_rep:
    guarded(render_report)

# --------------------------------------------------------------------------- accuracy study
def render_accuracy():
    clips_t = S.truth_clips()
    html(TH.head("Accuracy", f"{len(clips_t)} test deliveries"))
    html('<div class="caption" style="margin-bottom:0.9rem">Deliveries from the World Cup video that were never '
         'used to train the detector or tune the tracker. For each one the ball was marked by hand in about '
         '8 frames around the bounce, and the crease corners on the first frame. The hand-marked length is '
         'the reference; every setting below is compared with it. Labels: data/annotations/truth.</div>')
    if not clips_t:
        html(TH.note("No test labels yet (data/annotations/truth is empty)."))
        return
    if st.button("Run the accuracy study", type="primary",
                 help="Runs every model version on every test delivery, with and without camera correction. "
                      "Takes a few minutes the first time."):
        bar = st.progress(0.0)
        S.study(thresholds=thresholds, progress=lambda f, c: bar.progress(min(f, 1.0), text=f"Measuring {c}"))
        bar.empty()
    if not S.OUT_CSV.exists():
        html(TH.note("Press the button to run the study."))
        return
    df = pd.read_csv(S.OUT_CSV)
    sm = S.summary(df)
    names = [m.stem.replace("_best", "") for m in P.available_models()]
    # headline: the model chosen in Settings (the one the dashboard uses)
    chosen = model_path.stem.replace("_best", "")
    best = sm[sm["setting"] == chosen].head(1)
    if not len(best):
        best = sm[sm["setting"].isin(names)].sort_values(["measured", "median error (m)"], ascending=[False, True]).head(1)
    off = sm[sm["setting"].isin([f"{best.iloc[0]['setting']}, no camera correction"])] if len(best) else sm.iloc[0:0]
    cells = [{"label": "Test deliveries", "value": str(df["clip"].nunique())}]
    if len(best):
        b = best.iloc[0]
        cells += [{"label": f"Median error ({b['setting']})", "value": f"{b['median error (m)']:.2f}",
                   "unit": "m", "kind": "hero",
                   "sub": f"worst {b['worst error (m)']:.2f} m, measured {b['measured']} of {b['clips']}, zoom corrected"},
                  {"label": "Length class right", "value": b["length class right"], "sub": "same class as the hand labels"}]
    if len(off):
        o = off.iloc[0]
        cells.append({"label": "Without camera correction", "value": f"{o['median error (m)']:.1f}", "unit": "m",
                      "sub": f"median error; class right {o['length class right']}"})
    html(TH.board(cells))
    c1, c2 = st.columns([1, 1], gap="medium")
    with c1, st.container(border=True, key="card_accplot"):
        html(TH.section("Error per delivery"))
        show_img(fig_png(S.plot_errors(df)))
        html('<div class="caption">Each dot is one delivery: how far the measured pitching point is from the '
             'hand-marked one, along the pitch. Red: without camera correction.</div>')
    with c2, st.container(border=True, key="card_accsum"):
        html(TH.section("Summary"))
        html(TH.table(sm))
        if S.OUT_CHECK.exists():
            ck = pd.read_csv(S.OUT_CHECK)
            if len(ck):
                html(TH.section("Camera correction check"))
                html(f'<div class="caption">Crease corners predicted on the zoomed bounce frame from the first '
                     f'frame, against where they really are: median {ck["error_px"].median():.1f} px '
                     f'({len(ck)} points, zoom up to {ck["zoom"].max():.1f}x).</div>')
    html(TH.section("Every delivery and setting"))
    show = df[[c for c in ("clip", "bowler", "setting", "pitched_m", "line_m", "length", "error_m", "class_ok", "note")
               if c in df]].rename(columns={"pitched_m": "Pitched (m)", "line_m": "Line (m)", "error_m": "Error (m)",
                                            "class_ok": "Class right", "clip": "Delivery", "bowler": "Bowler",
                                            "setting": "Setting", "length": "Length", "note": "Note"})
    html(TH.table(show, zones=B.ZONE_HEX))
    st.download_button("Download results (CSV)", df.to_csv(index=False), "accuracy_study.csv", "text/csv")
    html(TH.note("The hand labels were read from zoomed crops centred on the tracker’s guess, so the trained "
                 "model’s agreement with them may look slightly better than it is. The hand labels themselves "
                 "have about ±0.2 m uncertainty where the crease lines are faint or in shadow."))


with tab_acc:
    guarded(render_accuracy)

# --------------------------------------------------------------------------- long videos
def mmss(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def render_long():
    longs = P.long_videos()
    html(TH.head("Long videos", f"{len(longs)} video{'s' if len(longs) != 1 else ''}"))
    html('<div class="caption" style="margin-bottom:0.9rem">A video longer than 20 seconds (an over, '
         'a spell, a highlights package) is split into one clip per delivery. Each delivery gets its '
         'own crease points and ball track, and the markers are cleared when the next one starts.</div>')
    if not longs:
        html(TH.note("No long videos yet. Put one in data/clips (or upload it in “Add a delivery”) "
                     "and refresh this page."))
        return
    if source != "model":
        html(TH.note("Long videos need the trained model. Choose it under “Find the ball with” at the top.", warn=True))
        return
    vid = st.selectbox("Long video", longs, key="long_vid")
    info = P.long_info(vid)
    if info is None:
        import deliveries as DL
        n, fps = DL.video_info(P.CLIPS / f"{vid}.mp4")
        html(TH.note(f"{vid} is {mmss(n / fps)} long and hasn’t been split yet. Finding the deliveries "
                     "takes about a minute per 4 minutes of video."))
        if st.button("Find the deliveries", type="primary"):
            bar = st.progress(0.0)
            P.split_long(vid, progress=lambda f, t: bar.progress(min(f, 1.0), text=t))
            st.rerun()
        return

    dl = info["deliveries"]
    html(f'<div class="caption">{len(dl)} deliveries found in {mmss(info["frames"] / info["fps"])} of '
         f'video. Each one is also in the delivery list on the left (choose “From …” above the list) ({dl[0]["id"] if dl else ""} …).</div>')
    if "long" not in st.session_state:
        st.session_state.long = {}
    key = (vid, zones, str(model_path), info["video_mtime"])
    c1, c2 = st.columns([1, 1])
    go = c1.button(f"Analyse all {len(dl)} deliveries", type="primary")
    if c2.button("Find the deliveries again"):
        P.split_long(vid)
        st.session_state.long.pop(key, None)
        st.rerun()
    if go:
        bar = st.progress(0.0)
        results = {}
        for i, d in enumerate(dl):
            bar.progress(0.6 * i / len(dl), text=f"Delivery {i + 1} of {len(dl)}")
            results[d["id"]] = P.delivery_result(d["id"], "model", model_path, thresholds)
        video = P.tracked_long_video(vid, results, progress=lambda f: bar.progress(
            0.6 + 0.4 * f, text="Drawing every delivery on the video"))
        bar.progress(1.0, text="Done")
        st.session_state.long[key] = (results, video)

    if key not in st.session_state.long:
        html(TH.note("Press “Analyse all” to track the ball in every delivery and make the video."))
        return
    results, video = st.session_state.long[key]
    rows, measured = [], []
    for i, d in enumerate(dl):
        r = results.get(d["id"], {"note": "not analysed"})
        ok = "res" in r
        if ok:
            measured.append(r)
        rows.append({"Delivery": i + 1, "Clip": d["id"], "Starts at": mmss(d["start_s"]),
                     "Pitched (m)": round(r["distance_m"], 2) if ok else None,
                     "Length": r["length_class"] if ok else "unknown",
                     "Line (m)": round(r["line_m"], 2) if ok else None,
                     "Ball tracked": "yes" if (ok or r.get("ball")) else "no",
                     "Note": r.get("note", "")})
    df = pd.DataFrame(rows)
    html(TH.board([
        {"label": "Deliveries found", "value": str(len(dl))},
        {"label": "Ball tracked", "value": str(int((df["Ball tracked"] == "yes").sum()))},
        {"label": "Length measured", "value": str(len(measured)), "kind": "hero",
         "sub": "crease found and bounce fits"},
    ]))
    left, right = st.columns([2.2, 1])
    with left, st.container(border=True, key="screen_longvid"):
        html(TH.section("Every delivery, tracked"))
        st.video(str(video))
        html('<div class="caption">Yellow: the ball path of the current delivery. Red dot: the bounce. '
             'The label shows the length, or why it couldn’t be measured.</div>')
    with right:
        if measured:
            with st.container(border=True, key="card_longmap"):
                html(TH.section("Where they pitched"))
                html(TH.pitch_svg(measured, B.ZONE_HEX, thresholds, MODE))
    html(TH.table(df, zones=B.ZONE_HEX))
    st.download_button("Download table (CSV)", df.to_csv(index=False), f"{vid}_deliveries.csv", "text/csv")
    html(TH.note("“crease not found”: mark the crease once with 4_label_clip.bat (enter the clip name, "
                 "e.g. " + (dl[0]["id"] if dl else "") + "), then press “Analyse all” again. Replays filmed "
                 "from behind the bowler are found too, so a ball can appear twice."))


with tab_long:
    guarded(render_long)

# --------------------------------------------------------------------------- add a delivery
def render_add():
    html(TH.head("Add a delivery"))
    html(TH.section("1. Upload the clip"))
    html('<div class="caption">A short clip filmed from behind the bowler: about 1 second before '
         'release to 2 seconds after. A longer video with several deliveries works too: it appears '
         'in the “Long videos” tab.</div>')
    up = st.file_uploader("Clip (.mp4)", type=["mp4"])
    if up is not None:
        name = st.text_input("Save as", value=f"clip_{len(list(P.CLIPS.glob('*.mp4'))) + 1:03d}")
        if st.button("Save clip", type="primary"):
            dest = P.CLIPS / f"{name}.mp4"
            if dest.exists():
                st.error(f"{dest.name} already exists. Choose another name.")
            else:
                dest.write_bytes(up.getbuffer())
                st.success(f"Saved as data/clips/{dest.name}.")
    html(TH.section("2. Nothing to mark"))
    html('<div class="caption">The crease lines and the ball are found automatically. If the '
         'crease can’t be found (unusual camera angle, lines hidden), mark it once with '
         '4_label_clip.bat. Clicking the ball is only needed to measure accuracy.</div>')
    html(TH.section("3. Analyse"))
    html('<div class="caption">Refresh this page. The new delivery appears in the list on the left.</div>')


with tab_add:
    guarded(render_add)

with main:
    html(f'<div class="foot">Length zones: {B.LENGTH_SOURCE}. Ball detector: YOLO26n fine-tuned on Roboflow '
         'Universe cricket datasets (CC BY 4.0) and frames from our own clips. Final-year project, AI and Data '
         'Analysis.</div>')

# --------------------------------------------------------------------------- results next to each delivery in the list
_rows = []
for _c in in_group:
    _k = key_for(_c, source)
    _r = st.session_state.results.get(_k)
    if _r is not None and _r.get("length_class"):
        _rows.append((f"{_r['length_class']} {_r['distance_m']:.1f} m", B.ZONE_HEX.get(_r["length_class"])))
    elif _k in st.session_state.notes:
        _rows.append((st.session_state.notes[_k], None))
    else:
        _rows.append(("", None))
with rail_box:
    html(TH.rail_css(_rows))
