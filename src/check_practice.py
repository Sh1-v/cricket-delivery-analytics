"""
src/check_practice.py
---------------------
Checks your clicks on the practice clip (data/practice/practice_001.mp4).
The practice clip is computer-generated, so we know exactly where the ball bounced.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bounce as B

ROOT = Path(__file__).resolve().parent.parent
ann_path = ROOT / "data" / "practice" / "practice_001.json"
truth = json.loads((ROOT / "data" / "practice" / "practice_answer.json").read_text())

if not ann_path.exists():
    print("No practice clicks found yet. Run 2_practice.bat first.")
    sys.exit(1)

ann = B.load_annotation(ann_path)
print(f"You clicked {len(ann['pitch_points'])} pitch points and the ball in {len(ann['ball'])} frames.")
try:
    res = B.analyse_clip(ann)
except ValueError as e:
    print("Could not find the bounce:", e)
    print("Tip: click the ball in EVERY frame from release until it reaches the far stumps.")
    sys.exit(1)

est = res["distance_from_stumps_m"]
true = truth["true_bounce_m"][1]
err = res["bounce_pitch_m"][1] - true
print()
print(f"  Your result : bounce {est:.2f} m from the batter's stumps")
print(f"  Right answer: bounce {true:.2f} m from the batter's stumps")
print(f"  Difference  : {abs(err):.2f} m")
print()
if abs(err) < 0.4:
    print("  GOOD - your clicking is accurate enough. Move on to real clips.")
elif abs(err) < 1.0:
    print("  OK, but a bit off. Re-check the 4 crease corners (zoom in with the magnifier).")
else:
    print("  Too far off. Most likely a pitch point was clicked in the wrong place or order.")
    print("  Delete data/practice/practice_001.json and run 2_practice.bat again.")

out = ROOT / "data" / "practice" / "practice_trajectory.png"
B.plot_trajectory(ann, res, out)
print(f"\n  Saved your trajectory plot: {out}")
