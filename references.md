# References

## Cricket and ball tracking
- Wikipedia, "Hawk-Eye". https://en.wikipedia.org/wiki/Hawk-Eye
- Wikipedia, "Decision Review System". https://en.wikipedia.org/wiki/Decision_Review_System
- ESPNcricinfo, "Keeping a close eye on things". https://www.espncricinfo.com/story/keeping-a-close-eye-on-things-136222
- NHSJS (2026), "Does 'Good Length Outside Off' Really Work? A Ball-Tracking Study of Wickets in the IPL". https://nhsjs.com/?p=45883 (source of our approximate length zones)
- MCC, The Laws of Cricket (pitch and crease dimensions). https://www.lords.org/mcc/the-laws

## Methods
- R. Hartley and A. Zisserman (2004), *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press. (homography)
- M. A. Fischler and R. C. Bolles (1981), "Random Sample Consensus". *Communications of the ACM* 24(6). (RANSAC)
- E. Rublee, V. Rabaud, K. Konolige and G. Bradski (2011), "ORB: an efficient alternative to SIFT or SURF". ICCV. (camera-motion correction)

## Tools and data
- Ultralytics YOLO documentation. https://docs.ultralytics.com
- Roboflow Universe, "Cricket Dataset" (cricket-ball-tracking-dataset/cricket-dataset-z2wkt) and "cricket-vids" (CC BY 4.0). https://universe.roboflow.com
- Roboflow, Sports (Football AI), the tutorial that inspired this project. https://github.com/roboflow/sports
- Video clips: TV broadcast highlights from YouTube, used for study only and not redistributed.

## Pitch dimensions used in `src/bounce.py` (MCC Laws 6–8)
- 22 yards (20.12 m) between the two sets of stumps.
- Popping crease 4 ft (1.22 m) in front of the stumps.
- Return creases 4 ft 4 in (1.32 m) either side of the middle stump line.
- Pitch width 10 ft (3.05 m).
