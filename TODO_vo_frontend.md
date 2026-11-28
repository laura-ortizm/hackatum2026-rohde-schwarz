# TODO – VO front-end improvements (owner: Esteban)

Target file: `vo_challenge/vo_engine.py`. Bundle adjustment and PnP refinement are handled by Varvara + Carles – don't touch those.

## 1. Sub-pixel stereo (most important)
In `_stereo_features`, the disparity is computed from the rounded `x, y = map(int, corner)`, but the stored pixel is the unrounded `corner`.
That is up to 1 px disparity error ≈ 5 cm depth error at 1 m (δZ ≈ Z²/(fx·b)·δd, fx = 370, b = 0.05 m).
Fix: refine corners with `cv2.cornerSubPix` and compute disparity from the exact x.
Better: match left→right with `cv2.calcOpticalFlowPyrLK` (sub-pixel by construction), keep the same-row check (|Δy| < ~1 px).

## 2. Keyframes
Every frame is tracked against the previous one, so small motions are measured badly and errors chain up.
Track against a keyframe; switch keyframe only when motion is large enough or the number of tracks drops.

## 3. Use the shared evaluator (official metric)
`vo_challenge/evaluation.py` reports RMSE and aligns orientation with the position rotation – not the official metric.
Use `code/evaluate.py` (mean error, independent orientation alignment – replica of the organisers' description):
```
mkdir -p out/<method>
cp vo_challenge/output/seqXX/trajectory.txt out/<method>/seqXX.txt   # for seq01..seq10
python code/evaluate.py out/<method>
```
Data is found automatically in `data/` or `vo_challenge/data/dataset_extracted/` (or set `HACKATUM_DATA`).

## 4. Cleanup
`vo_challenge/kalman_filter.py` is empty and we are not using a Kalman filter → delete it.

After each change: run seq01–10 and add a line to `RESULTS.md` (method | settings | pos mm | ori deg).
