# Results on seq01–seq10

Mean error over seq01–10 (`python code/evaluate.py out/<method>`). Lower is better.

| Method | Who | Settings / notes | Pos (mm) | Ori (deg) |
|---|---|---|---|---|
| gyro | Carles | gyro-only orientation, position = 0 (safety net) | 144.04 | 0.364 |
| esteban_stereo_boost_v1 | Esteban | keyframes + local map, sub-pixel stereo, gyro guidance, LM refine on | 2.37 | 0.215 |
