"""GLOBAL BUNDLE ADJUSTMENT  (owner: Math)

Goal: refine all camera poses (and 3D points) of a sequence at once.

Input:
  - initial poses: out/<method>/seqXX.txt (any method)
  - tracks: observations (frame, point_id, u_left, v_left, u_right) from vo_stereo.py
Model (images are rectified):
  left:  u = fx*X/Z + cx,  v = fy*Y/Z + cy        (X,Y,Z = point in left camera frame)
  right: same with X - baseline
Minimise reprojection error with scipy.optimize.least_squares (sparse jac, robust loss).

First test: take seq01 reference poses, add noise, check BA brings them back.

Output: out/ba_<method>/seqXX.txt
"""

# TODO
