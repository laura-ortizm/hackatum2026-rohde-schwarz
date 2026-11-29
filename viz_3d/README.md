# 6DOF viewer

```bash
export HACKATUM_DATA=/Users/estebanochoa/Projects/dataset_extracted
.venv/bin/python -m pip install -r viz_3d/requirements.txt --upgrade-strategy only-if-needed
.venv/bin/python viz_3d/server.py
```

Open http://127.0.0.1:8765 . Cached sequences play immediately. For a new sequence, drop a `.zip` or paste a folder path and press **Run Tracking & 3D Reconstruction**.

Precompute: `.venv/bin/python viz_3d/reconstruct.py --sequence seq10`

Pitch clip: `.venv/bin/python viz_3d/render_side_by_side.py --sequence seq10`
