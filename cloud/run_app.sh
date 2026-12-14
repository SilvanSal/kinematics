#!/usr/bin/env bash
# Start the app on a cloud machine, reachable from your browser (RunPod: expose HTTP port 8765 in the pod settings,
# then open the pod's "Connect -> HTTP 8765" link).
cd "$(dirname "$0")/.." && MA_HOST=0.0.0.0 .venv/bin/python -m ma.app
