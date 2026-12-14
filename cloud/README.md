# Running the analysis on a rented GPU (RunPod)

Your laptop GPU (8 GB) works, but long clips are slow. A rented RTX 4090 (24 GB) costs about $0.35-0.90 per hour
(RunPod Community / Vast.ai, Dec 2026) and analyses a 10-20 s clip in a few minutes: **a few cents per clip**.

## Once
1. Create an account on runpod.io and add a few dollars of credit (you do this yourself).
2. Hugging Face: create an access token (Settings -> Access Tokens, "read") on the account that has SAM 3D Body access.
3. Deploy a pod: template **"RunPod PyTorch"**, GPU **RTX 4090** (or any 24 GB card), container disk 40 GB, volume 40 GB,
   expose **HTTP port 8765**.
4. Open the pod's web terminal and run:
   ```
   HF_TOKEN=hf_xxx bash <(curl -sL https://raw.githubusercontent.com/SilvanSal/kinematics/main/cloud/setup_runpod.sh)
   ```
   (about 10-15 minutes; everything goes to `~/kinematics` on the volume, so it survives pod restarts).

## Each time
```
cd ~/kinematics && ./cloud/run_app.sh
```
Open the pod's **Connect -> HTTP 8765** link: it is the same app as on your laptop. Stop the pod when you are done
(billing is per second; a stopped pod with a volume costs a few cents per day for the storage).

## Getting results onto the laptop
The finished clip is `viewer/data/<clip>.json` plus `out/<clip>/` on the pod. Download them (pod file browser or
`runpodctl send`), put them into the same folders on the laptop, and the clip appears in the local viewer.

Status: written 2026-12-14, **not yet tested on a real pod**: watch the setup output for errors.
