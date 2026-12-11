#!/usr/bin/env python3
"""
Producer — simulates the LiDAR sensor.

Loads every .npy frame in a directory (sorted by filename) into memory at
startup, converting spherical {azimuth, elevation, range, velocity, valid}
format to flat float32 (x,y,z,v) using the same logic as prepare.py. Then
listens on a TCP port and serves one frame per REQ_FRAME request, in order.

After the last frame has been served, every subsequent request gets EOF
(the producer does not loop and does not crash — downstream is expected to
stop requesting and freeze on its last good frame).

usage: python3 producer.py <data_dir> [--port 5001]
"""
from __future__ import annotations
import argparse
import socket
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import protocol as proto  # noqa: E402

N_COLS = 4  # x, y, z, v


def load_xyzv(path: Path) -> np.ndarray:
    """Same conversion as prepare.py's load_xyzv, returns Nx4 float32."""
    a = np.load(path)
    need = {"azimuth", "elevation", "range", "velocity", "valid"}
    if a.dtype.names is None or not need <= set(a.dtype.names):
        raise ValueError(f"{path}: unexpected format, need fields {need}, got {a.dtype}")
    keep = np.flatnonzero(a["valid"] & (a["range"] > 0) & np.isfinite(a["range"]))
    s = a[keep]
    az, el, r = np.deg2rad(s["azimuth"]), np.deg2rad(s["elevation"]), s["range"]
    xyzv = np.column_stack([
        r * np.cos(el) * np.cos(az),
        r * np.cos(el) * np.sin(az),
        r * np.sin(el),
        s["velocity"],
    ]).astype(np.float32)
    return xyzv


def load_all_frames(data_dir: Path) -> list[np.ndarray]:
    files = sorted(data_dir.glob("*.npy"))
    if not files:
        raise SystemExit(f"no .npy files found in {data_dir}")
    frames = []
    for f in files:
        xyzv = load_xyzv(f)
        frames.append(xyzv)
        print(f"  loaded {f.name}: {xyzv.shape[0]} points")
    return frames


def serve(frames: list[np.ndarray], port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"Producer listening on :{port} ...")

    conn, addr = srv.accept()
    print(f"Processor connected from {addr}")

    frame_idx = 0
    n_frames = len(frames)
    try:
        with conn:
            while True:
                try:
                    proto.recv_request(conn)
                except ConnectionError:
                    print("Processor disconnected.")
                    break

                if frame_idx < n_frames:
                    proto.send_frame(conn, frame_idx, frames[frame_idx])
                    print(f"  served frame {frame_idx} ({frames[frame_idx].shape[0]} points)")
                    frame_idx += 1
                else:
                    proto.send_eof(conn)
                    # Deliberately keep serving EOF forever on further requests
                    # rather than looping back to frame 0 or closing — the
                    # pipeline should freeze downstream, not crash or restart.
    finally:
        srv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--port", type=int, default=5001)
    args = ap.parse_args()

    print(f"Loading frames from {args.data_dir} ...")
    frames = load_all_frames(args.data_dir)
    print(f"Loaded {len(frames)} frames total.\n")

    serve(frames, args.port)


if __name__ == "__main__":
    main()
