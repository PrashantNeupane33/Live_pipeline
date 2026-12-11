#!/usr/bin/env python3
"""
Visualizer — simulates the host system.

Connects to the Processor as a TCP client. Drives the whole pipeline: it
requests a frame, and as soon as it's ready for the next one, requests again
(free-running, paced only by how fast this loop + render can go — matches
the "processor/producer run as fast as consumer can handle" design).

On EOF: stops requesting new frames, but keeps the Open3D window's event
loop running so the window stays open and responsive, showing the last
received frame frozen in place. Does not crash, does not close the window.

usage: python3 visualizer_live.py <processor_host> <processor_port> [--point-size 2] [--min-size 1]
"""
import argparse
import colorsys
import socket
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import protocol as proto  # noqa: E402

OUT_COLS = 5  # x,y,z,v,cluster_id


def connect_with_retry(host, port, retries=20):
    for attempt in range(retries):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((host, port))
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return s
        except ConnectionRefusedError:
            print(f"  waiting for processor at {host}:{port} (attempt {attempt+1}/{retries})...")
            time.sleep(1)
    raise SystemExit("could not connect to processor after retries")


def cluster_colors(labels, min_size):
    """Same scheme as the existing visualize.py: golden-ratio hue stepping, small clusters greyed out."""
    ids, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    palette = np.empty((len(ids), 3))
    for k in range(len(ids)):
        h = (k * 0.61803398875) % 1.0
        s = (0.95, 0.75, 0.55)[k % 3]
        v = (1.00, 0.85)[k % 2]
        palette[k] = colorsys.hsv_to_rgb(h, s, v)
    palette[cnt < min_size] = 0.35
    return palette[inv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("port", type=int)
    ap.add_argument("--point-size", type=float, default=2.0)
    ap.add_argument("--min-size", type=int, default=1,
                     help="clusters with fewer points are drawn dark grey (default 1 = color everything)")
    args = ap.parse_args()

    sock = connect_with_retry(args.host, args.port)
    print("Connected to processor.")

    vis = o3d.visualization.Visualizer()
    vis.create_window("Live Clustered LiDAR Feed", width=1600, height=900)
    pcd = o3d.geometry.PointCloud()
    geometry_added = False

    opt = vis.get_render_option()
    opt.background_color = np.array([0.0, 0.0, 0.0])
    opt.point_size = args.point_size

    eof = False
    n_frames_shown = 0

    try:
        while True:
            if not eof:
                proto.send_request(sock)
                is_eof, frame_id, data = proto.recv_response(sock, OUT_COLS)

                if is_eof:
                    eof = True
                    print(f"EOF received after {n_frames_shown} frames — "
                          f"freezing on last frame, window stays open.")
                else:
                    points = data[:, :3].astype(np.float64)
                    labels = data[:, 4].astype(np.int64)
                    colors = cluster_colors(labels, args.min_size)

                    pcd.points = o3d.utility.Vector3dVector(points)
                    pcd.colors = o3d.utility.Vector3dVector(colors)

                    if not geometry_added:
                        vis.add_geometry(pcd)
                        ctl = vis.get_view_control()
                        ctl.set_front([-1.0, 0.0, 0.3])
                        ctl.set_lookat(points.mean(axis=0).tolist())
                        ctl.set_up([0.0, 0.0, 1.0])
                        ctl.set_zoom(0.25)
                        geometry_added = True
                    else:
                        vis.update_geometry(pcd)

                    n_frames_shown += 1
                    n_clusters = int(labels.max()) + 1 if len(labels) else 0
                    print(f"  frame {frame_id}: {len(points)} points, {n_clusters} clusters")

            # Keep the window alive and responsive whether or not we're
            # still pulling new frames — this is what makes EOF a freeze
            # instead of a dead/closed window.
            if not vis.poll_events():
                print("Window closed by user.")
                break
            vis.update_renderer()

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        vis.destroy_window()
        sock.close()


if __name__ == "__main__":
    main()
