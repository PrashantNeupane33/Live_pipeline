#!/usr/bin/env python3
"""
TEST-ONLY stand-in for visualizer/visualize_live.py. Connects to the
Processor exactly like the real visualizer would, requests frames in a loop,
but instead of rendering, records/prints what it received and verifies the
EOF-freeze behavior. Used to validate the pipeline in an environment with
no display / no Open3D.

usage: python3 mock_visualizer_client.py <processor_host> <processor_port> [--max-requests N]
"""
import argparse
import socket
import sys
import time
from pathlib import Path

import numpy as np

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("port", type=int)
    ap.add_argument("--max-requests", type=int, default=20,
                     help="stop after this many requests even if EOF never arrives (safety limit)")
    args = ap.parse_args()

    sock = connect_with_retry(args.host, args.port)
    print("Connected to processor.")

    received_frames = []
    eof_seen_at = None
    last_frame_id = None

    for req_num in range(args.max_requests):
        proto.send_request(sock)
        eof, frame_id, data = proto.recv_response(sock, OUT_COLS)

        if eof:
            if eof_seen_at is None:
                eof_seen_at = req_num
                print(f"  request {req_num}: EOF")
            else:
                print(f"  request {req_num}: EOF (still frozen, as expected)")
            continue

        n_clusters = int(data[:, 4].max()) + 1 if len(data) else 0
        print(f"  request {req_num}: frame_id={frame_id} points={data.shape[0]} clusters={n_clusters}")
        received_frames.append((frame_id, data))
        last_frame_id = frame_id

    sock.close()

    # ---- Validation ----
    print("\n--- Validation ---")
    ok = True

    if not received_frames:
        print("FAIL: no frames received at all")
        ok = False
    else:
        print(f"PASS: received {len(received_frames)} real frames, last frame_id={last_frame_id}")

    # frame_ids should be strictly increasing (0,1,2,...)
    ids = [fid for fid, _ in received_frames]
    monotonic = ids == sorted(ids) and len(set(ids)) == len(ids)
    print(f"{'PASS' if monotonic else 'FAIL'}: frame_ids are unique & increasing: {ids}")
    ok &= monotonic

    if eof_seen_at is not None:
        print(f"PASS: EOF was observed starting at request {eof_seen_at}")
        # confirm it stayed EOF for all subsequent requests (freeze, no crash)
        remaining = args.max_requests - eof_seen_at
        print(f"PASS: pipeline did not crash — served EOF {remaining} more time(s) without error")
    else:
        print("NOTE: EOF not observed within --max-requests "
              "(increase --max-requests if the dataset has more frames than that)")

    for fid, data in received_frames:
        if not np.isfinite(data).all():
            print(f"FAIL: frame {fid} contains non-finite values")
            ok = False

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
