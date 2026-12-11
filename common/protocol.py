"""
Shared wire protocol for the live pipeline (Producer <-> Processor <-> Visualizer).

Request (client -> server), 1 byte:
    0x01 = REQ_FRAME

Response (server -> client):
    [status: uint8]      0x00 = OK, 0x01 = EOF
    -- if OK --
    [frame_id: uint32 LE]
    [n_points: uint32 LE]
    [payload: n_points * n_cols * float32 LE]   (row-major, n_cols known per-hop)

All multi-byte fields are little-endian, matching the existing .npy / main.cpp
convention in this project. A socket is used for exactly one logical stream
(one producer<->processor connection, one processor<->visualizer connection).
"""
import socket
import struct
import numpy as np

REQ_FRAME = 0x01

STATUS_OK = 0x00
STATUS_EOF = 0x01


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes or raise ConnectionError on early close."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:], n - got)
        if chunk == 0:
            raise ConnectionError(f"peer closed connection ({got}/{n} bytes received)")
        got += chunk
    return bytes(buf)


def send_request(sock: socket.socket) -> None:
    sock.sendall(bytes([REQ_FRAME]))


def recv_request(sock: socket.socket) -> None:
    """Server side: block until a REQ_FRAME byte arrives."""
    b = recv_exact(sock, 1)
    if b[0] != REQ_FRAME:
        raise ValueError(f"unexpected request byte: {b[0]:#x}")


def send_eof(sock: socket.socket) -> None:
    sock.sendall(bytes([STATUS_EOF]))


def send_frame(sock: socket.socket, frame_id: int, data: np.ndarray) -> None:
    """data: float32 array, shape (n_points, n_cols), row-major (C order)."""
    assert data.dtype == np.float32, f"expected float32, got {data.dtype}"
    assert data.ndim == 2, f"expected 2D array, got shape {data.shape}"
    n_points = data.shape[0]
    header = bytes([STATUS_OK]) + struct.pack("<II", frame_id, n_points)
    payload = np.ascontiguousarray(data, dtype=np.float32).tobytes()
    sock.sendall(header + payload)


def recv_response(sock: socket.socket, n_cols: int):
    """
    Returns (eof: bool, frame_id: int|None, data: np.ndarray|None).
    data has shape (n_points, n_cols), dtype float32.
    """
    status = recv_exact(sock, 1)[0]
    if status == STATUS_EOF:
        return True, None, None
    if status != STATUS_OK:
        raise ValueError(f"unexpected status byte: {status:#x}")

    header = recv_exact(sock, 8)
    frame_id, n_points = struct.unpack("<II", header)

    n_bytes = n_points * n_cols * 4
    payload = recv_exact(sock, n_bytes)
    data = np.frombuffer(payload, dtype="<f4").reshape(n_points, n_cols)
    return False, frame_id, data
