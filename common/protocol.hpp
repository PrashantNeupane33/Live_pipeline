#pragma once
// Mirrors common/protocol.py — must stay byte-for-byte compatible with it.
//
// Request (client -> server), 1 byte:
//     0x01 = REQ_FRAME
//
// Response (server -> client):
//     [status: uint8]      0x00 = OK, 0x01 = EOF
//     -- if OK --
//     [frame_id: uint32 LE]
//     [n_points: uint32 LE]
//     [payload: n_points * n_cols * float32 LE]
//
// This file assumes a little-endian host (x86_64, aarch64) — true for all
// realistic dev/deployment targets here; no byte-swapping is performed.

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/socket.h>
#include <unistd.h>

namespace proto {

constexpr uint8_t REQ_FRAME = 0x01;
constexpr uint8_t STATUS_OK = 0x00;
constexpr uint8_t STATUS_EOF = 0x01;

// Reads exactly n bytes or throws on early close / error.
inline void recvExact(int fd, void* buf, size_t n) {
    uint8_t* p = reinterpret_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r == 0) throw std::runtime_error("peer closed connection (" + std::to_string(got) + "/" + std::to_string(n) + " bytes)");
        if (r < 0) throw std::runtime_error("recv() failed: " + std::string(strerror(errno)));
        got += (size_t)r;
    }
}

// Writes exactly n bytes or throws.
inline void sendExact(int fd, const void* buf, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = send(fd, p + sent, n - sent, 0);
        if (r < 0) throw std::runtime_error("send() failed: " + std::string(strerror(errno)));
        sent += (size_t)r;
    }
}

inline void sendRequest(int fd) {
    uint8_t b = REQ_FRAME;
    sendExact(fd, &b, 1);
}

// Server side: block until a REQ_FRAME byte arrives.
inline void recvRequest(int fd) {
    uint8_t b;
    recvExact(fd, &b, 1);
    if (b != REQ_FRAME) throw std::runtime_error("unexpected request byte: " + std::to_string((int)b));
}

inline void sendEof(int fd) {
    uint8_t b = STATUS_EOF;
    sendExact(fd, &b, 1);
}

// data: row-major, n_points * n_cols floats.
inline void sendFrame(int fd, uint32_t frame_id, const std::vector<float>& data, uint32_t n_points) {
    uint8_t status = STATUS_OK;
    sendExact(fd, &status, 1);
    uint32_t hdr[2] = {frame_id, n_points};
    sendExact(fd, hdr, sizeof(hdr));
    sendExact(fd, data.data(), data.size() * sizeof(float));
}

struct Response {
    bool eof = false;
    uint32_t frame_id = 0;
    uint32_t n_points = 0;
    std::vector<float> data; // n_points * n_cols, row-major
};

inline Response recvResponse(int fd, uint32_t n_cols) {
    Response resp;
    uint8_t status;
    recvExact(fd, &status, 1);
    if (status == STATUS_EOF) {
        resp.eof = true;
        return resp;
    }
    if (status != STATUS_OK)
        throw std::runtime_error("unexpected status byte: " + std::to_string((int)status));

    uint32_t hdr[2];
    recvExact(fd, hdr, sizeof(hdr));
    resp.frame_id = hdr[0];
    resp.n_points = hdr[1];

    resp.data.resize((size_t)resp.n_points * n_cols);
    if (!resp.data.empty())
        recvExact(fd, resp.data.data(), resp.data.size() * sizeof(float));
    return resp;
}

} // namespace proto
