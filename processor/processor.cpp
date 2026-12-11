// Processor — simulates the FPGA.
//
// Connects OUT to the Producer (client) and listens FOR the Visualizer
// (server). On each request from the Visualizer, pulls one frame from the
// Producer, runs voxelVelocityCluster on it, and forwards the labeled frame.
//
// Once the Producer reports EOF, the Processor stops contacting the
// Producer entirely and just answers EOF to the Visualizer forever after
// (no crash, no re-fetch, no restart).
//
// usage: processor <producer_host> <producer_port> <listen_port> [res_x res_y res_z vel_thresh]

#include <iostream>
#include <string>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <algorithm>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <unistd.h>

#include "cluster.h"
#include "../common/protocol.hpp"

namespace {

constexpr uint32_t IN_COLS = 4;  // x,y,z,v  (from Producer)
constexpr uint32_t OUT_COLS = 5; // x,y,z,v,cluster_id (to Visualizer)

int connectToProducer(const std::string& host, int port, int retries = 20) {
    for (int attempt = 0; attempt < retries; ++attempt) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) throw std::runtime_error("socket() failed");

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            // allow hostnames too
            hostent* he = gethostbyname(host.c_str());
            if (!he) { close(fd); throw std::runtime_error("cannot resolve host: " + host); }
            std::memcpy(&addr.sin_addr, he->h_addr_list[0], (size_t)he->h_length);
        }

        if (connect(fd, (sockaddr*)&addr, sizeof(addr)) == 0) {
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            return fd;
        }
        close(fd);
        std::cerr << "  waiting for producer at " << host << ":" << port
                  << " (attempt " << (attempt + 1) << "/" << retries << ")...\n";
        sleep(1);
    }
    throw std::runtime_error("could not connect to producer after retries");
}

int listenFor(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket() failed");

    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);

    if (bind(fd, (sockaddr*)&addr, sizeof(addr)) < 0)
        throw std::runtime_error("bind() failed on port " + std::to_string(port) + ": " + strerror(errno));
    if (listen(fd, 1) < 0)
        throw std::runtime_error("listen() failed: " + std::string(strerror(errno)));

    return fd;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN); // handle peer disconnects as errno, not a crash

    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <producer_host> <producer_port> <listen_port> [res_x res_y res_z vel_thresh]\n";
        return 1;
    }

    std::string producer_host = argv[1];
    int producer_port = std::atoi(argv[2]);
    int listen_port = std::atoi(argv[3]);

    ClusterParams params;
    if (argc >= 8) {
        params.res_x = (float)std::atof(argv[4]);
        params.res_y = (float)std::atof(argv[5]);
        params.res_z = (float)std::atof(argv[6]);
        params.velocity_threshold = (float)std::atof(argv[7]);
    }

    std::cout << "Connecting to producer at " << producer_host << ":" << producer_port << " ...\n";
    int producer_fd = connectToProducer(producer_host, producer_port);
    std::cout << "Connected to producer.\n";

    std::cout << "Listening for visualizer on :" << listen_port << " ...\n";
    int listen_fd = listenFor(listen_port);

    sockaddr_in viz_addr{};
    socklen_t viz_len = sizeof(viz_addr);
    int viz_fd = accept(listen_fd, (sockaddr*)&viz_addr, &viz_len);
    if (viz_fd < 0) throw std::runtime_error("accept() failed: " + std::string(strerror(errno)));
    {
        int one = 1;
        setsockopt(viz_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }
    std::cout << "Visualizer connected.\n";

    bool producer_eof = false;
    uint32_t frames_processed = 0;

    while (true) {
        try {
            proto::recvRequest(viz_fd);
        } catch (const std::exception& e) {
            std::cout << "Visualizer disconnected: " << e.what() << "\n";
            break;
        }

        if (producer_eof) {
            // Producer is exhausted — keep answering EOF forever, never
            // touch the producer socket again, never crash.
            proto::sendEof(viz_fd);
            continue;
        }

        try {
            proto::sendRequest(producer_fd);
        } catch (const std::exception& e) {
            std::cerr << "ERROR: failed to request frame from producer: " << e.what() << "\n";
            producer_eof = true; // treat producer loss like EOF: freeze, don't crash
            proto::sendEof(viz_fd);
            continue;
        }

        proto::Response resp;
        try {
            resp = proto::recvResponse(producer_fd, IN_COLS);
        } catch (const std::exception& e) {
            std::cerr << "ERROR: failed to read frame from producer: " << e.what() << "\n";
            producer_eof = true;
            proto::sendEof(viz_fd);
            continue;
        }

        if (resp.eof) {
            std::cout << "Producer reported EOF after " << frames_processed
                      << " frames. Freezing — will answer EOF to visualizer from now on.\n";
            producer_eof = true;
            proto::sendEof(viz_fd);
            continue;
        }

        // resp.data is n_points * IN_COLS (x,y,z,v)
        std::vector<Point4D> points(resp.n_points);
        for (uint32_t i = 0; i < resp.n_points; ++i) {
            points[i].x = resp.data[i * IN_COLS + 0];
            points[i].y = resp.data[i * IN_COLS + 1];
            points[i].z = resp.data[i * IN_COLS + 2];
            points[i].v = resp.data[i * IN_COLS + 3];
        }

        std::vector<int> labels = voxelVelocityCluster(points, params);

        std::vector<float> out(resp.n_points * OUT_COLS);
        for (uint32_t i = 0; i < resp.n_points; ++i) {
            out[i * OUT_COLS + 0] = points[i].x;
            out[i * OUT_COLS + 1] = points[i].y;
            out[i * OUT_COLS + 2] = points[i].z;
            out[i * OUT_COLS + 3] = points[i].v;
            out[i * OUT_COLS + 4] = (float)labels[i];
        }

        proto::sendFrame(viz_fd, resp.frame_id, out, resp.n_points);
        frames_processed++;

        int n_clusters = labels.empty() ? 0 : (*std::max_element(labels.begin(), labels.end()) + 1);
        std::cout << "  frame " << resp.frame_id << ": " << resp.n_points
                  << " points -> " << n_clusters << " clusters\n";
    }

    close(viz_fd);
    close(listen_fd);
    close(producer_fd);
    return 0;
}
