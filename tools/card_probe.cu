// tools/card_probe.cu - measures on the card what tools/vram_planner.py assumes about it (docs/PLAN-2GB.md):
//   the VRAM the CUDA context takes, the card's read bandwidth, pinned PCIe bandwidth both ways, and the time a
//   residual row takes to go to the card and back (the handoff each layer makes when its experts run on the host).
//
//   nvcc -O2 -arch=sm_61 -o card_probe tools/card_probe.cu && ./card_probe [device] [row_bytes]
//
// The planner's options it answers: --driver-mib, --gpu-gbs x --gpu-eff, --pcie-gbs, --sync-us.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));               \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

using Clock = std::chrono::steady_clock;

// Every thread reads 16 bytes at a time across the buffer; the XOR keeps the loads from being dropped.
__global__ void read_all(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) *out = acc;
}

// A stand-in for the card's half of a layer: one small kernel on the row that came over.
__global__ void touch(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * 0.5f + 1.0f;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double pct(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(q * v.size()))];
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    const size_t row = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 8192;   // hidden 2048 x fp32
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("card        %s, sm_%d%d, %d SMs, %.0f MiB\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.totalGlobalMem / 1048576.0);

    // 1. The context.  cudaMemGetInfo counts every process's use; nvidia-smi gives this process's own.
    CK(cudaFree(nullptr));
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("context     free after the context: %.0f of %.0f MiB (all processes)\n", free_b / 1048576.0,
                total_b / 1048576.0);
    std::fflush(stdout);
    const std::string q = "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -w " +
                          std::to_string((long)getpid()) + " | sed 's/^/context     this process: /'";
    if (std::system(q.c_str()) != 0) std::printf("context     (nvidia-smi did not list this process)\n");

    // 2. Read bandwidth over 1 GiB, or what is free minus 128 MiB.
    size_t bytes = std::min<size_t>(1ull << 30, free_b > (256ull << 20) ? free_b - (128ull << 20) : free_b / 2);
    bytes &= ~(size_t)((1 << 20) - 1);
    uint4* d = nullptr;
    unsigned* d_out = nullptr;
    CK(cudaMalloc(&d, bytes));
    CK(cudaMalloc(&d_out, sizeof(unsigned)));
    CK(cudaMemset(d, 1, bytes));
    const size_t n16 = bytes / sizeof(uint4);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    double best = 0;
    for (int blocks_per_sm : {8, 16, 32, 64}) {
        const int grid = prop.multiProcessorCount * blocks_per_sm;
        read_all<<<grid, 256>>>(d, n16, d_out);
        CK(cudaDeviceSynchronize());
        const int iters = 20;
        CK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) read_all<<<grid, 256>>>(d, n16, d_out);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::max(best, (double)bytes * iters / (ms * 1e-3) / 1e9);
    }
    std::printf("card read   %.1f GB/s over %.0f MiB (best grid)\n", best, bytes / 1048576.0);
    CK(cudaFree(d));

    // 3. Pinned PCIe bandwidth, 64 MiB copies.
    const size_t chunk = 64ull << 20;
    void *h = nullptr, *dd = nullptr;
    CK(cudaMallocHost(&h, chunk));
    CK(cudaMalloc(&dd, chunk));
    std::memset(h, 3, chunk);
    for (int dir = 0; dir < 2; ++dir) {
        const int iters = 16;
        CK(cudaMemcpy(dir ? h : dd, dir ? dd : h, chunk, dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice));
        CK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i)
            CK(cudaMemcpyAsync(dir ? h : dd, dir ? dd : h, chunk,
                               dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice));
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        std::printf("pcie %s  %.2f GB/s (pinned, 64 MiB copies)\n", dir ? "d2h" : "h2d",
                    (double)chunk * iters / (ms * 1e-3) / 1e9);
    }
    CK(cudaFree(dd));
    CK(cudaFreeHost(h));

    // 4. A residual row to the card, a kernel on it, and back, as each layer with host experts does.
    float *h_row = nullptr, *d_row = nullptr;
    CK(cudaMallocHost(&h_row, row));
    CK(cudaMalloc(&d_row, row));
    std::memset(h_row, 0, row);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const int nf = (int)(row / sizeof(float));
    std::vector<double> round, one_way;
    for (int i = 0; i < 3000; ++i) {
        auto t0 = Clock::now();
        CK(cudaMemcpyAsync(d_row, h_row, row, cudaMemcpyHostToDevice, s));
        touch<<<(nf + 255) / 256, 256, 0, s>>>(d_row, nf);
        CK(cudaMemcpyAsync(h_row, d_row, row, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        auto t1 = Clock::now();
        CK(cudaMemcpyAsync(d_row, h_row, row, cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
        auto t2 = Clock::now();
        if (i >= 200) {   // after warm-up
            round.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            one_way.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
        }
    }
    std::printf("handoff     %zu-byte row: card and back with a kernel %.1f us median (p90 %.1f); one way %.1f us "
                "median\n", row, median(round), pct(round, 0.9), median(one_way));
    std::printf("planner     --sync-us %.0f  (half a round trip: the planner counts two crossings a layer)\n",
                median(round) / 2);
    CK(cudaFreeHost(h_row));
    CK(cudaFree(d_row));
    return 0;
}
