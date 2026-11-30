// A CUDA job the scheduler can run: it computes on its GPU, reports progress, checkpoints, stops and
// resumes with the file protocol of docs/real-backend.md (no Python, no signals).
//
// The work is real: a 2-D heat equation (Jacobi steps on an N x N grid with one hot edge). A checkpoint
// holds the grid, the step and the time used, in one file written whole or not at all. The result does
// not depend on interruptions: N steps in one go and N steps over ten restarts give the same checksum.
//
//   environment: GPUSCHED_JOB_DIR, GPUSCHED_SECONDS (run for this long), CUDA_VISIBLE_DEVICES
//   gpujob [--size N] [--steps K] [--ckpt-every S]
// With --steps the job ends after K steps, not after GPUSCHED_SECONDS. --ckpt-every S also saves every
// S seconds, so a killed job loses at most that. Exit codes: 0 done, 3 stopped by the scheduler, else error.
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>

#include "../common.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr int STOPPED = 3;

__global__ void jacobi(const float* __restrict__ in, float* __restrict__ out, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= n || y >= n) return;
    int i = y * n + x;
    if (x == 0 || y == 0 || x == n - 1 || y == n - 1) out[i] = in[i];  // fixed border
    else out[i] = 0.25f * ((in[i - 1] + in[i + 1]) + (in[i - n] + in[i + n]));
}

struct Header {
    char magic[8];
    int32_t n, version;
    int64_t step, bytes;
    double seconds;
    uint64_t hash;
};

static uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        h = (h ^ b) * 1099511628211ull;
    }
    return h;
}

// Rename over the old file. On Windows this fails while somebody reads it, so try a few times.
static bool replace(const fs::path& tmp, const fs::path& to, int tries) {
    std::error_code e;
    for (; tries > 0; --tries) {
        fs::rename(tmp, to, e);
        if (!e) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

struct Job {
    fs::path dir;
    int n = 2048;
    int64_t step = 0, steps = 0;
    double seconds = 0, total = 60, saved = 0;  // saved = progress in the last checkpoint

    double progress() const {
        double p = steps ? (double)step / steps : (total > 0 ? seconds / total : 1.0);
        return p < 1.0 ? p : 1.0;
    }

    void report_progress(const char* state, bool must = false) const {
        fs::path tmp = dir / "progress.json.tmp";
        {
            std::ofstream f(tmp, std::ios::trunc);
            char line[160];
            std::snprintf(line, sizeof line, "{\"progress\": %.6f, \"ckpt\": %.6f, \"state\": \"%s\", \"step\": %lld}",
                          progress(), saved, state, (long long)step);
            f << line;
        }
        replace(tmp, dir / "progress.json", must ? 100 : 1);  // a skipped report is followed by the next one
    }

    bool save(const std::vector<float>& grid) {
        Header h{};
        std::memcpy(h.magic, "GPUJOB1", 8);
        h.n = n;
        h.version = 1;
        h.step = step;
        h.bytes = (int64_t)(grid.size() * sizeof(float));
        h.seconds = seconds;
        h.hash = fnv(grid);
        fs::path tmp = dir / "checkpoint.bin.tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(&h), sizeof h);
            f.write(reinterpret_cast<const char*>(grid.data()), h.bytes);
            f.flush();
            if (!f) return false;  // disk full: keep the old checkpoint
        }
        if (!replace(tmp, dir / "checkpoint.bin", 100)) return false;
        saved = progress();
        return true;
    }

    // 1 = resumed, 0 = no checkpoint, -1 = the checkpoint cannot be used
    int load(std::vector<float>& grid) {
        std::ifstream f(dir / "checkpoint.bin", std::ios::binary);
        if (!f) return 0;
        Header h{};
        f.read(reinterpret_cast<char*>(&h), sizeof h);
        if (!f || std::memcmp(h.magic, "GPUJOB1", 8) || h.version != 1 || h.n != n || h.step < 0 ||
            h.bytes != (int64_t)(grid.size() * sizeof(float)))
            return -1;
        f.read(reinterpret_cast<char*>(grid.data()), h.bytes);
        if (!f || fnv(grid) != h.hash) return -1;
        step = h.step;
        seconds = h.seconds;
        saved = progress();
        return 1;
    }

    // The scheduler's request, if there is one. The file is deleted only once it has been read, and an
    // empty one is left for the next look: its writer has not finished.
    std::string request() const {
        fs::path p = dir / "control";
        std::string cmd;
        {
            std::ifstream f(p);
            if (!f) return "";
            f >> cmd;
        }
        if (!cmd.empty()) {
            std::error_code e;
            fs::remove(p, e);
        }
        return cmd;
    }
};

static bool number(const char* s, double lo, double hi, double& out) {
    char* end = nullptr;
    out = std::strtod(s, &end);
    return end != s && *end == 0 && out >= lo && out <= hi;
}

int main(int argc, char** argv) {
    Job job;
    double every = 0, v;
    const char* d = std::getenv("GPUSCHED_JOB_DIR");
    job.dir = d ? d : ".";
    if (const char* s = std::getenv("GPUSCHED_SECONDS")) {
        if (!number(s, 0, 1e9, v)) { std::fprintf(stderr, "bad GPUSCHED_SECONDS\n"); return 2; }
        job.total = v;
    }
    for (int i = 1; i < argc; i += 2) {
        std::string a = argv[i];
        bool ok = i + 1 < argc;
        if (ok && a == "--size") { ok = number(argv[i + 1], 3, 16384, v); job.n = (int)v; }
        else if (ok && a == "--steps") { ok = number(argv[i + 1], 1, 1e12, v); job.steps = (int64_t)v; }
        else if (ok && a == "--ckpt-every") { ok = number(argv[i + 1], 0, 1e6, v); every = v; }
        else ok = false;
        if (!ok) {
            std::fprintf(stderr, "usage: gpujob [--size N] [--steps K] [--ckpt-every SECONDS]\n");
            return 2;
        }
    }
    // CUDA_VISIBLE_DEVICES makes the pod's GPUs devices 0, 1, ...; this job uses the first one.
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int n = job.n;
    std::vector<float> grid((size_t)n * n, 0.f);
    const int loaded = job.load(grid);
    if (loaded < 0) {
        std::fprintf(stderr, "checkpoint.bin is damaged or from a job of another size: not starting over it\n");
        return 4;
    }
    if (!loaded)
        for (int x = 0; x < n; ++x) grid[x] = 100.f;  // the hot edge
    DeviceArray<float> a(grid), b((size_t)n * n);
    float *cur = a.p, *next = b.p;
    std::printf("gpujob on %s: %d x %d, %s at step %lld\n", prop.name, n, n, loaded ? "resumed" : "starting",
                (long long)job.step);
    std::fflush(stdout);

    const dim3 block(32, 8), g((n + 31) / 32, (n + 7) / 8);
    auto fetch = [&] { CUDA_CHECK(cudaMemcpy(grid.data(), cur, grid.size() * sizeof(float), cudaMemcpyDeviceToHost)); };
    auto finished = [&] { return job.steps ? job.step >= job.steps : job.seconds >= job.total; };
    int64_t batch = 1;  // steps per look at the control file, adapted to about 0.1 s
    auto last_report = Clock::now() - std::chrono::hours(1), last_save = Clock::now(), prev = Clock::now();
    while (!finished()) {
        int64_t k = job.steps && job.steps - job.step < batch ? job.steps - job.step : batch;
        auto t0 = Clock::now();
        for (int64_t i = 0; i < k; ++i) {
            LAUNCH(jacobi, g, block, 0)(cur, next, n);
            std::swap(cur, next);
        }
        CUDA_SYNC();
        auto now = Clock::now();
        double took = std::chrono::duration<double>(now - t0).count();
        job.step += k;
        job.seconds += std::chrono::duration<double>(now - prev).count();
        prev = now;
        if (took < 0.05 && batch < 4096) batch *= 2;
        else if (took > 0.2 && batch > 1) batch /= 2;

        const std::string cmd = job.request();
        const bool due = every > 0 && std::chrono::duration<double>(now - last_save).count() >= every;
        if (cmd == "checkpoint" || cmd == "stop" || due) {
            fetch();
            bool ok = job.save(grid);
            last_save = Clock::now();
            if (!ok) {
                std::fprintf(stderr, "could not write the checkpoint: keeping the previous one\n");
                if (cmd == "stop") return 5;  // a failure, so the scheduler restarts from the old one
            }
            if (cmd == "stop") {
                job.report_progress("stopped", true);
                std::printf("stopped at step %lld\n", (long long)job.step);
                return STOPPED;
            }
        }
        if (std::chrono::duration<double>(now - last_report).count() >= 0.5) {
            job.report_progress("running");
            last_report = now;
        }
    }
    fetch();
    job.report_progress("done", true);
    std::printf("done: %lld steps, checksum %016llx\n", (long long)job.step, (unsigned long long)fnv(grid));
    return 0;
}
