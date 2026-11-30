// CPU backend: simulate a batch of candidate plans on all cores.
#include <atomic>
#include <thread>
#include <vector>

#include "plansim.h"

#ifdef _WIN32
#define PS_API extern "C" __declspec(dllexport)
#else
#define PS_API extern "C" __attribute__((visibility("default")))
#endif

PS_API int ps_abi() { return 2; }

PS_API int ps_run(const plansim::Problem* p, int n, const int32_t* shapes, const int32_t* order,
                  const int32_t* placement, const int32_t* blocking, double* start, double* end,
                  double* score, int threads) {
    std::atomic<int> next{0}, failed{0};
    auto work = [&] {
        std::vector<double> mem(plansim::scratch_bytes(*p) / 8 + 1);
        for (int c; (c = next.fetch_add(1)) < n;) {
            plansim::Sim sim(*p, reinterpret_cast<char*>(mem.data()), start + (int64_t)c * p->n_jobs,
                             end + (int64_t)c * p->n_jobs);
            const int32_t* sh = shapes + (int64_t)c * p->n_workloads;
            if (sim.simulate(sh, order + (int64_t)c * p->n_order, placement[c], blocking[c])) failed = 1;
            score[c] = sim.score(sh);
        }
    };
    if (threads > n) threads = n;
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    return failed;
}
