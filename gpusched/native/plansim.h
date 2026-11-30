// The planner's cluster simulator as one function that compiles for the CPU and for CUDA.
//
// It reproduces gpusched.simulator for what the planner uses: rank order, gang scheduling, no quotas,
// EASY backfill / strict / skip, and the four placement policies. Same events in the same order with
// the same double arithmetic, so start and end times are identical to Python's (compile without FMA
// contraction). tests/test_native.py checks that. One call simulates one candidate plan.
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define PS_FN __host__ __device__
#else
#define PS_FN
#endif

namespace plansim {

constexpr double EPS = 1e-9;
enum Placement { BINPACK = 0, TOPOLOGY = 1, SPREAD = 2, FIRSTFIT = 3 };
enum Blocking { BACKFILL = 0, SKIP = 1, STRICT = 2 };

// Everything that does not change between candidates. Plain arrays, so it can be copied to a GPU.
// A "job" is a slot: workload w owns slots [w_slot[w], w_slot[w+1]), replicas first, then peak replicas.
// The last n_down slots are placeholders that hold unavailable nodes.
struct Problem {
    int32_t n_nodes, n_workloads, n_shapes, n_bursts, n_pins, n_deps, n_jobs, n_pods, n_down, n_order, n_fixed;
    int32_t objective;  // 0 mean completion, 1 makespan, 2 spend
    const int32_t *node_gpus, *node_dom, *node_rack, *node_pool;  // [n_nodes]; node_dom = NVLink domain size
    const int32_t *w_shape, *w_slot, *w_dep;                      // [n_workloads + 1] offsets
    const double *w_submit;                                       // [n_workloads]
    const int32_t *s_gpp, *s_pods, *s_replicas, *s_pool;          // [n_shapes]; pool -1 = any
    const int32_t *s_pin, *s_burst;                               // [n_shapes + 1] offsets
    const double *s_hours;                                        // [n_shapes]; services: service_hours
    const int32_t *pins;                                          // [n_pins] node indices (empty = any node)
    const double *b_start, *b_hours;                              // [n_bursts]
    const int32_t *b_extra;                                       // [n_bursts]
    const int32_t *deps;                                          // [n_deps] workload indices
    const int32_t *slot_pod;                                      // [n_jobs] offset into the pod arena
    const int32_t *fixed;                                         // [n_fixed] services, then running workloads
    const int32_t *down;                                          // [n_down] node indices
    const int32_t *w_service;                                     // [n_workloads]
    const double *w_priority, *w_deadline;                        // [n_workloads]; no deadline = NaN
    const double *s_spend;                                        // [n_shapes] money, or GPU-hours
    double service_hours;
};

// Bytes of scratch one simulation needs (a multiple of 8).
PS_FN inline int64_t scratch_bytes(const Problem& p) {
    int64_t J = p.n_jobs, N = p.n_nodes, W = p.n_workloads, P = p.n_pods;
    return 8 * (2 * J + P + 2 * N) + 4 * ((7 * J + P + N + 2 * W + 1) / 2 * 2);
}

PS_FN inline int popcount(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}

PS_FN inline uint64_t low_bits(int n) { return n >= 64 ? ~0ull : (1ull << n) - 1; }

// The lowest k set bits of x.
PS_FN inline uint64_t lowest(uint64_t x, int k) {
    uint64_t out = 0;
    for (; k > 0; --k) {
        uint64_t b = x & (~x + 1);
        out |= b;
        x ^= b;
    }
    return out;
}

struct Sim {
    const Problem& p;
    int policy, blocking;
    double *start, *end;  // per job, NaN = never (the results)
    double *arrival, *duration;
    uint64_t *pod_mask, *free_, *shadow;
    int32_t *shape, *owner, *pos, *queue, *run, *wait, *order_;
    int32_t *pod_node, *used, *left, *blocked;
    int nq, nr, nw;
    bool have_shadow;
    double shadow_t;

    PS_FN Sim(const Problem& prob, char* mem, double* s, double* e) : p(prob), start(s), end(e) {
        int J = p.n_jobs, N = p.n_nodes, W = p.n_workloads, P = p.n_pods;
        double* d = reinterpret_cast<double*>(mem);
        arrival = d; d += J;
        duration = d; d += J;
        uint64_t* u = reinterpret_cast<uint64_t*>(d);
        pod_mask = u; u += P;
        free_ = u; u += N;
        shadow = u; u += N;
        int32_t* i = reinterpret_cast<int32_t*>(u);
        shape = i; i += J;
        owner = i; i += J;
        pos = i; i += J;
        queue = i; i += J;
        run = i; i += J;
        wait = i; i += J;
        order_ = i; i += J;
        pod_node = i; i += P;
        used = i; i += N;
        left = i; i += W;
        blocked = i;
        policy = blocking = nq = nr = nw = 0;
        have_shadow = false;
        shadow_t = INFINITY;
    }

    // ---- job properties (a placeholder for a down node has shape -1 - node)
    PS_FN int gpp(int j) const { return shape[j] >= 0 ? p.s_gpp[shape[j]] : p.node_gpus[-1 - shape[j]]; }
    PS_FN int pods(int j) const { return shape[j] >= 0 ? p.s_pods[shape[j]] : 1; }
    PS_FN bool is_burst(int j) const { return shape[j] >= 0 && j - p.w_slot[owner[j]] >= p.s_replicas[shape[j]]; }
    PS_FN bool allowed(int j, int n) const {
        int s = shape[j];
        if (s < 0) return n == -1 - s;
        if (p.s_pool[s] >= 0 && p.node_pool[n] != p.s_pool[s]) return false;
        if (p.s_pin[s] == p.s_pin[s + 1] || is_burst(j)) return true;  // peak replicas are never pinned
        for (int k = p.s_pin[s]; k < p.s_pin[s + 1]; ++k)
            if (p.pins[k] == n) return true;
        return false;
    }

    // ---- placement (gpusched.placement)
    PS_FN int leftover(int n, uint64_t f, int k) const {  // free GPUs left in the tightest NVLink domain
        int best = 1000, d = p.node_dom[n];
        for (int s = 0; s < p.node_gpus[n]; s += d) {
            int a = popcount((f >> s) & low_bits(d)) - k;
            if (a >= 0 && a < best) best = a;
        }
        return best;
    }

    PS_FN uint64_t choose(int n, uint64_t f, int k) const {
        if (policy != TOPOLOGY) return lowest(f, k);
        int d = p.node_dom[n], best = -1, best_a = 1 << 30;
        for (int s = 0; s < p.node_gpus[n]; s += d) {  // the smallest domain that holds the pod
            int a = popcount((f >> s) & low_bits(d));
            if (a >= k && a < best_a) { best_a = a; best = s; }
        }
        if (best >= 0) return lowest(f & (low_bits(d) << best), k);
        uint64_t out = 0;
        while (k > 0) {  // otherwise span as few domains as possible: fullest first
            int b = -1, ba = 0;
            for (int s = 0; s < p.node_gpus[n]; s += d) {
                if ((out >> s) & low_bits(d)) continue;  // domain already used
                int a = popcount((f >> s) & low_bits(d));
                if (a > ba) { ba = a; b = s; }
            }
            int take = ba < k ? ba : k;
            out |= lowest(f & (low_bits(d) << b), take);
            k -= take;
        }
        return out;
    }

    PS_FN bool fits(int j, const uint64_t* f, int rack = -1) const {
        int need = pods(j), k = gpp(j);
        for (int n = 0; n < p.n_nodes && need > 0; ++n)
            if ((rack < 0 || p.node_rack[n] == rack) && allowed(j, n)) need -= popcount(f[n]) / k;
        return need <= 0;
    }

    PS_FN bool fits_empty(int j) const {
        int need = pods(j), k = gpp(j);
        for (int n = 0; n < p.n_nodes && need > 0; ++n)
            if (allowed(j, n)) need -= p.node_gpus[n] / k;
        return need <= 0;
    }

    // Place job j on f (which is changed). The caller has checked that it fits: whether a gang fits
    // depends only on how many pods each node can hold, so no policy can fail where another succeeds.
    PS_FN void place(int j, uint64_t* f) {
        int k = gpp(j), np = pods(j), base = p.slot_pod[j], only = -1;
        bool topo = policy == TOPOLOGY;
        if (topo && np > 1) {  // the tightest single rack that can hold the whole gang
            int best_free = 1 << 30;
            for (int n = 0; n < p.n_nodes; ++n) {
                int r = p.node_rack[n];
                if (n > 0 && p.node_rack[n - 1] == r) continue;  // a rack's nodes are contiguous
                int tot = 0;
                for (int m = n; m < p.n_nodes && p.node_rack[m] == r; ++m)
                    if (allowed(j, m)) tot += popcount(f[m]);
                if (tot >= k * np && tot < best_free && fits(j, f, r)) { best_free = tot; only = r; }
            }
        }
        if (topo)
            for (int n = 0; n < p.n_nodes; ++n) used[n] = 0;
        for (int q = 0; q < np; ++q) {
            int best = -1, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int n = 0; n < p.n_nodes; ++n) {
                if ((only >= 0 && p.node_rack[n] != only) || !allowed(j, n)) continue;
                int a = popcount(f[n]);
                if (a < k) continue;
                if (policy == FIRSTFIT) { best = n; break; }
                int c0, c1 = 0, c2 = 0, c3 = 0;
                if (policy == BINPACK) c0 = a;
                else if (policy == SPREAD) c0 = -a;
                else {
                    c0 = (used[n] & 1) ? 0 : 1;              // co-locate pods of one job
                    c1 = (q == 0 || (used[n] & 2)) ? 0 : 1;  // stay inside a rack
                    c2 = leftover(n, f[n], k);
                    c3 = a;
                }
                bool less = best < 0 || c0 < b0 ||
                            (c0 == b0 && (c1 < b1 || (c1 == b1 && (c2 < b2 || (c2 == b2 && c3 < b3)))));
                if (less) { best = n; b0 = c0; b1 = c1; b2 = c2; b3 = c3; }
            }
            uint64_t m = choose(best, f[best], k);
            f[best] &= ~m;
            pod_node[base + q] = best;
            pod_mask[base + q] = m;
            if (topo) {
                used[best] |= 1;
                for (int n = 0; n < p.n_nodes; ++n)
                    if (p.node_rack[n] == p.node_rack[best]) used[n] |= 2;
            }
        }
    }

    PS_FN void take(int j, uint64_t* f) const {
        for (int q = p.slot_pod[j], e = q + pods(j); q < e; ++q) f[pod_node[q]] &= ~pod_mask[q];
    }
    PS_FN void give(int j, uint64_t* f) const {
        for (int q = p.slot_pod[j], e = q + pods(j); q < e; ++q) f[pod_node[q]] |= pod_mask[q];
    }

    // ---- queue
    PS_FN void enqueue(int j) {
        int i = nq++;
        for (; i > 0 && pos[queue[i - 1]] > pos[j]; --i) queue[i] = queue[i - 1];
        queue[i] = j;
    }

    PS_FN void begin(int qi, double t) {  // job queue[qi] starts now; its GPUs are already taken from free_
        int j = queue[qi];
        for (int i = qi; i + 1 < nq; ++i) queue[i] = queue[i + 1];
        --nq;
        start[j] = t;
        end[j] = t + duration[j];
        run[nr++] = j;
    }

    PS_FN double est_end(int j, double t) const {
        double before = duration[j] - (end[j] - start[j]);
        double rem = duration[j] - before;
        double e = start[j] + (rem > EPS ? rem : EPS);
        return e > t ? e : t;
    }

    // EASY backfill: start the first later job that fits now without delaying the head's reservation.
    PS_FN bool backfill(int head, int from, double t) {
        if (!have_shadow) {
            for (int n = 0; n < p.n_nodes; ++n) shadow[n] = free_[n];
            for (int i = 0; i < nr; ++i) {  // running jobs by estimated end
                double e = est_end(run[i], t);
                int k = i;
                for (; k > 0 && est_end(order_[k - 1], t) > e; --k) order_[k] = order_[k - 1];
                order_[k] = run[i];
            }
            shadow_t = INFINITY;
            for (int i = 0; i < nr; ++i) {
                give(order_[i], shadow);
                if (!fits(head, shadow)) continue;
                shadow_t = est_end(order_[i], t);
                for (int k = i + 1; k < nr && !(est_end(order_[k], t) > shadow_t + EPS); ++k) give(order_[k], shadow);
                break;
            }
        }
        for (int qi = from; qi < nq; ++qi) {
            int c = queue[qi];
            if (!fits(c, free_)) continue;
            place(c, free_);
            if (shadow_t != INFINITY && t + duration[c] > shadow_t + EPS) {  // still running at the shadow time
                take(c, shadow);
                if (!fits(head, shadow)) {  // would delay the head job
                    give(c, shadow);
                    give(c, free_);
                    continue;
                }
            }
            begin(qi, t);
            have_shadow = true;  // jobs started by this pass do not delay the head: the shadow stays valid
            return true;
        }
        have_shadow = false;
        return false;
    }

    PS_FN void schedule(double t) {
        have_shadow = false;
        for (bool again = true; again;) {
            again = false;
            for (int qi = 0; qi < nq; ++qi) {
                int j = queue[qi];
                if (fits(j, free_)) {
                    place(j, free_);
                    begin(qi, t);
                    again = true;
                    break;
                }
                if (blocking == SKIP) continue;
                if (blocking == BACKFILL) again = backfill(j, qi + 1, t);
                break;
            }
        }
    }

    PS_FN void add(int j, int s, int w, double arr, double dur, int& rank) {
        shape[j] = s;
        owner[j] = w;
        arrival[j] = arr;
        duration[j] = dur;
        pos[j] = rank++;
        if (w < 0 || is_burst(j) || blocked[w] == 0) wait[nw++] = j;
    }

    // One candidate: shapes[w] is a shape index within workload w, order[] lists the movable workloads.
    // Returns 0, or 1 if the simulation did not end.
    PS_FN int simulate(const int32_t* shapes, const int32_t* order, int place_policy, int block_mode) {
        policy = place_policy;
        blocking = block_mode;
        nq = nr = nw = 0;
        for (int j = 0; j < p.n_jobs; ++j) start[j] = end[j] = NAN;
        for (int n = 0; n < p.n_nodes; ++n) free_[n] = low_bits(p.node_gpus[n]);
        for (int w = 0; w < p.n_workloads; ++w) {
            left[w] = p.s_replicas[p.w_shape[w] + shapes[w]];
            blocked[w] = p.w_dep[w + 1] - p.w_dep[w];
        }
        int rank = 0;
        for (int d = 0; d < p.n_down; ++d)
            add(p.n_jobs - p.n_down + d, -1 - p.down[d], -1, 0.0, p.service_hours, rank);
        for (int k = 0; k < p.n_fixed + p.n_order; ++k) {
            int w = k < p.n_fixed ? p.fixed[k] : order[k - p.n_fixed];
            int s = p.w_shape[w] + shapes[w], j = p.w_slot[w];
            for (int r = 0; r < p.s_replicas[s]; ++r) add(j++, s, w, p.w_submit[w], p.s_hours[s], rank);
            for (int b = p.s_burst[s]; b < p.s_burst[s + 1]; ++b)
                for (int r = 0; r < p.b_extra[b]; ++r) add(j++, s, w, p.b_start[b], p.b_hours[b], rank);
        }
        for (int ev = 0; ev < 200000; ++ev) {
            double t = INFINITY;
            for (int i = 0; i < nw; ++i)
                if (arrival[wait[i]] < t) t = arrival[wait[i]];
            for (int i = 0; i < nr; ++i)
                if (end[run[i]] < t) t = end[run[i]];
            if (t == INFINITY) return 0;
            int keep = 0;
            for (int i = 0; i < nr; ++i) {
                int j = run[i];
                if (!(end[j] <= t + EPS)) { run[keep++] = j; continue; }
                end[j] = t;
                give(j, free_);
                int w = owner[j];
                if (w < 0 || is_burst(j) || --left[w] > 0) continue;
                for (int v = 0; v < p.n_workloads; ++v)  // the workload is done: release what waits for it
                    for (int d = p.w_dep[v]; d < p.w_dep[v + 1]; ++d)
                        if (p.deps[d] == w && --blocked[v] == 0) {
                            int s = p.w_shape[v] + shapes[v];
                            for (int r = 0; r < p.s_replicas[s]; ++r) {
                                int c = p.w_slot[v] + r;
                                if (t > arrival[c]) arrival[c] = t;
                                wait[nw++] = c;
                            }
                        }
            }
            nr = keep;
            keep = 0;
            for (int i = 0; i < nw; ++i) {
                int j = wait[i];
                if (!(arrival[j] <= t + EPS)) wait[keep++] = j;
                else if (fits_empty(j)) enqueue(j);  // otherwise it is larger than the cluster: never runs
            }
            nw = keep;
            schedule(t);
        }
        return 1;
    }

    // planner.evaluate's score of the simulated candidate.
    PS_FN double score(const int32_t* shapes) const {
        double late = 0, spend = 0, makespan = 0, jct = 0, weight = 0;
        int unfinished = 0, service_gpus = 0, service_tp = 0;
        for (int w = 0; w < p.n_workloads; ++w) {
            int s = p.w_shape[w] + shapes[w], j = p.w_slot[w], reps = p.s_replicas[s];
            double pr = p.w_priority[w], last = 0;
            bool started = true, done = true;
            for (int r = 0; r < reps; ++r) {
                started = started && start[j + r] == start[j + r];
                done = done && end[j + r] < p.service_hours / 2;  // NaN compares false
                if (end[j + r] > last) last = end[j + r];
            }
            if (p.w_service[w]) {
                int g = p.s_gpp[s] * p.s_pods[s], at = j + reps;
                service_tp += g;
                service_gpus += g * reps;
                if (!started) ++unfinished;
                double hours = 0;
                for (int b = p.s_burst[s]; b < p.s_burst[s + 1]; ++b)  // every hour a peak replica is late
                    for (int r = 0; r < p.b_extra[b]; ++r, ++at) {
                        double d = start[at] == start[at] ? start[at] - p.b_start[b] : p.b_hours[b];
                        hours += d < 0 ? 0 : (d > p.b_hours[b] ? p.b_hours[b] : d);
                    }
                late += pr * hours;
                continue;
            }
            if (!done) { ++unfinished; continue; }
            if (last > makespan) makespan = last;
            jct += pr * (last - p.w_submit[w]);
            weight += pr;
            spend += p.s_spend[s];
            if (last > p.w_deadline[w] + 1e-9) late += pr * (last - p.w_deadline[w]);
        }
        double mean = weight > 0 ? jct / weight : 0;
        double primary = p.objective == 1 ? makespan : (p.objective == 2 ? spend : mean);
        return 1e9 * unfinished + 1e4 * late + primary + 1e-3 * (makespan + mean) + 1e-4 * service_gpus + 1e-6 * service_tp;
    }
};

}  // namespace plansim
