/**
 * grid_search_benchmark.cpp
 *
 * Metrics measured:
 *   1. Path computation time   (wall-clock + CPU time)
 *   2. Memory usage            (peak RSS delta + data structure sizes)
 *   3. Path optimality         (path length, total g-cost)
 *   4. CPU utilization         (user + system time, CPU %)
 *   5. Cache performance       (L1d misses, LLC misses via perf_event_open)
 *
 * Build:
 *   g++ -std=c++17 -O2 -o grid_bench grid_search_benchmark.cpp `pkg-config --cflags --libs opencv4`
 *
 * Run with warehouse map:
 *   ./grid_bench map warehouse_map_real.pgm       # Load real warehouse map
 *   ./grid_bench map warehouse_map_real.pgm 5 vis # 5 runs with visualization
 *
 * Run (single grid - synthetic):
 *   ./grid_bench                                  # 30x30, 0% random, 5 runs
 *   ./grid_bench 100                              # 100x100
 *   ./grid_bench 100 1.0 1.0 5 20                 # 100x100, 20% obstacle density
 *
 * Run (sweep mode -- tests multiple grid sizes + densities):
 *   ./grid_bench sweep                            # full sweep, 5 runs each
 *   ./grid_bench sweep 10                          # full sweep, 10 runs each
 *
 * Usage:
 *   ./grid_bench map <pgm_file> [num_runs] [vis]
 *   ./grid_bench <grid_size> <move_cost> <heuristic_weight> <num_runs> <obstacle_%>
 *   ./grid_bench sweep [num_runs]
 *
 * CSV output: when the env var BENCH_CSV=1 is set, prints CSV rows to stdout
 *   for machine parsing by the runner script.
 *
 * For cache counters, run as root or set:
 *   echo 1 > /proc/sys/kernel/perf_event_paranoid
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Linux-specific headers for resource & perf counters
#include <sys/resource.h>
#include <sys/time.h>
#include <unistd.h>

// perf_event_open for hardware cache counters
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>

// OpenCV for PGM loading and visualization
#include <opencv2/opencv.hpp>

// ─── perf_event_open wrapper ─────────────────────────────────────────
static long perf_event_open(struct perf_event_attr* hw_event, pid_t pid,
                            int cpu, int group_fd, unsigned long flags) {
    return syscall(__NR_perf_event_open, hw_event, pid, cpu, group_fd, flags);
}

// ─── Hardware counter handle ─────────────────────────────────────────
struct PerfCounter {
    int fd = -1;
    const char* name = "";

    bool open(uint32_t type, uint64_t config, const char* label) {
        name = label;
        struct perf_event_attr pe{};
        pe.type           = type;
        pe.size           = sizeof(pe);
        pe.config         = config;
        pe.disabled       = 1;
        pe.exclude_kernel = 1;
        pe.exclude_hv     = 1;
        fd = static_cast<int>(perf_event_open(&pe, 0, -1, -1, 0));
        return fd >= 0;
    }

    void start() {
        if (fd >= 0) {
            ioctl(fd, PERF_EVENT_IOC_RESET,  0);
            ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
        }
    }

    void stop() {
        if (fd >= 0) ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    }

    uint64_t read_value() {
        uint64_t val = 0;
        if (fd >= 0) (void)::read(fd, &val, sizeof(val));
        return val;
    }

    void close() {
        if (fd >= 0) { ::close(fd); fd = -1; }
    }
};

// ─── Memory snapshot from /proc/self/status ──────────────────────────
struct MemSnapshot {
    long vm_peak_kb = 0;   // peak virtual memory
    long vm_rss_kb  = 0;   // current resident set size

    static MemSnapshot now() {
        MemSnapshot s;
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmPeak:", 0) == 0)
                s.vm_peak_kb = std::atol(line.c_str() + 7);
            else if (line.rfind("VmRSS:", 0) == 0)
                s.vm_rss_kb = std::atol(line.c_str() + 6);
        }
        return s;
    }
};

// ─── CPU time snapshot ───────────────────────────────────────────────
struct CpuTime {
    double user_sec   = 0;
    double system_sec = 0;

    static CpuTime now() {
        struct rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        CpuTime t;
        t.user_sec   = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6;
        t.system_sec = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
        return t;
    }

    double total() const { return user_sec + system_sec; }
};

// ─── Cell state ──────────────────────────────────────────────────────
enum class CellState : uint8_t { FREE, OBSTACLE, START, GOAL };

// ─── Search result ───────────────────────────────────────────────────
struct SearchResult {
    std::string algorithm;
    // Path optimality
    size_t cells_explored  = 0;
    size_t path_length     = 0;
    double path_cost       = 0.0;
    bool   found           = false;
    // Timing
    double wall_us         = 0.0;   // microseconds
    double cpu_user_us     = 0.0;
    double cpu_sys_us      = 0.0;
    double cpu_pct         = 0.0;   // CPU utilization %
    // Memory
    long   rss_before_kb   = 0;
    long   rss_after_kb    = 0;
    long   rss_delta_kb    = 0;
    size_t visited_size    = 0;     // # entries in visited set
    size_t parent_size     = 0;     // # entries in parent map
    size_t gcost_size      = 0;     // # entries in g_cost map
    size_t pq_pushes       = 0;     // total pushes to priority queue
    // Cache (may be 0 if perf counters unavailable)
    uint64_t l1d_misses    = 0;
    uint64_t llc_misses    = 0;
    uint64_t branch_misses = 0;
    uint64_t instructions  = 0;
    // Path (row, col) pairs
    std::vector<std::pair<int, int>> path;
};

// ─── Grid + Search engine ────────────────────────────────────────────
class GridBenchmark {
public:
    // Constructor for synthetic grids
    GridBenchmark(int grid_size, double move_cost, double heuristic_weight,
                  int obstacle_pct = 0, unsigned seed = 42)
        : rows_(grid_size), cols_(grid_size),
          move_cost_(move_cost), heuristic_weight_(heuristic_weight),
          obstacle_pct_(obstacle_pct), seed_(seed) {
        build_grid();
    }

    // Constructor for PGM map loading
    GridBenchmark(const std::string& pgm_path, double move_cost = 1.0, double heuristic_weight = 1.0)
        : move_cost_(move_cost), heuristic_weight_(heuristic_weight),
          obstacle_pct_(0), seed_(0) {
        load_pgm_map(pgm_path);
    }

    // Set custom start and goal
    void set_start_goal(int start_r, int start_c, int goal_r, int goal_c) {
        if (start_r >= 0 && start_r < rows_ && start_c >= 0 && start_c < cols_ &&
            goal_r >= 0 && goal_r < rows_ && goal_c >= 0 && goal_c < cols_) {
            // Clear old start/goal
            if (grid_[start_r_][start_c_] == CellState::START)
                grid_[start_r_][start_c_] = CellState::FREE;
            if (grid_[goal_r_][goal_c_] == CellState::GOAL)
                grid_[goal_r_][goal_c_] = CellState::FREE;
            
            start_r_ = start_r;
            start_c_ = start_c;
            goal_r_ = goal_r;
            goal_c_ = goal_c;
            grid_[start_r_][start_c_] = CellState::START;
            grid_[goal_r_][goal_c_] = CellState::GOAL;
            
            std::printf("Custom start/goal: Start: (%d,%d), Goal: (%d,%d)\n",
                        start_r_, start_c_, goal_r_, goal_c_);
        } else {
            std::fprintf(stderr, "Error: Invalid start/goal coordinates\n");
        }
    }

    SearchResult run_search(const std::string& algorithm) {
        SearchResult res;
        res.algorithm = algorithm;

        // ── Set up perf counters ──
        PerfCounter pc_l1d, pc_llc, pc_br, pc_inst;
        bool have_perf = true;
        have_perf &= pc_l1d.open(PERF_TYPE_HW_CACHE,
            PERF_COUNT_HW_CACHE_L1D |
            (PERF_COUNT_HW_CACHE_OP_READ << 8) |
            (PERF_COUNT_HW_CACHE_RESULT_MISS << 16), "L1d-misses");
        have_perf &= pc_llc.open(PERF_TYPE_HW_CACHE,
            PERF_COUNT_HW_CACHE_LL |
            (PERF_COUNT_HW_CACHE_OP_READ << 8) |
            (PERF_COUNT_HW_CACHE_RESULT_MISS << 16), "LLC-misses");
        pc_br.open(PERF_TYPE_HARDWARE,
                   PERF_COUNT_HW_BRANCH_MISSES, "branch-misses");
        pc_inst.open(PERF_TYPE_HARDWARE,
                     PERF_COUNT_HW_INSTRUCTIONS, "instructions");

        // ── Snapshot BEFORE ──
        MemSnapshot mem_before = MemSnapshot::now();
        CpuTime cpu_before = CpuTime::now();
        res.rss_before_kb = mem_before.vm_rss_kb;

        // Start perf counters
        pc_l1d.start(); pc_llc.start(); pc_br.start(); pc_inst.start();
        auto t0 = std::chrono::high_resolution_clock::now();

        // ── RUN SEARCH ──
        compute_search(algorithm, res);

        // ── Stop timers ──
        auto t1 = std::chrono::high_resolution_clock::now();
        pc_l1d.stop(); pc_llc.stop(); pc_br.stop(); pc_inst.stop();

        // ── Snapshot AFTER ──
        CpuTime cpu_after = CpuTime::now();
        MemSnapshot mem_after = MemSnapshot::now();
        res.rss_after_kb = mem_after.vm_rss_kb;
        res.rss_delta_kb = mem_after.vm_rss_kb - mem_before.vm_rss_kb;

        // ── Compute timings ──
        res.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        res.cpu_user_us = (cpu_after.user_sec - cpu_before.user_sec) * 1e6;
        res.cpu_sys_us  = (cpu_after.system_sec - cpu_before.system_sec) * 1e6;
        double cpu_total_us = res.cpu_user_us + res.cpu_sys_us;
        res.cpu_pct = (res.wall_us > 0) ? (cpu_total_us / res.wall_us * 100.0) : 0.0;

        // ── Read perf counters ──
        res.l1d_misses    = pc_l1d.read_value();
        res.llc_misses    = pc_llc.read_value();
        res.branch_misses = pc_br.read_value();
        res.instructions  = pc_inst.read_value();

        pc_l1d.close(); pc_llc.close(); pc_br.close(); pc_inst.close();
        return res;
    }

    void visualize_path(const SearchResult& result, const std::string& window_title) {
        const int scale = 4; // pixels per cell
        cv::Mat vis(rows_ * scale, cols_ * scale, CV_8UC3, cv::Scalar(255, 255, 255));

        // Draw grid cells
        for (int r = 0; r < rows_; ++r) {
            for (int c = 0; c < cols_; ++c) {
                cv::Scalar color;
                if (grid_[r][c] == CellState::OBSTACLE) {
                    color = cv::Scalar(0, 0, 0); // Black
                } else if (grid_[r][c] == CellState::START) {
                    color = cv::Scalar(0, 255, 0); // Green
                } else if (grid_[r][c] == CellState::GOAL) {
                    color = cv::Scalar(0, 0, 255); // Red
                } else {
                    color = cv::Scalar(255, 255, 255); // White
                }
                cv::rectangle(vis, 
                             cv::Point(c * scale, r * scale),
                             cv::Point((c + 1) * scale - 1, (r + 1) * scale - 1),
                             color, -1);
            }
        }

        // Draw grid lines (every cell)
        for (int r = 0; r <= rows_; ++r) {
            int thickness = (r % 10 == 0) ? 2 : 1;
            cv::line(vis, cv::Point(0, r * scale), 
                     cv::Point(cols_ * scale, r * scale),
                     cv::Scalar(200, 200, 200), thickness);
        }
        for (int c = 0; c <= cols_; ++c) {
            int thickness = (c % 10 == 0) ? 2 : 1;
            cv::line(vis, cv::Point(c * scale, 0),
                     cv::Point(c * scale, rows_ * scale),
                     cv::Scalar(200, 200, 200), thickness);
        }

        // Draw path if found
        if (result.found && result.path.size() > 0) {
            // Draw path as blue line
            for (size_t i = 1; i < result.path.size(); ++i) {
                int r1 = result.path[i-1].first;
                int c1 = result.path[i-1].second;
                int r2 = result.path[i].first;
                int c2 = result.path[i].second;
                
                cv::Point p1(c1 * scale + scale/2, r1 * scale + scale/2);
                cv::Point p2(c2 * scale + scale/2, r2 * scale + scale/2);
                cv::line(vis, p1, p2, cv::Scalar(255, 0, 0), 2);  // Blue line
            }
            
            // Draw path cells with semi-transparent overlay
            for (const auto& cell : result.path) {
                int r = cell.first;
                int c = cell.second;
                if (grid_[r][c] != CellState::START && grid_[r][c] != CellState::GOAL) {
                    cv::rectangle(vis, 
                                 cv::Point(c * scale, r * scale),
                                 cv::Point((c + 1) * scale - 1, (r + 1) * scale - 1),
                                 cv::Scalar(200, 100, 255), -1);  // Light purple
                }
            }
        }

        // Add text overlay
        std::string info = result.algorithm + ": " + 
                          (result.found ? "Found" : "No path") +
                          " | Explored: " + std::to_string(result.cells_explored);
        cv::putText(vis, info, cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX,
                    0.5, cv::Scalar(0, 0, 0), 1);

        cv::imshow(window_title, vis);
        cv::waitKey(0);
    }

private:
    int rows_, cols_;
    double move_cost_;
    double heuristic_weight_;
    int obstacle_pct_;
    unsigned seed_;
    std::vector<std::vector<CellState>> grid_;
    int start_r_, start_c_, goal_r_, goal_c_;

    int key(int r, int c) const { return r * cols_ + c; }

    double heuristic(int r, int c) const {
        return heuristic_weight_ *
               (std::abs(r - goal_r_) + std::abs(c - goal_c_));
    }

    void set_obstacle(int r, int c) {
        if (r >= 0 && r < rows_ && c >= 0 && c < cols_ &&
            !(r == start_r_ && c == start_c_) &&
            !(r == goal_r_  && c == goal_c_))
            grid_[r][c] = CellState::OBSTACLE;
    }

    void build_grid() {
        grid_.assign(rows_, std::vector<CellState>(cols_, CellState::FREE));
        start_r_ = rows_ - 2; start_c_ = 1;
        goal_r_  = 1;          goal_c_  = cols_ - 2;
        grid_[start_r_][start_c_] = CellState::START;
        grid_[goal_r_][goal_c_]   = CellState::GOAL;

        int N = std::min(rows_, cols_);

        // Wall 1
        { int c=N/4, r0=N*15/100, r1=N*80/100;
          for(int r=r0;r<=r1;++r) set_obstacle(r,c);
          int g=N*45/100; grid_[g][c]=CellState::FREE;
          if(g+1<rows_) grid_[g+1][c]=CellState::FREE; }
        // Wall 2
        { int r=N*40/100, c0=N*20/100, c1=N*80/100;
          for(int c=c0;c<=c1;++c) set_obstacle(r,c);
          int g=N*55/100; grid_[r][g]=CellState::FREE;
          if(g+1<cols_) grid_[r][g+1]=CellState::FREE; }
        // Wall 3
        { int c=N*75/100, r0=N*10/100, r1=N*70/100;
          for(int r=r0;r<=r1;++r) set_obstacle(r,c);
          int g=N*35/100; grid_[g][c]=CellState::FREE;
          if(g+1<rows_) grid_[g+1][c]=CellState::FREE; }
        // Wall 4
        { int r=N*70/100, c0=N*10/100, c1=N*60/100;
          for(int c=c0;c<=c1;++c) set_obstacle(r,c);
          int g=N*30/100; grid_[r][g]=CellState::FREE;
          if(g+1<cols_) grid_[r][g+1]=CellState::FREE; }
        // Block
        { int r0=N*15/100, r1=N*25/100, c0=N*55/100, c1=N*65/100;
          for(int r=r0;r<=r1;++r) for(int c=c0;c<=c1;++c) set_obstacle(r,c); }
        // L-shape
        { int r0=N*75/100, r1=N*85/100, c0=N*65/100;
          for(int r=r0;r<=r1;++r) set_obstacle(r,c0);
          int c1=N*80/100;
          for(int c=c0;c<=c1;++c) set_obstacle(r1,c);
          grid_[r1][N*72/100]=CellState::FREE; }
        // Diagonal
        { int r0=N*50/100, c0=N*40/100, len=N*15/100;
          for(int i=0;i<=len;++i) set_obstacle(r0+i,c0+i);
          grid_[r0+len/2][c0+len/2]=CellState::FREE; }

        // Random obstacles at requested density
        if (obstacle_pct_ > 0) {
            std::mt19937 rng(seed_);
            std::uniform_int_distribution<int> dist(0, 99);
            for (int r = 0; r < rows_; ++r)
                for (int c = 0; c < cols_; ++c)
                    if (grid_[r][c] == CellState::FREE && dist(rng) < obstacle_pct_)
                        grid_[r][c] = CellState::OBSTACLE;
        }

        grid_[start_r_][start_c_] = CellState::START;
        grid_[goal_r_][goal_c_]   = CellState::GOAL;
    }

    void load_pgm_map(const std::string& pgm_path) {
        // Load PGM using OpenCV
        cv::Mat img = cv::imread(pgm_path, cv::IMREAD_GRAYSCALE);
        if (img.empty()) {
            std::fprintf(stderr, "Error: Cannot load PGM file: %s\n", pgm_path.c_str());
            std::exit(1);
        }

        rows_ = img.rows;
        cols_ = img.cols;
        grid_.assign(rows_, std::vector<CellState>(cols_, CellState::FREE));

        // Convert: black pixels (<100) = OBSTACLE, white (>150) = FREE
        int free_count = 0;
        for (int r = 0; r < rows_; ++r) {
            for (int c = 0; c < cols_; ++c) {
                uint8_t val = img.at<uint8_t>(r, c);
                if (val < 100) {
                    grid_[r][c] = CellState::OBSTACLE;
                } else if (val > 150) {
                    grid_[r][c] = CellState::FREE;
                    free_count++;
                } else {
                    grid_[r][c] = CellState::OBSTACLE; // Treat unknown as obstacle
                }
            }
        }

        if (free_count < 2) {
            std::fprintf(stderr, "Error: Not enough free cells in map\n");
            std::exit(1);
        }

        // Find suitable start and goal positions from free cells
        // Start: bottom-left quadrant, Goal: top-right quadrant
        bool found_start = false, found_goal = false;
        
        // Find start in bottom-left area
        for (int r = rows_ * 3 / 4; r < rows_ && !found_start; ++r) {
            for (int c = 0; c < cols_ / 4 && !found_start; ++c) {
                if (grid_[r][c] == CellState::FREE) {
                    start_r_ = r;
                    start_c_ = c;
                    grid_[r][c] = CellState::START;
                    found_start = true;
                }
            }
        }

        // Find goal in top-right area
        for (int r = 0; r < rows_ / 4 && !found_goal; ++r) {
            for (int c = cols_ * 3 / 4; c < cols_ && !found_goal; ++c) {
                if (grid_[r][c] == CellState::FREE) {
                    goal_r_ = r;
                    goal_c_ = c;
                    grid_[r][c] = CellState::GOAL;
                    found_goal = true;
                }
            }
        }

        // Fallback: if quadrant search fails, use any free cells
        if (!found_start || !found_goal) {
            for (int r = 0; r < rows_; ++r) {
                for (int c = 0; c < cols_; ++c) {
                    if (!found_start && grid_[r][c] == CellState::FREE) {
                        start_r_ = r;
                        start_c_ = c;
                        grid_[r][c] = CellState::START;
                        found_start = true;
                    }
                    if (!found_goal && grid_[r][c] == CellState::FREE && 
                        !(r == start_r_ && c == start_c_)) {
                        goal_r_ = r;
                        goal_c_ = c;
                        grid_[r][c] = CellState::GOAL;
                        found_goal = true;
                    }
                    if (found_start && found_goal) break;
                }
                if (found_start && found_goal) break;
            }
        }

        std::printf("Loaded PGM: %dx%d grid, Start: (%d,%d), Goal: (%d,%d)\n",
                    rows_, cols_, start_r_, start_c_, goal_r_, goal_c_);
    }

    void compute_search(const std::string& algo, SearchResult& res) {
        const int dr[] = {-1, 0, 1, 0};
        const int dc[] = {0, 1, 0, -1};

        std::unordered_set<int> visited;
        std::unordered_map<int, int> parent;
        std::unordered_map<int, double> g_cost;

        using PQEntry = std::tuple<double, int, int>;
        std::priority_queue<PQEntry, std::vector<PQEntry>,
                            std::greater<PQEntry>> pq;

        int sk = key(start_r_, start_c_);
        g_cost[sk] = 0.0;
        parent[sk] = -1;

        bool is_astar = (algo == "astar");
        double h0 = is_astar ? heuristic(start_r_, start_c_) : 0.0;
        pq.push({h0, start_r_, start_c_});

        size_t explored = 0;
        size_t pq_pushes = 1;  // initial push
        bool found = false;

        while (!pq.empty()) {
            auto [priority, r, c] = pq.top(); pq.pop();
            int k = key(r, c);

            if (visited.count(k)) continue;
            visited.insert(k);
            ++explored;

            if (r == goal_r_ && c == goal_c_) { found = true; break; }

            for (int d = 0; d < 4; ++d) {
                int nr = r + dr[d], nc = c + dc[d];
                int nk = key(nr, nc);
                if (nr >= 0 && nr < rows_ && nc >= 0 && nc < cols_ &&
                    grid_[nr][nc] != CellState::OBSTACLE &&
                    !visited.count(nk)) {
                    double new_g = g_cost[k] + move_cost_;
                    if (!g_cost.count(nk) || new_g < g_cost[nk]) {
                        g_cost[nk] = new_g;
                        parent[nk] = k;
                        double h = is_astar ? heuristic(nr, nc) : 0.0;
                        pq.push({new_g + h, nr, nc});
                        ++pq_pushes;
                    }
                }
            }
        }

        // Fill result
        res.found          = found;
        res.cells_explored = explored;
        res.visited_size   = visited.size();
        res.parent_size    = parent.size();
        res.gcost_size     = g_cost.size();
        res.pq_pushes      = pq_pushes;

        // Reconstruct path
        if (found) {
            std::vector<std::pair<int,int>> path;
            int k = key(goal_r_, goal_c_);
            while (k != -1) {
                int r = k / cols_, c = k % cols_;
                path.push_back({r, c});
                k = parent[k];
            }
            std::reverse(path.begin(), path.end());
            res.path_length = path.size();
            res.path_cost   = g_cost[key(goal_r_, goal_c_)];
            res.path = path;  // Store path for visualization
        }
    }
};

// ─── Pretty-print helpers ────────────────────────────────────────────
static void print_separator(int w = 74) {
    for (int i = 0; i < w; ++i) std::putchar('-');
    std::putchar('\n');
}

static void print_row(const char* label, const char* dijkstra_val,
                       const char* astar_val) {
    std::printf("  %-28s %18s %18s\n", label, dijkstra_val, astar_val);
}

// ─── CSV header ──────────────────────────────────────────────────────
static void print_csv_header() {
    std::printf("grid,obs_pct,algo,wall_us,cpu_user_us,explored,"
                "path_len,path_cost,est_mem_kb,pq_pushes,"
                "l1d_misses,llc_misses,instructions\n");
}

static void print_csv_row(int grid, int obs_pct, const SearchResult& r) {
    size_t est_kb = (r.visited_size * 40 + r.parent_size * 48 +
                     r.gcost_size * 48 + r.pq_pushes * 24) / 1024;
    std::printf("%d,%d,%s,%.1f,%.1f,%zu,%zu,%.1f,%zu,%zu,%lu,%lu,%lu\n",
                grid, obs_pct, r.algorithm.c_str(),
                r.wall_us, r.cpu_user_us,
                r.cells_explored, r.path_length, r.path_cost,
                est_kb, r.pq_pushes,
                r.l1d_misses, r.llc_misses, r.instructions);
}

// ─── Run one benchmark configuration ─────────────────────────────────
static void run_config(int grid_size, double move_cost,
                       double heuristic_weight, int num_runs,
                       int obstacle_pct, bool csv_mode) {

    if (!csv_mode) {
        std::printf("\n=== Grid %dx%d | Obstacles %d%% | "
                    "Move %.1f | H-weight %.1f | Runs %d ===\n",
                    grid_size, grid_size, obstacle_pct,
                    move_cost, heuristic_weight, num_runs);
    }

    std::vector<SearchResult> dijk_runs, astar_runs;

    for (int i = 0; i < num_runs; ++i) {
        GridBenchmark bench(grid_size, move_cost, heuristic_weight,
                            obstacle_pct, /*seed=*/42);
        auto rd = bench.run_search("dijkstra");
        auto ra = bench.run_search("astar");
        dijk_runs.push_back(rd);
        astar_runs.push_back(ra);

        if (!csv_mode)
            std::printf("  Run %d/%d: Dijkstra %.0f us / A* %.0f us\n",
                        i + 1, num_runs, rd.wall_us, ra.wall_us);
    }

    // ── Compute averages ──
    auto avg = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    };
    auto extract = [](const std::vector<SearchResult>& runs,
                      std::function<double(const SearchResult&)> f) {
        std::vector<double> vals;
        for (auto& r : runs) vals.push_back(f(r));
        return vals;
    };

    const auto& d = dijk_runs.back();
    const auto& a = astar_runs.back();

    double d_wall_avg = avg(extract(dijk_runs,
        [](const SearchResult& r){ return r.wall_us; }));
    double a_wall_avg = avg(extract(astar_runs,
        [](const SearchResult& r){ return r.wall_us; }));

    // ── CSV mode: emit one row per algorithm and return ──
    if (csv_mode) {
        // Build averaged result for CSV
        SearchResult d_avg = d;
        d_avg.wall_us     = d_wall_avg;
        d_avg.cpu_user_us = avg(extract(dijk_runs,
            [](const SearchResult& r){ return r.cpu_user_us; }));
        SearchResult a_avg = a;
        a_avg.wall_us     = a_wall_avg;
        a_avg.cpu_user_us = avg(extract(astar_runs,
            [](const SearchResult& r){ return r.cpu_user_us; }));
        print_csv_row(grid_size, obstacle_pct, d_avg);
        print_csv_row(grid_size, obstacle_pct, a_avg);
        return;
    }

    // ── Pretty-print: one row per metric ──
    double d_cpu_user_avg = avg(extract(dijk_runs,
        [](const SearchResult& r){ return r.cpu_user_us; }));
    double a_cpu_user_avg = avg(extract(astar_runs,
        [](const SearchResult& r){ return r.cpu_user_us; }));
    double d_cpu_sys_avg = avg(extract(dijk_runs,
        [](const SearchResult& r){ return r.cpu_sys_us; }));
    double a_cpu_sys_avg = avg(extract(astar_runs,
        [](const SearchResult& r){ return r.cpu_sys_us; }));

    auto sum_field = [](const std::vector<SearchResult>& runs,
                        std::function<uint64_t(const SearchResult&)> f) {
        uint64_t s = 0;
        for (auto& r : runs) s += f(r);
        return s;
    };
    uint64_t d_l1d = sum_field(dijk_runs,  [](const SearchResult& r){ return r.l1d_misses; });
    uint64_t a_l1d = sum_field(astar_runs, [](const SearchResult& r){ return r.l1d_misses; });
    uint64_t d_llc = sum_field(dijk_runs,  [](const SearchResult& r){ return r.llc_misses; });
    uint64_t a_llc = sum_field(astar_runs, [](const SearchResult& r){ return r.llc_misses; });

    size_t d_est_kb = (d.visited_size * 40 + d.parent_size * 48 +
                       d.gcost_size * 48 + d.pq_pushes * 24) / 1024;
    size_t a_est_kb = (a.visited_size * 40 + a.parent_size * 48 +
                       a.gcost_size * 48 + a.pq_pushes * 24) / 1024;

    double speedup = (a_wall_avg > 0) ? d_wall_avg / a_wall_avg : 0;
    double d_cpu_pct = (d_wall_avg > 0)
        ? (d_cpu_user_avg + d_cpu_sys_avg) / d_wall_avg * 100.0 : 0;
    double a_cpu_pct = (a_wall_avg > 0)
        ? (a_cpu_user_avg + a_cpu_sys_avg) / a_wall_avg * 100.0 : 0;

    char db[64], ab[64];

    std::printf("\n");
    print_separator();
    std::printf("  %-4s %-26s %18s %18s\n", "#", "METRIC", "DIJKSTRA", "A*");
    print_separator();

    // 1. Path computation time  (wall-clock average, microseconds)
    std::snprintf(db, 64, "%.1f us", d_wall_avg);
    std::snprintf(ab, 64, "%.1f us (%.1fx)", a_wall_avg, speedup);
    std::printf("  %-4s %-26s %18s %18s\n", "1.", "Computation time", db, ab);

    // 2. Memory usage  (estimated data-structure footprint)
    std::snprintf(db, 64, "~%zu KB", d_est_kb);
    std::snprintf(ab, 64, "~%zu KB", a_est_kb);
    std::printf("  %-4s %-26s %18s %18s\n", "2.", "Memory usage", db, ab);

    // 3. Path optimality  (cost + cells explored)
    std::snprintf(db, 64, "cost %.0f / %zu cells", d.path_cost, d.cells_explored);
    std::snprintf(ab, 64, "cost %.0f / %zu cells", a.path_cost, a.cells_explored);
    std::printf("  %-4s %-26s %18s %18s\n", "3.", "Path optimality", db, ab);

    // 4. CPU utilization  (user+sys / wall %)
    std::snprintf(db, 64, "%.0f%%", d_cpu_pct);
    std::snprintf(ab, 64, "%.0f%%", a_cpu_pct);
    std::printf("  %-4s %-26s %18s %18s\n", "4.", "CPU utilization", db, ab);

    // 5. Cache performance  (L1d misses avg per run)
    if (d_l1d == 0 && a_l1d == 0) {
        std::printf("  %-4s %-26s %18s %18s\n", "5.", "Cache (L1d misses)",
                    "N/A", "N/A");
    } else {
        std::snprintf(db, 64, "%lu L1d / %lu LLC",
                      d_l1d / num_runs, d_llc / num_runs);
        std::snprintf(ab, 64, "%lu L1d / %lu LLC",
                      a_l1d / num_runs, a_llc / num_runs);
        std::printf("  %-4s %-26s %18s %18s\n", "5.", "Cache misses", db, ab);
    }

    print_separator();
    std::printf("\n");
}

// ─── main ────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    bool csv_mode = false;
    const char* csv_env = std::getenv("BENCH_CSV");
    if (csv_env && std::string(csv_env) == "1") csv_mode = true;

    // ── Sweep mode: ./grid_bench sweep [num_runs] ──
    if (argc > 1 && std::string(argv[1]) == "sweep") {
        int num_runs = (argc > 2) ? std::atoi(argv[2]) : 5;
        const int grid_sizes[]    = {20, 50, 100, 200, 500};
        const int obstacle_pcts[] = {0, 20, 40};

        if (csv_mode) print_csv_header();
        else std::printf("\n======== SWEEP BENCHMARK ========\n");

        for (int gs : grid_sizes)
            for (int op : obstacle_pcts)
                run_config(gs, 1.0, 1.0, num_runs, op, csv_mode);

        if (!csv_mode)
            std::printf("\n======== SWEEP COMPLETE ========\n\n");
        return 0;
    }

    // ── Map mode: ./grid_bench map <pgm_file> [num_runs] [start_r] [start_c] [goal_r] [goal_c] [vis] ──
    if (argc > 1 && std::string(argv[1]) == "map") {
        if (argc < 3) {
            std::fprintf(stderr, "Usage: %s map <pgm_file> [num_runs] [start_r start_c goal_r goal_c] [vis]\n", argv[0]);
            std::fprintf(stderr, "  Example: %s map warehouse.pgm 5 39 15 111 109 vis\n", argv[0]);
            return 1;
        }

        std::string pgm_path = argv[2];
        int num_runs = (argc > 3) ? std::atoi(argv[3]) : 5;
        
        // Check for custom start/goal coordinates
        bool custom_coords = (argc >= 8);  // need at least 8 args for custom coords
        int start_r = 0, start_c = 0, goal_r = 0, goal_c = 0;
        if (custom_coords) {
            start_r = std::atoi(argv[4]);
            start_c = std::atoi(argv[5]);
            goal_r = std::atoi(argv[6]);
            goal_c = std::atoi(argv[7]);
        }
        
        // Check for visualization flag (can be at position 4, 8, or 9)
        bool visualize = false;
        for (int i = 3; i < argc; ++i) {
            if (std::string(argv[i]) == "vis") {
                visualize = true;
                break;
            }
        }

        std::printf("\n======== WAREHOUSE MAP BENCHMARK ========\n");
        std::printf("Loading map: %s\n", pgm_path.c_str());

        GridBenchmark bench(pgm_path, 1.0, 1.0);
        
        // Set custom start/goal if provided
        if (custom_coords) {
            bench.set_start_goal(start_r, start_c, goal_r, goal_c);
        }

        std::vector<SearchResult> dijk_runs, astar_runs;

        for (int i = 0; i < num_runs; ++i) {
            auto rd = bench.run_search("dijkstra");
            auto ra = bench.run_search("astar");
            dijk_runs.push_back(rd);
            astar_runs.push_back(ra);

            std::printf("  Run %d/%d: Dijkstra %.0f us / A* %.0f us\n",
                        i + 1, num_runs, rd.wall_us, ra.wall_us);
        }

        // Compute averages and display results (reusing existing logic)
        auto avg = [](const std::vector<double>& v) {
            return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
        };

        const SearchResult& d = dijk_runs[0];
        const SearchResult& a = astar_runs[0];

        std::vector<double> d_walls, a_walls;
        for (const auto& r : dijk_runs) d_walls.push_back(r.wall_us);
        for (const auto& r : astar_runs) a_walls.push_back(r.wall_us);

        double d_wall_avg = avg(d_walls);
        double a_wall_avg = avg(a_walls);
        double speedup = (a_wall_avg > 0) ? d_wall_avg / a_wall_avg : 0;

        // Calculate averages for all metrics
        std::vector<double> d_cpu_user, d_cpu_sys, a_cpu_user, a_cpu_sys;
        uint64_t d_l1d = 0, d_llc = 0, a_l1d = 0, a_llc = 0;
        
        for (const auto& r : dijk_runs) {
            d_cpu_user.push_back(r.cpu_user_us);
            d_cpu_sys.push_back(r.cpu_sys_us);
            d_l1d += r.l1d_misses;
            d_llc += r.llc_misses;
        }
        for (const auto& r : astar_runs) {
            a_cpu_user.push_back(r.cpu_user_us);
            a_cpu_sys.push_back(r.cpu_sys_us);
            a_l1d += r.l1d_misses;
            a_llc += r.llc_misses;
        }

        double d_cpu_user_avg = avg(d_cpu_user);
        double d_cpu_sys_avg = avg(d_cpu_sys);
        double a_cpu_user_avg = avg(a_cpu_user);
        double a_cpu_sys_avg = avg(a_cpu_sys);

        size_t d_est_kb = (d.visited_size * 40 + d.parent_size * 48 +
                          d.gcost_size * 48 + d.pq_pushes * 24) / 1024;
        size_t a_est_kb = (a.visited_size * 40 + a.parent_size * 48 +
                          a.gcost_size * 48 + a.pq_pushes * 24) / 1024;

        double d_cpu_pct = (d_wall_avg > 0)
            ? (d_cpu_user_avg + d_cpu_sys_avg) / d_wall_avg * 100.0 : 0;
        double a_cpu_pct = (a_wall_avg > 0)
            ? (a_cpu_user_avg + a_cpu_sys_avg) / a_wall_avg * 100.0 : 0;

        char db[64], ab[64];

        std::printf("\n");
        print_separator();
        std::printf("  %-4s %-26s %18s %18s\n", "#", "METRIC", "DIJKSTRA", "A*");
        print_separator();

        // 1. Path computation time
        std::snprintf(db, 64, "%.1f us", d_wall_avg);
        std::snprintf(ab, 64, "%.1f us (%.1fx)", a_wall_avg, speedup);
        std::printf("  %-4s %-26s %18s %18s\n", "1.", "Computation time", db, ab);

        // 2. Memory usage
        std::snprintf(db, 64, "~%zu KB", d_est_kb);
        std::snprintf(ab, 64, "~%zu KB", a_est_kb);
        std::printf("  %-4s %-26s %18s %18s\n", "2.", "Memory usage", db, ab);

        // 3. Path optimality
        std::snprintf(db, 64, "cost %.0f / %zu cells", d.path_cost, d.cells_explored);
        std::snprintf(ab, 64, "cost %.0f / %zu cells", a.path_cost, a.cells_explored);
        std::printf("  %-4s %-26s %18s %18s\n", "3.", "Path optimality", db, ab);

        // 4. CPU utilization
        std::snprintf(db, 64, "%.0f%%", d_cpu_pct);
        std::snprintf(ab, 64, "%.0f%%", a_cpu_pct);
        std::printf("  %-4s %-26s %18s %18s\n", "4.", "CPU utilization", db, ab);

        // 5. Cache performance
        if (d_l1d == 0 && a_l1d == 0) {
            std::printf("  %-4s %-26s %18s %18s\n", "5.", "Cache misses",
                        "N/A", "N/A");
        } else {
            std::snprintf(db, 64, "%lu L1d / %lu LLC",
                          d_l1d / num_runs, d_llc / num_runs);
            std::snprintf(ab, 64, "%lu L1d / %lu LLC",
                          a_l1d / num_runs, a_llc / num_runs);
            std::printf("  %-4s %-26s %18s %18s\n", "5.", "Cache misses", db, ab);
        }

        print_separator();
        std::printf("\n");

        // Visualization if requested
        if (visualize) {
            std::printf("Generating visualization...\n");
            bench.visualize_path(dijk_runs[0], "Dijkstra - Warehouse Map");
            bench.visualize_path(astar_runs[0], "A* - Warehouse Map");
        }

        return 0;
    }

    // ── Single-config mode ──
    int    grid_size        = (argc > 1) ? std::atoi(argv[1]) : 30;
    double move_cost        = (argc > 2) ? std::atof(argv[2]) : 1.0;
    double heuristic_weight = (argc > 3) ? std::atof(argv[3]) : 1.0;
    int    num_runs         = (argc > 4) ? std::atoi(argv[4]) : 5;
    int    obstacle_pct     = (argc > 5) ? std::atoi(argv[5]) : 0;

    if (csv_mode) print_csv_header();
    run_config(grid_size, move_cost, heuristic_weight,
               num_runs, obstacle_pct, csv_mode);
    return 0;
}
