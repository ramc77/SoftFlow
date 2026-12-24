// q2d_crystal.cpp - 1D crystal of confined discs in a quasi-2D channel
// (SoftFlow v2.0), for the phonon test against the point-dipole theory of
// Beatus, Tlusty & Bar-Ziv (Nature Physics 2, 743 (2006)).
//
// N discs (thickness b, films h1/h2) on the centre line of a channel of
// width W (walls at y = 0.5 and W + 0.5), x periodic with period N a,
// driven by a uniform body force. Mode m (k = 2 pi m / (N a)) is excited
// with amplitude eps along x (mode 0) or y (mode 1). Writes the centroids
// every `every` steps to traj.csv (t, x_0, y_0, x_1, y_1, ...), and with
// N = 1 the final velocity field (ux.bin, uy.bin, float32, ny x nx).
//
// dir = 2 / 3: instead of a crystal, a PAIR of discs (N = 2) a distance eps
// apart along x (2) or y (3), centred in the channel (pair-interaction test).
//
// Usage: q2d_crystal N a W R H h1 h2 tau fx dir m eps steps every out
#include "engine/simulation.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <sys/stat.h>

using namespace softflow;

int main(int argc, char** argv) {
    if (argc < 16) {
        std::fprintf(stderr, "usage: q2d_crystal N a W R H h1 h2 tau fx dir m eps steps every out\n");
        return 1;
    }
    const int N = std::atoi(argv[1]);
    const double a = std::atof(argv[2]);
    const int W = std::atoi(argv[3]);
    const double R = std::atof(argv[4]), H = std::atof(argv[5]);
    const double h1 = std::atof(argv[6]), h2 = std::atof(argv[7]);
    const double tau = std::atof(argv[8]), fx = std::atof(argv[9]);
    const int dir = std::atoi(argv[10]), m = std::atoi(argv[11]);
    const double eps = std::atof(argv[12]);
    const int steps = std::atoi(argv[13]), every = std::atoi(argv[14]);
    const std::string out = argv[15];
    mkdir(out.c_str(), 0755);
    const int nx = static_cast<int>(std::lround(N * a));
    const int ny = W + 2;
    SimulationParams p;
    p.nx = nx; p.ny = ny;
    p.fluid.tau = tau;
    p.fluid.boundary_type = BoundaryType::PERIODIC;
    p.fluid.periodic_y = false;
    p.fluid.collision_model = CollisionModel::MRT;
    p.fluid.body_force_x = fx;
    p.quasi2d.enabled = true;
    p.quasi2d.gap = H;
    p.quasi2d.gap_inertia = false;
    p.output_dir = out + "/sf";
    p.output_interval = 0; p.probe_dump_every = 0; p.stats_dump_every = 0;
    p.enable_profiling = false; p.enable_stability_checks = false;
    p.rng_seed = 1;
    Simulation sim(p);
    MembraneParams mp;
    mp.model = MembraneModel::HOOKEAN;
    mp.k_stretch = 0.02;
    mp.k_bend = 0.05;
    mp.k_area = 0.5;
    mp.q2d.thickness = H - h1 - h2;
    mp.q2d.film_bottom = h1;
    mp.q2d.film_top = h2;
    const double yc = 0.5 * (ny - 1);
    const double k = 2.0 * M_PI * m / (N * a);
    if (dir >= 2) {
        const double xm = 0.5 * nx;
        for (int n = 0; n < 2; ++n) {
            const double sgn = n ? 0.5 : -0.5;
            sim.addCapsule(Vec2d{xm + (dir == 2 ? sgn * eps : 0.0), yc + (dir == 3 ? sgn * eps : 0.0)}, R, 0, mp, 0);
        }
    }
    for (int n = 0; n < (dir >= 2 ? 0 : N); ++n) {
        const double d = eps * std::cos(k * n * a);
        const double x = (n + 0.5) * a + (dir == 0 ? d : 0.0);
        const double y = yc + (dir == 1 ? d : 0.0);
        sim.addCapsule(Vec2d{x, y}, R, 0, mp, 0);
    }
    sim.initialize();
    FILE* tr = std::fopen((out + "/traj.csv").c_str(), "w");
    auto dump = [&](int s) {
        std::fprintf(tr, "%d", s);
        for (int n = 0; n < N; ++n) {
            const auto& cap = sim.capsules()[n];
            const auto uw = cap.unwrappedPositions();
            double cx = 0, cy = 0;
            for (const auto& q : uw) { cx += q.x; cy += q.y; }
            cx /= uw.size(); cy /= uw.size();
            std::fprintf(tr, ",%.10f,%.10f", cx, cy);
        }
        std::fprintf(tr, "\n");
    };
    dump(0);
    double Uacc = 0; int nacc = 0;
    for (int s = 1; s <= steps; ++s) {
        sim.step();
        if (s % every == 0) { dump(s); std::fflush(tr); }
        if (s > steps / 2) {
            double u = 0; int cnt = 0;
            for (int n = 0; n < N; ++n) {
                const auto& cap = sim.capsules()[n];
                for (int q = 0; q < cap.numNodes(); ++q) { u += cap.nodeVelocity(q).x; ++cnt; }
            }
            Uacc += u / cnt; ++nacc;
        }
    }
    std::fclose(tr);
    const auto& f = sim.lbmSolver().field();
    if (N == 1) {
        std::vector<float> ux((size_t)nx * ny), uy((size_t)nx * ny);
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
            ux[(size_t)y * nx + x] = (float)f.getUx(x, y); uy[(size_t)y * nx + x] = (float)f.getUy(x, y);
        }
        FILE* fo = std::fopen((out + "/ux.bin").c_str(), "wb"); std::fwrite(ux.data(), 4, ux.size(), fo); std::fclose(fo);
        fo = std::fopen((out + "/uy.bin").c_str(), "wb"); std::fwrite(uy.data(), 4, uy.size(), fo); std::fclose(fo);
    }
    FILE* r = std::fopen((out + "/result.txt").c_str(), "w");
    std::fprintf(r, "N %d\na %.6f\nW %d\nR %.6f\nH %.6f\nh1 %.6f\nh2 %.6f\ntau %.6f\nfx %.10e\ndir %d\nm %d\neps %.6f\n"
                    "steps %d\nnx %d\nny %d\nU %.12e\n", N, a, W, R, H, h1, h2, tau, fx, dir, m, eps, steps,
                 nx, ny, nacc ? Uacc / nacc : 0.0);
    std::fclose(r);
    std::printf("done %s U %.8e\n", out.c_str(), nacc ? Uacc / nacc : 0.0);
    return 0;
}
