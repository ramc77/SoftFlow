// q2d_disc.cpp - SoftFlow v2.0 quasi-2D counterpart of the slab3d runs:
// one free, nearly rigid disc (thickness b, films h1/h2) in a periodic box
// between plates H apart, driven by a uniform body force fx (pressure
// gradient). Prints the steady particle velocity and writes the lattice
// (depth-averaged) velocity field ux.bin / uy.bin (float32, ny x nx).
//
// Usage: q2d_disc L R H h1 h2 tau fx steps out_dir [mode]
//   mode = 1: full-height post (fixed obstacle) instead of a particle
//   mode = 2: sedimentation: no flow drive; in-plane gravity fx on the
//             particle only (density 1.1, i.e. 3D force 0.1 fx A b)
#include "engine/simulation.h"
#include "geometry/channel_builder.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <sys/stat.h>

using namespace softflow;

int main(int argc, char** argv) {
    if (argc < 10) { std::fprintf(stderr, "usage: q2d_disc L R H h1 h2 tau fx steps out_dir [post]\n"); return 1; }
    const int L = std::atoi(argv[1]);
    const double R = std::atof(argv[2]), H = std::atof(argv[3]);
    const double h1 = std::atof(argv[4]), h2 = std::atof(argv[5]);
    const double tau = std::atof(argv[6]), fx = std::atof(argv[7]);
    const int steps = std::atoi(argv[8]);
    const std::string out = argv[9];
    const int mode = (argc > 10) ? std::atoi(argv[10]) : 0;
    const bool post = (mode == 1);
    mkdir(out.c_str(), 0755);
    SimulationParams p;
    p.nx = L; p.ny = L;
    p.fluid.tau = tau;
    p.fluid.boundary_type = BoundaryType::PERIODIC;
    p.fluid.periodic_y = true;
    p.fluid.collision_model = CollisionModel::MRT;
    p.fluid.body_force_x = (mode == 2) ? 0.0 : fx;
    if (mode == 2) {
        p.fluid.gravity_x = fx;
        p.fluid.apply_gravity_to_fluid = false;
        p.fluid.apply_gravity_to_capsules = true;
    }
    p.quasi2d.enabled = true;
    p.quasi2d.gap = H;
    p.quasi2d.gap_inertia = false;      // Stokes comparison
    p.output_dir = out + "/sf";
    p.output_interval = 0; p.probe_dump_every = 0; p.stats_dump_every = 0;
    p.enable_profiling = false; p.enable_stability_checks = false;
    p.rng_seed = 1;
    const double xc = 0.5 * L - 0.5, yc = 0.5 * L - 0.5;
    Simulation sim(p);
    if (post) {
        ChannelBuilder cb(L, L);
        cb.setBoundaryType(BoundaryType::PERIODIC);
        cb.addCirclePillar(xc, yc, R);
        sim.setChannelBuilder(cb);
    } else {
        MembraneParams mp;
        mp.model = MembraneModel::HOOKEAN;
        mp.k_stretch = 0.02;            // 3D surface modulus (mapped to the ring)
        mp.k_bend = 0.05;
        mp.k_area = 0.5;
        mp.q2d.thickness = H - h1 - h2;
        mp.q2d.film_bottom = h1;
        mp.q2d.film_top = h2;
        if (mode == 2) mp.density = 1.1;
        sim.addCapsule(Vec2d{xc, yc}, R, 0, mp, 0);
    }
    sim.initialize();
    double Uacc = 0.0; int nacc = 0; double Uprev = 0.0;
    int s = 0;
    for (s = 1; s <= steps; ++s) {
        sim.step();
        if (!post && s > steps - 500) {
            const auto& cap = sim.capsules()[0];
            double u = 0; for (int k = 0; k < cap.numNodes(); ++k) u += cap.nodeVelocity(k).x;
            Uacc += u / cap.numNodes(); ++nacc;
        }
    }
    const auto& f = sim.lbmSolver().field();
    std::vector<float> ux((size_t)L * L), uy((size_t)L * L);
    double um = 0;
    for (int y = 0; y < L; ++y) for (int x = 0; x < L; ++x) {
        ux[(size_t)y * L + x] = (float)f.getUx(x, y); uy[(size_t)y * L + x] = (float)f.getUy(x, y);
        um += f.getUx(x, y);
    }
    FILE* fo = std::fopen((out + "/ux.bin").c_str(), "wb"); std::fwrite(ux.data(), 4, ux.size(), fo); std::fclose(fo);
    fo = std::fopen((out + "/uy.bin").c_str(), "wb"); std::fwrite(uy.data(), 4, uy.size(), fo); std::fclose(fo);
    FILE* r = std::fopen((out + "/result.txt").c_str(), "w");
    std::fprintf(r, "L %d\nR %.6f\nH %.6f\nh1 %.6f\nh2 %.6f\ntau %.6f\nfx %.10e\nsteps %d\nU %.12e\numean %.12e\n",
                 L, R, H, h1, h2, tau, fx, steps, nacc ? Uacc / nacc : 0.0, um / ((double)L * L));
    if (!post) {
        const auto& cap = sim.capsules()[0];
        std::fprintf(r, "F3D %.12e\n", (mode == 2) ? 0.1 * fx * cap.area() * cap.q2dThickness() : 0.0);
        std::fprintf(r, "area %.6f\nd_eff %.6f\nD %.6f\nvscale %.6f\nkappa_in %.6e\nnodes %d\n", cap.area(),
                     cap.q2dEffectiveDepth(), cap.q2dDepth(), cap.q2dVelocityScale(), cap.q2dFrictionRate(), cap.numNodes());
    }
    std::fclose(r);
    std::printf("done %s U %.8e umean %.8e\n", out.c_str(), nacc ? Uacc / nacc : 0.0, um / ((double)L * L));
    return 0;
}
