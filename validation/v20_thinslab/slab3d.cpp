// slab3d.cpp - independent 3D reference solver for the SoftFlow v2.0
// quasi-2D validation (thin-slab runs).
//
// D3Q19 lattice Boltzmann, TRT collision with the "magic" parameter
// Lambda = 3/16 (Ginzburg, Verhaeghe & d'Humieres, Commun. Comput. Phys. 3,
// 427 (2008)): half-way bounce-back walls then sit exactly half-way between
// nodes for Poiseuille and Couette flow, independent of tau. Guo forcing
// split into its symmetric/antisymmetric parts (Guo, Zheng & Shi, PRE 65,
// 046308 (2002); Seta, PRE 87, 063304 (2013) for TRT).
//
// Geometry: periodic in x and y; two plates (half-way bounce-back, optional
// tangential velocity) bound z, the gap is H = nz (walls at z = -1/2 and
// nz - 1/2). One solid disc (cylinder of radius R, axis along z) of
// thickness b = nz - film_bot - film_top sits at (nx/2, ny/2), fixed in the
// computational frame; the disc may span the gap (b = H: a full-height post).
//
// Output (text): steady momentum-exchange force on the disc, disc voxel
// count, mean fluid velocity, and the depth-averaged velocity field
// (binary float32 files ubar_x.bin, ubar_y.bin, nx*ny row-major, y slowest;
// disc voxels count as zero velocity in the frame of the solver).
//
// Usage: slab3d nx ny nz R film_bot film_top tau fx u_plate steps out_dir
//   fx      : body force (per volume) along x on the fluid
//   u_plate : x velocity of both plates
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const int Q = 19;
static const int cx[Q] = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
static const int cy[Q] = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
static const int cz[Q] = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
static const double wq[Q] = {1.0/3,
    1.0/18,1.0/18,1.0/18,1.0/18,1.0/18,1.0/18,
    1.0/36,1.0/36,1.0/36,1.0/36,1.0/36,1.0/36,1.0/36,1.0/36,1.0/36,1.0/36,1.0/36,1.0/36};
static int opp[Q];

int main(int argc, char** argv) {
    if (argc < 12) {
        std::fprintf(stderr, "usage: slab3d nx ny nz R film_bot film_top tau fx u_plate steps out_dir\n");
        return 1;
    }
    const int nx = std::atoi(argv[1]), ny = std::atoi(argv[2]), nz = std::atoi(argv[3]);
    const double R = std::atof(argv[4]);
    const int fb = std::atoi(argv[5]), ft = std::atoi(argv[6]);
    const double tau = std::atof(argv[7]), fx = std::atof(argv[8]), up = std::atof(argv[9]);
    const int steps = std::atoi(argv[10]);
    const std::string out = argv[11];
    mkdir(out.c_str(), 0755);
    for (int i = 0; i < Q; ++i)
        for (int j = 0; j < Q; ++j)
            if (cx[i] == -cx[j] && cy[i] == -cy[j] && cz[i] == -cz[j]) opp[i] = j;

    const double lp = 1.0 / tau;                       // even rate
    const double Lambda = 3.0 / 16.0;
    const double lm = 1.0 / (Lambda / (tau - 0.5) + 0.5); // odd rate
    const double nu = (tau - 0.5) / 3.0;

    const size_t N = (size_t)nx * ny * nz;
    auto id = [&](int x, int y, int z) { return ((size_t)z * ny + y) * nx + x; };
    std::vector<unsigned char> solid(N, 0);
    const double xc = 0.5 * nx - 0.5, yc = 0.5 * ny - 0.5;  // disc centre between nodes
    long nvox_fp = 0;
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            const double dx = x - xc, dy = y - yc;
            if (R > 0 && dx * dx + dy * dy < R * R) {
                ++nvox_fp;
                for (int z = fb; z < nz - ft; ++z) solid[id(x, y, z)] = 1;
            }
        }
    const int b = nz - fb - ft;
    std::vector<double> f(N * Q), g(N * Q);
    // initial state: uniform velocity u_plate (Galilean frame of the disc)
    auto feq = [&](int i, double rho, double ux, double uy, double uz) {
        const double cu = cx[i] * ux + cy[i] * uy + cz[i] * uz;
        const double u2 = ux * ux + uy * uy + uz * uz;
        return wq[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
    };
    for (size_t n = 0; n < N; ++n)
        for (int i = 0; i < Q; ++i) f[n * Q + i] = solid[n] ? 0.0 : feq(i, 1.0, up, 0.0, 0.0);

    double Fprev = 0.0, Fx = 0.0, Fy = 0.0, Fz = 0.0;
    int s_done = 0;
    FILE* log = std::fopen((out + "/history.txt").c_str(), "w");
    for (int s = 1; s <= steps; ++s) {
        // collide (in place into f -> post-collision)
#pragma omp parallel for schedule(static)
        for (long long nn = 0; nn < (long long)N; ++nn) {
            const size_t n = (size_t)nn;
            if (solid[n]) continue;
            double* fi = &f[n * Q];
            double rho = 0, jx = 0, jy = 0, jz = 0;
            for (int i = 0; i < Q; ++i) { rho += fi[i]; jx += fi[i] * cx[i]; jy += fi[i] * cy[i]; jz += fi[i] * cz[i]; }
            const double ux = (jx + 0.5 * fx) / rho, uy = jy / rho, uz = jz / rho;
            double fe[Q], S[Q];
            for (int i = 0; i < Q; ++i) {
                fe[i] = feq(i, rho, ux, uy, uz);
                const double cu = cx[i] * ux + cy[i] * uy + cz[i] * uz;
                // Guo source: w [ (c-u)/cs2 + (c.u) c / cs4 ] . F, F = (fx,0,0)
                S[i] = wq[i] * fx * (3.0 * (cx[i] - ux) + 9.0 * cu * cx[i]);
            }
            double fo[Q];
            for (int i = 0; i < Q; ++i) {
                const int j = opp[i];
                const double fp = 0.5 * (fi[i] + fi[j]), fm = 0.5 * (fi[i] - fi[j]);
                const double ep = 0.5 * (fe[i] + fe[j]), em = 0.5 * (fe[i] - fe[j]);
                const double sp = 0.5 * (S[i] + S[j]), sm = 0.5 * (S[i] - S[j]);
                fo[i] = fi[i] - lp * (fp - ep) - lm * (fm - em) + (1.0 - 0.5 * lp) * sp + (1.0 - 0.5 * lm) * sm;
            }
            for (int i = 0; i < Q; ++i) fi[i] = fo[i];
        }
        // stream (pull) with bounce-back; momentum exchange on the disc
        double sfx = 0, sfy = 0, sfz = 0;
#pragma omp parallel for schedule(static) reduction(+:sfx,sfy,sfz)
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    const size_t n = id(x, y, z);
                    if (solid[n]) continue;
                    for (int i = 0; i < Q; ++i) {
                        const int zs = z - cz[i];
                        if (zs < 0 || zs >= nz) {
                            // plate: moving-wall bounce-back (Ladd 1994)
                            g[n * Q + i] = f[n * Q + opp[i]] + 6.0 * wq[i] * 1.0 * (cx[i] * up);
                            continue;
                        }
                        const int xs = (x - cx[i] + nx) % nx, ys = (y - cy[i] + ny) % ny;
                        const size_t m = id(xs, ys, zs);
                        if (solid[m]) {
                            const double fo = f[n * Q + opp[i]];
                            g[n * Q + i] = fo;
                            // population opp[i] went to the solid and came back as i
                            sfx += 2.0 * fo * cx[opp[i]];
                            sfy += 2.0 * fo * cy[opp[i]];
                            sfz += 2.0 * fo * cz[opp[i]];
                        } else {
                            g[n * Q + i] = f[m * Q + i];
                        }
                    }
                }
        std::swap(f, g);
        Fx = sfx; Fy = sfy; Fz = sfz;
        s_done = s;
        if (s % 250 == 0) {
            std::fprintf(log, "%d %.12e %.12e\n", s, Fx, Fy);
            std::fflush(log);
            const double rel = std::fabs(Fx - Fprev) / std::max(std::fabs(Fx), 1e-300);
            if (s >= 2000 && rel < 1e-7) break;
            Fprev = Fx;
        }
    }
    std::fclose(log);
    // depth-averaged velocity and mean fluid velocity
    std::vector<float> ubx((size_t)nx * ny, 0.f), uby((size_t)nx * ny, 0.f);
    double umean = 0.0; long nfl = 0;
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            double sx = 0, sy = 0;
            for (int z = 0; z < nz; ++z) {
                const size_t n = id(x, y, z);
                if (solid[n]) continue;
                const double* fi = &f[n * Q];
                double rho = 0, jx = 0, jy = 0;
                for (int i = 0; i < Q; ++i) { rho += fi[i]; jx += fi[i] * cx[i]; jy += fi[i] * cy[i]; }
                const double ux = (jx + 0.5 * fx) / rho, uy = jy / rho;
                sx += ux; sy += uy; umean += ux; ++nfl;
            }
            ubx[(size_t)y * nx + x] = (float)(sx / nz);
            uby[(size_t)y * nx + x] = (float)(sy / nz);
        }
    FILE* fo = std::fopen((out + "/ubar_x.bin").c_str(), "wb");
    std::fwrite(ubx.data(), sizeof(float), ubx.size(), fo); std::fclose(fo);
    fo = std::fopen((out + "/ubar_y.bin").c_str(), "wb");
    std::fwrite(uby.data(), sizeof(float), uby.size(), fo); std::fclose(fo);
    FILE* res = std::fopen((out + "/result.txt").c_str(), "w");
    std::fprintf(res, "nx %d\nny %d\nnz %d\nR %.6f\nfilm_bot %d\nfilm_top %d\nb %d\ntau %.6f\nnu %.10f\nfx %.10e\n"
                      "u_plate %.10e\nsteps %d\nFx %.12e\nFy %.12e\nFz %.12e\nnvox_footprint %ld\n"
                      "R_eff %.6f\nV_disc %ld\numean_fluid %.12e\n",
                 nx, ny, nz, R, fb, ft, b, tau, nu, fx, up, s_done, Fx, Fy, Fz, nvox_fp,
                 std::sqrt(nvox_fp / M_PI), nvox_fp * (long)b, umean / std::max(nfl, 1L));
    std::fclose(res);
    std::printf("done %s steps %d Fx %.8e\n", out.c_str(), s_done, Fx);
    return 0;
}
