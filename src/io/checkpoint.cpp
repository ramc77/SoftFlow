#include "checkpoint.h"
#include "../engine/simulation.h"
#include "../lbm/advection_diffusion.h"
#include <fstream>
#include <cstring>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cstdint>

namespace softflow {

// Binary checkpoint format (version 3):
//
// HEADER:
//   magic:   "SFCK"  (4 bytes)
//   version: int     (= 3)
//   step:    int     (current timestep)
//   nx:      int     (lattice width)
//   ny:      int     (lattice height)
//   ncaps:   int     (number of capsules)
//
// LBM STATE:
//   f_data:  Real[nx * ny * 9]   (distribution functions)
//   rho:     Real[nx * ny]       (density)
//   ux:      Real[nx * ny]       (x-velocity)
//   uy:      Real[nx * ny]       (y-velocity)
//   flags:   CellType[nx * ny]   (cell type flags: FLUID, SOLID, etc.)
//
// CAPSULE STATE (for each capsule i = 0..ncaps-1):
//   id:          int
//   type_id:     int
//   num_nodes:   int
//   positions:   Real[num_nodes * 2]   (x,y pairs)
//   velocities:  Real[num_nodes * 2]   (vx,vy pairs)
//   rest_area:   Real
//   rest_perim:  Real
//   rest_lengths: Real[num_nodes]
//   periodic_nx: int
//
// ADHESION BONDS (if any):
//   nbonds:  int
//   bonds:   {capsule_i, node_i, capsule_j, node_j, rest_length, current_force} * nbonds
//
// SCALAR STATE (version 3+, present even when no scalar solver — has_scalar=0):
//   has_scalar:  int   (1 if scalar solver is active, else 0)
//   if has_scalar == 1:
//     n_species:    int
//     For each species s = 0..n_species-1:
//       g_data:  Real[nx * ny * 9]   (scalar distribution functions)
//       C_data:  Real[nx * ny]       (macroscopic concentration field)
//     n_tracked:    int              (size of capsule release/absorb arrays)
//     released:     Real[n_tracked]  (cumulative scalar released per capsule)
//     absorbed:     Real[n_tracked]  (cumulative scalar absorbed per capsule)

// Helper to write raw data
template<typename T>
static void writeVal(std::ofstream& out, const T& val) {
    out.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template<typename T>
static void writeArray(std::ofstream& out, const T* data, size_t count) {
    out.write(reinterpret_cast<const char*>(data), count * sizeof(T));
}

template<typename T>
static bool readVal(std::ifstream& in, T& val) {
    in.read(reinterpret_cast<char*>(&val), sizeof(T));
    return in.good();
}

static void writeString(std::ofstream& out, const std::string& str) {
    const uint64_t n = str.size();
    writeVal(out, n);
    out.write(str.data(), static_cast<std::streamsize>(n));
}

template<typename T>
static bool readArray(std::ifstream& in, T* data, size_t count) {
    in.read(reinterpret_cast<char*>(data), count * sizeof(T));
    return in.good();
}

bool Checkpoint::save(const Simulation& sim, const std::string& filename) {
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) {
        std::cerr << "Checkpoint: cannot open " << filename << " for writing\n";
        return false;
    }

    const auto& params = sim.params();
    int nx = params.nx;
    int ny = params.ny;
    int step = sim.currentStep();
    const auto& field = sim.lbmSolver().field();
    const auto& caps = sim.capsules();
    int ncaps = caps.numCapsules();

    // ── Header ──
    out.write("SFCK", 4);
    int version = 5;
    writeVal(out, version);
    writeVal(out, step);
    writeVal(out, nx);
    writeVal(out, ny);
    writeVal(out, ncaps);

    // ── LBM distributions (the critical state) ──
    int nxy = nx * ny;
    writeArray(out, field.fData(), nxy * D2Q9::Q);

    // ── Macroscopic fields ──
    writeArray(out, field.rhoData(), nxy);
    writeArray(out, field.uxData(), nxy);
    writeArray(out, field.uyData(), nxy);

    // ── Cell type flags ──
    writeArray(out, field.cellTypeData(), nxy);

    // ── Capsule state ──
    for (int c = 0; c < ncaps; ++c) {
        const auto& cap = caps[c];
        int id = cap.getId();
        int tid = cap.getTypeId();
        int nn = cap.numNodes();
        int pnx = cap.getPeriodicX();

        writeVal(out, id);
        writeVal(out, tid);
        writeVal(out, nn);

        // Positions
        const auto& pos = cap.positions();
        for (int k = 0; k < nn; ++k) {
            writeVal(out, pos[k].x);
            writeVal(out, pos[k].y);
        }

        // Velocities
        const auto& vel = cap.velocities();
        for (int k = 0; k < nn; ++k) {
            writeVal(out, vel[k].x);
            writeVal(out, vel[k].y);
        }

        // Rest state
        Real rarea = cap.area();   // We'll store current area as proxy
        Real rperim = cap.perimeter();
        writeVal(out, rarea);
        writeVal(out, rperim);
        writeVal(out, pnx);
        // v5: Kelvin-Voigt history (needed for bit-exact restarts)
        const auto& pl = cap.prevLengths();
        int has_prev = cap.hasPrevLengths() ? 1 : 0;
        writeVal(out, has_prev);
        writeArray(out, pl.data(), pl.size());
    }

    // ── Adhesion bonds ──
    const auto* adh = sim.adhesion();
    if (adh) {
        const auto& bonds = adh->getBonds();
        int nbonds = static_cast<int>(bonds.size());
        writeVal(out, nbonds);
        for (const auto& b : bonds) {
            int ak = static_cast<int>(b.a.kind), bk = static_cast<int>(b.b.kind);
            writeVal(out, ak); writeVal(out, b.a.index); writeVal(out, b.a.site);
            writeVal(out, bk); writeVal(out, b.b.index); writeVal(out, b.b.site);
            writeVal(out, b.rest_length);
            writeVal(out, b.current_force);
        }
    } else {
        int nbonds = 0;
        writeVal(out, nbonds);
    }

    const AdvectionDiffusion* ad = sim.advectionDiffusion();
    int has_scalar = (ad != nullptr) ? 1 : 0;
    writeVal(out, has_scalar);
    if (has_scalar) {
        int n_species = ad->getNumSpecies();
        writeVal(out, n_species);
        for (int s = 0; s < n_species; ++s) {
            writeArray(out, ad->gData(s), ad->gSize(s));           // g distributions
            writeArray(out, ad->concentrationData(s), nxy);        // C field
        }
        int n_tracked = ad->numCapsuleTracked();
        writeVal(out, n_tracked);
        writeArray(out, ad->capsuleReleasedData(), n_tracked);     // cumulative released
        writeArray(out, ad->capsuleAbsorbedData(), n_tracked);     // cumulative absorbed

        // Version 4: particle chemical mass M_p + surface coverage Γ
        int n_mp = ad->numMpTracked();
        writeVal(out, n_mp);
        if (n_mp > 0)
            writeArray(out, ad->capsuleMpData(), n_mp);
        int n_gamma = ad->totalGammaNodes();
        writeVal(out, n_gamma);
        if (n_gamma > 0)
            writeArray(out, ad->gammaData(), n_gamma);
    }

    // ── v5 extras: random streams, contact history, monitor state ──
    writeString(out, sim.rngRegistry().serialize());
    {
        std::ostringstream os;
        if (adh) os << adh->rng();
        writeString(out, os.str());
    }
    {
        const auto& hist = sim.repulsion().history();
        int nh = static_cast<int>(hist.size());
        writeVal(out, nh);
        int stamp = sim.repulsion().stamp();
        writeVal(out, stamp);
        for (const auto& h : hist) {
            // Sorted keys: the file does not depend on hash-map order.
            std::vector<std::pair<uint64_t, Vec2d>> items;
            for (const auto& kv : h) items.push_back({kv.first, kv.second.xi});
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            uint64_t n = items.size();
            writeVal(out, n);
            for (const auto& it : items) { writeVal(out, it.first); writeVal(out, it.second.x); writeVal(out, it.second.y); }
        }
    }
    {
        auto rngs = const_cast<Simulation&>(sim).dynamicInserterRngs();
        int n = static_cast<int>(rngs.size());
        writeVal(out, n);
        for (auto* r : rngs) { std::ostringstream os; os << *r; writeString(out, os.str()); }
    }
    {
        const auto* mon = sim.clogMonitor();
        int has = mon ? 1 : 0;
        writeVal(out, has);
        if (mon) writeString(out, mon->serializeState());
    }

    out.close();
    std::cout << "Checkpoint saved: step " << step << ", " << ncaps
              << " capsules" << (has_scalar ? ", scalar state (v4)" : "") << " → " << filename << std::endl;
    return true;
}

bool Checkpoint::load(Simulation& sim, const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Checkpoint: cannot open " << filename << " for reading\n";
        return false;
    }

    // ── Header ──
    char magic[4];
    in.read(magic, 4);
    if (std::strncmp(magic, "SFCK", 4) != 0) {
        std::cerr << "Checkpoint: invalid magic (not a SoftFlow checkpoint)\n";
        return false;
    }

    int version;
    readVal(in, version);
    if (version < 2 || version > 5) {
        std::cerr << "Checkpoint: unsupported version " << version
                  << " (expected 2 to 5)\n";
        return false;
    }
    if (version < 5 && sim.adhesion()) {
        // v1.1 bonds lived on membrane nodes and the adhesion random stream
        // was not saved: such a restart cannot reproduce the run.
        std::cerr << "Checkpoint: version " << version << " files cannot restart an "
                     "adhesion run in v1.2 (node-based bonds, no RNG state). Restart from "
                     "a v5 checkpoint or from t = 0.\n";
        return false;
    }
    if (version == 2) {
        std::cerr << "Checkpoint: loading version 2 file — scalar transport state "
                     "will be reset to initial values (no scalar data in v2 files)\n";
    }

    int step, nx, ny, ncaps;
    readVal(in, step);
    readVal(in, nx);
    readVal(in, ny);
    readVal(in, ncaps);

    // Validate against current simulation
    const auto& params = sim.params();
    if (nx != params.nx || ny != params.ny) {
        std::cerr << "Checkpoint: domain mismatch. File has " << nx << "x" << ny
                  << " but simulation is " << params.nx << "x" << params.ny << "\n";
        return false;
    }

    int sim_ncaps = sim.capsules().numCapsules();
    if (ncaps != sim_ncaps) {
        std::cerr << "Checkpoint: capsule count mismatch. File has " << ncaps
                  << " but simulation has " << sim_ncaps << "\n";
        return false;
    }

    // ── Restore step counter ──
    sim.setCurrentStep(step);

    // ── Restore LBM distributions ──
    auto& field = sim.lbmSolver().field();
    int nxy = nx * ny;
    readArray(in, field.fData(), nxy * D2Q9::Q);

    // ── Restore macroscopic fields ──
    readArray(in, field.rhoData(), nxy);
    readArray(in, field.uxData(), nxy);
    readArray(in, field.uyData(), nxy);

    // ── Restore cell type flags ──
    readArray(in, field.cellTypeData(), nxy);

    // ── Restore capsule state ──
    auto& caps = sim.capsules();
    for (int c = 0; c < ncaps; ++c) {
        auto& cap = caps[c];
        int id, tid, nn, pnx;
        readVal(in, id);
        readVal(in, tid);
        readVal(in, nn);

        if (nn != cap.numNodes()) {
            std::cerr << "Checkpoint: node count mismatch for capsule " << c
                      << ". File has " << nn << ", sim has " << cap.numNodes() << "\n";
            return false;
        }

        // Positions
        auto& pos = cap.positions();
        for (int k = 0; k < nn; ++k) {
            readVal(in, pos[k].x);
            readVal(in, pos[k].y);
        }

        // Velocities
        auto& vel = cap.velocities();
        for (int k = 0; k < nn; ++k) {
            readVal(in, vel[k].x);
            readVal(in, vel[k].y);
        }

        // Skip rest state fields (we keep the original rest state)
        Real dummy_area, dummy_perim;
        int dummy_pnx;
        readVal(in, dummy_area);
        readVal(in, dummy_perim);
        readVal(in, dummy_pnx);
        if (version >= 5) {
            int has_prev = 0;
            readVal(in, has_prev);
            std::vector<Real> pl(nn);
            readArray(in, pl.data(), pl.size());
            cap.setPrevLengths(pl, has_prev != 0);
        }
    }

    // ── Restore adhesion bonds ──
    int nbonds;
    readVal(in, nbonds);
    auto* adh = sim.adhesion();
    if (adh) adh->getBondsMutable().clear();   // never keep stale bonds (v1.1 kept them when nbonds == 0)
    if (version >= 5) {
        std::vector<Bond> bonds(nbonds);
        for (auto& b : bonds) {
            int ak = 0, bk = 0;
            readVal(in, ak); readVal(in, b.a.index); readVal(in, b.a.site);
            readVal(in, bk); readVal(in, b.b.index); readVal(in, b.b.site);
            b.a.kind = static_cast<AnchorKind>(ak);
            b.b.kind = static_cast<AnchorKind>(bk);
            readVal(in, b.rest_length);
            readVal(in, b.current_force);
        }
        if (adh) {
            adh->getBondsMutable() = bonds;
            adh->syncAfterExternalChange(sim.capsules(), sim.wallYBottom(), sim.wallYTop(),
                                         sim.periodicNx(), params.nx);
        } else if (nbonds > 0) {
            std::cerr << "Checkpoint: file has bonds but adhesion is off; bonds ignored\n";
        }
    } else {
        // v2-v4 legacy bond records (only reachable without adhesion).
        for (int b = 0; b < nbonds; ++b) {
            int i4[4]; Real r2[2];
            readArray(in, i4, 4); readArray(in, r2, 2);
        }
    }

    if (version >= 3) {
        int has_scalar = 0;
        readVal(in, has_scalar);
        AdvectionDiffusion* ad = sim.advectionDiffusion();

        if (has_scalar && ad) {
            int n_species = 0;
            readVal(in, n_species);
            if (n_species != ad->getNumSpecies()) {
                std::cerr << "Checkpoint: scalar species count mismatch. "
                          << "File has " << n_species << ", sim has "
                          << ad->getNumSpecies() << "\n";
                return false;
            }
            for (int s = 0; s < n_species; ++s) {
                readArray(in, ad->gData(s), ad->gSize(s));          // g distributions
                readArray(in, ad->concentrationData(s), nxy);       // C field
            }
            int n_tracked = 0;
            readVal(in, n_tracked);
            // Resize to match checkpoint (capsule_released_ may be 0 before first step)
            if (n_tracked > 0) {
                ad->prepareCapsuleTrackersForLoad(n_tracked);
                readArray(in, ad->capsuleReleasedData(), n_tracked);    // cumulative released
                readArray(in, ad->capsuleAbsorbedData(), n_tracked);    // cumulative absorbed
            }

            // Version 4: particle mass M_p + surface coverage Γ
            if (version >= 4) {
                int n_mp = 0;
                readVal(in, n_mp);
                if (n_mp > 0)
                    readArray(in, ad->prepareMpForLoad(n_mp), n_mp);
                int n_gamma = 0;
                readVal(in, n_gamma);
                if (n_gamma > 0) {
                    Real* gptr = ad->prepareGammaFlatForLoad(n_gamma);
                    readArray(in, gptr, n_gamma);
                    ad->syncGammaFromFlat(sim.capsules());
                }
            }
        } else if (has_scalar && !ad) {
            std::cerr << "Checkpoint: file contains scalar state but sim has no "
                         "scalar solver — scalar state will be ignored\n";
        }
    }

    if (version >= 5) {
        auto readString = [&](std::string& str) {
            uint64_t n = 0;
            if (!readVal(in, n)) return false;
            str.assign(n, '\0');
            in.read(&str[0], static_cast<std::streamsize>(n));
            return static_cast<bool>(in);
        };
        std::string reg, adh_rng;
        readString(reg);
        sim.rngRegistry().deserialize(reg);
        readString(adh_rng);
        if (adh && !adh_rng.empty()) {
            std::istringstream is(adh_rng);
            std::mt19937_64 r;
            is >> r;
            adh->setRng(r);
        }
        int nh = 0, stamp = 0;
        readVal(in, nh);
        readVal(in, stamp);
        auto& hist = sim.repulsion().historyMutable();
        hist.assign(nh, {});
        for (int c = 0; c < nh; ++c) {
            uint64_t n = 0;
            readVal(in, n);
            for (uint64_t i = 0; i < n; ++i) {
                uint64_t key; Real x, y;
                readVal(in, key); readVal(in, x); readVal(in, y);
                RepulsionForce::Spring sp; sp.xi = {x, y}; sp.stamp = stamp;
                hist[c][key] = sp;
            }
        }
        sim.repulsion().setStamp(stamp);
        int nrng = 0;
        readVal(in, nrng);
        auto rngs = sim.dynamicInserterRngs();
        for (int i = 0; i < nrng; ++i) {
            std::string st;
            readString(st);
            if (i < static_cast<int>(rngs.size())) { std::istringstream is(st); is >> *rngs[i]; }
        }
        int has_mon = 0;
        readVal(in, has_mon);
        if (has_mon) {
            std::string st;
            readString(st);
            if (sim.clogMonitor()) sim.clogMonitor()->deserializeState(st);
        }
        if (!in) {
            std::cerr << "Checkpoint: truncated v5 extras in " << filename << "\n";
            return false;
        }
    }

    in.close();
    std::cout << "Checkpoint loaded: step " << step << ", " << ncaps
              << " capsules ← " << filename << std::endl;
    return true;
}

} // namespace softflow
