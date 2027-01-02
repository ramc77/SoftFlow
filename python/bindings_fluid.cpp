// Python bindings for the SoftFlow 3.0 lattice Boltzmann fluid (src/nd/fluid.h),
// one class per lattice. Arrays come back as NumPy arrays of shape
// (nz, ny, nx), index [z, y, x]; nz = 1 for D2Q9. The front end is
// pysoftflow.SoftFlowSimulation with domain(..., dim=3).
#include <algorithm>
#include <tuple>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "../src/nd/fluid.h"
#include "../src/nd/spheres.h"
#include "../src/nd/scalar3d.h"
#include "../src/nd/checkpoint_io.h"
#ifdef SOFTFLOW_HAVE_MPI
#include "../src/nd/fluid_mpi.h"
#endif

namespace py = pybind11;
using namespace softflow;
using namespace softflow::nd;

namespace {

template <class F>
py::array_t<Real> field3(const F& f, const std::vector<Real>& v) {
    const auto& g = f.grid();
    py::array_t<Real> out({g.n[2], g.n[1], g.n[0]});
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
}

std::vector<Real> flat(const py::array_t<Real, py::array::c_style | py::array::forcecast>& a, size_t n,
                       const char* what) {
    if (static_cast<size_t>(a.size()) != n)
        throw py::value_error(std::string(what) + ": wrong number of values");
    return std::vector<Real>(a.data(), a.data() + n);
}

template <class L>
void bindFluid(py::module_& m, const char* name) {
    using F = LBFluid<L>;
    py::class_<F>(m, name)
        .def(py::init<const LBFluidParams&>(), py::arg("params"))
        .def("setSolid", &F::setSolid, py::arg("x"), py::arg("y"), py::arg("z"), py::arg("solid") = true)
        .def("isSolid", &F::isSolid)
        .def("setSolidMask", [](F& f, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> mask) {
            const auto n = static_cast<size_t>(f.grid().size());
            if (static_cast<size_t>(mask.size()) != n) throw py::value_error("mask: need nz*ny*nx values");
            f.setSolidMask(std::vector<std::uint8_t>(mask.data(), mask.data() + n));
        }, py::arg("mask"))
        .def("setInletProfile", [](F& f, py::array_t<Real, py::array::c_style | py::array::forcecast> ux,
                                   py::array_t<Real, py::array::c_style | py::array::forcecast> uy,
                                   py::array_t<Real, py::array::c_style | py::array::forcecast> uz) {
            const auto n = static_cast<size_t>(f.grid().n[1] * f.grid().n[2]);
            f.setInletProfile(flat(ux, n, "inlet ux"), flat(uy, n, "inlet uy"), flat(uz, n, "inlet uz"));
        }, py::arg("ux"), py::arg("uy"), py::arg("uz"))
        .def("initialize", [](F& f, std::array<Real, 3> u) { f.initialize(u); },
             py::arg("u") = std::array<Real, 3>{0.0, 0.0, 0.0})
        .def("initializeFields", [](F& f, py::array_t<Real, py::array::c_style | py::array::forcecast> rho,
                                    py::array_t<Real, py::array::c_style | py::array::forcecast> ux,
                                    py::array_t<Real, py::array::c_style | py::array::forcecast> uy,
                                    py::array_t<Real, py::array::c_style | py::array::forcecast> uz) {
            const auto n = static_cast<size_t>(f.grid().size());
            f.initializeFields(flat(rho, n, "rho"), flat(ux, n, "ux"), flat(uy, n, "uy"), flat(uz, n, "uz"));
        }, py::arg("rho"), py::arg("ux"), py::arg("uy"), py::arg("uz"))
        .def("step", &F::step, py::call_guard<py::gil_scoped_release>())
        .def("run", &F::run, py::arg("steps"), py::call_guard<py::gil_scoped_release>())
        .def("currentStep", &F::currentStep)
        .def("setDevice", [](F& f, int space) {
            if (space < 0 || space > 2) throw py::value_error("setDevice: 0 classic, 1 Kokkos default space, 2 Kokkos host space");
            f.setDevice(static_cast<LBDeviceSpace>(space));
        }, py::arg("space"), "Run the step on the classic code (0), Kokkos' default space (1, the GPU "
                             "in a GPU build) or Kokkos' host space (2).")
        .def("device", [](const F& f) { return static_cast<int>(f.device()); })
        .def("deviceName", &F::deviceName)
        .def("density", [](const F& f) { return field3(f, f.density()); })
        .def("velocity", [](const F& f, int axis) {
            if (axis < 0 || axis > 2) throw py::value_error("axis must be 0, 1 or 2");
            return field3(f, f.velocity(axis));
        }, py::arg("axis"))
        .def("shearRate", [](const F& f) { return field3(f, f.shearRate()); })
        .def("viscosityField", [](const F& f) {
            // per-node viscosity multiplier, shape (nz, ny, nx); ones when none is set
            if (f.viscosityField().empty()) return field3(f, std::vector<Real>(static_cast<size_t>(f.grid().size()), 1.0));
            return field3(f, f.viscosityField());
        })
        .def("relaxationTime", [](const F& f) { return field3(f, f.relaxationTime()); })
        .def("distributions", [](const F& f) {
            const auto& g = f.grid();
            py::array_t<Real> out({static_cast<Index>(L::Q), g.n[2], g.n[1], g.n[0]});
            std::copy(f.distributions().begin(), f.distributions().end(), out.mutable_data());
            return out;
        })
        .def("massFluxX", &F::massFluxX, py::arg("i"))
        .def("throatFlux", [](const F& f, Index ix, Index y0, Index y1, Index z0, Index z1) {
            // sum of u_x over the fluid nodes of plane x = ix with y0 <= y <= y1, z0 <= z <= z1
            const auto& g = f.grid();
            const auto& ux = f.velocity(0);
            Real q = 0.0;
            ix = ((ix % g.n[0]) + g.n[0]) % g.n[0];
            for (Index z = std::max<Index>(z0, 0); z <= std::min(z1, g.n[2] - 1); ++z)
                for (Index y = std::max<Index>(y0, 0); y <= std::min(y1, g.n[1] - 1); ++y) {
                    const Index n = ix + g.n[0] * (y + g.n[1] * z);
                    if (!f.solidAt(n)) q += ux[static_cast<size_t>(n)];
                }
            return q;
        }, py::arg("x"), py::arg("y0"), py::arg("y1"), py::arg("z0"), py::arg("z1"))
        .def("setEmptyMask", [](F& f, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> mask) {
            const auto n = static_cast<size_t>(f.grid().size());
            if (static_cast<size_t>(mask.size()) != n) throw py::value_error("mask: need nz*ny*nx values");
            f.setEmptyMask(std::vector<std::uint8_t>(mask.data(), mask.data() + n));
        }, py::arg("mask"))
        .def("liquidMass", &F::liquidMass)
        .def("fillFraction", [](const F& f) {
            if (f.fillFraction().empty()) return field3(f, std::vector<Real>(static_cast<size_t>(f.grid().size()), 1.0));
            return field3(f, f.fillFraction());
        })
        .def("emptyMask", [](const F& f) {
            std::vector<Real> e(f.emptyMask().begin(), f.emptyMask().end());
            if (e.empty()) e.assign(static_cast<size_t>(f.grid().size()), 0.0);
            return field3(f, e);
        })
        .def("totalWetted", &F::totalWetted)
        .def("pressure", [](const F& f) { return field3(f, f.pressure()); })
        .def("setBodyForce", &F::setBodyForce, py::arg("force"))
        .def("setGravity", &F::setGravity, py::arg("g"))
        .def("setInletScale", &F::setInletScale, py::arg("scale"))
        .def("params", [](const F& f) { return f.params(); })
        .def("totalMass", &F::totalMass)
        .def("viscosity", &F::viscosity)
        .def_property_readonly("shape", [](const F& f) {
            return py::make_tuple(f.grid().n[0], f.grid().n[1], f.grid().n[2]);
        })
        .def_property_readonly_static("Q", [](py::object) { return L::Q; });
}

template <class L>
void bindSpheres(py::module_& m, const char* name) {
    using S = SphereSuspension<L>;
    py::class_<S>(m, name)
        .def(py::init<LBFluid<L>&, const SphereParams&>(), py::arg("fluid"), py::arg("params"),
             py::keep_alive<1, 2>())
        .def("addSphere", &S::addSphere, py::arg("sphere"))
        .def("sphere", py::overload_cast<int>(&S::sphere), py::arg("i"), py::return_value_policy::reference_internal)
        .def("numSpheres", &S::numSpheres)
        .def("numMarkers", &S::numMarkers, py::arg("i"))
        .def("markerRadius", &S::markerRadius, py::arg("i"))
        .def("step", &S::step, py::call_guard<py::gil_scoped_release>())
        .def("run", &S::run, py::arg("steps"), py::call_guard<py::gil_scoped_release>())
        .def("interpolateVelocity", &S::interpolateVelocity, py::arg("x"))
        .def("addCapsule", &S::addCapsule, py::arg("mesh"), py::arg("params"))
        .def("capsule", py::overload_cast<int>(&S::capsule), py::arg("i"), py::return_value_policy::reference_internal)
        .def("numCapsules", &S::numCapsules)
        .def("setContact", &S::setContact, py::arg("params"))
        .def("contactForce", &S::contactForce, py::arg("i"))
        .def("setViscosityUpdateInterval", &S::setViscosityUpdateInterval, py::arg("k"))
        .def("insideNodes", &S::insideNodes, py::arg("i"))
        .def("setLubrication", &S::setLubrication, py::arg("params"))
        .def("setGravity", &S::setGravity, py::arg("g"))
        .def("setCoupling", &S::setCoupling, py::arg("mode"), py::arg("drag") = 1.0)
        .def("coupling", &S::coupling)
        .def("setFluidEnabled", &S::setFluidEnabled, py::arg("on"))
        .def("fluidEnabled", &S::fluidEnabled)
        .def("setAdhesion", &S::setAdhesion, py::arg("params"), py::arg("types") = std::vector<int>{})
        .def("addAdhesionLigands", &S::addAdhesionLigands, py::arg("points"))
        .def("numBonds", [](const S& s, int i) { return s.adhesion() ? s.adhesion()->numBonds(i) : 0; }, py::arg("i"))
        .def("bonds", [](const S& s) {
            // (capsule, partner capsule or -1, kind 0 cell / 1 wall / 2 obstacle, rest length, tension)
            std::vector<std::tuple<int, int, int, Real, Real>> out;
            if (const auto* ad = s.adhesion())
                for (const auto& b : ad->bonds()) {
                    const int c = ad->receptors()[static_cast<size_t>(b.receptor)].capsule;
                    const int d = b.partner_receptor >= 0 ? ad->receptors()[static_cast<size_t>(b.partner_receptor)].capsule : -1;
                    out.emplace_back(c, d, ad->bondKind(b), b.rest_length, b.force);
                }
            return out;
        });
}

void bindMembranes(py::module_& m) {
    py::enum_<MembraneLaw3D>(m, "MembraneLaw3D")
        .value("NEO_HOOKEAN", MembraneLaw3D::NEO_HOOKEAN)
        .value("SKALAK", MembraneLaw3D::SKALAK)
        .value("YEOH", MembraneLaw3D::YEOH)
        .value("SPRING_NETWORK", MembraneLaw3D::SPRING_NETWORK)
        .value("HOOKEAN", MembraneLaw3D::HOOKEAN);
    py::class_<MembraneParams3D>(m, "MembraneParams3D")
        .def(py::init<>())
        .def_readwrite("law", &MembraneParams3D::law)
        .def_readwrite("Gs", &MembraneParams3D::Gs)
        .def_readwrite("C", &MembraneParams3D::C)
        .def_readwrite("kb", &MembraneParams3D::kb)
        .def_readwrite("kA", &MembraneParams3D::kA)
        .def_readwrite("kV", &MembraneParams3D::kV)
        .def_readwrite("viscosity_ratio", &MembraneParams3D::viscosity_ratio)
        .def_readwrite("density", &MembraneParams3D::density)
        .def_readwrite("x0", &MembraneParams3D::x0)
        .def_readwrite("pow_m", &MembraneParams3D::pow_m)
        .def_readwrite("eta_m", &MembraneParams3D::eta_m);
    py::class_<ContactParams3D>(m, "ContactParams3D")
        .def(py::init<>())
        .def_readwrite("enabled", &ContactParams3D::enabled)
        .def_readwrite("epsilon", &ContactParams3D::epsilon)
        .def_readwrite("sigma", &ContactParams3D::sigma)
        .def_readwrite("r_cut", &ContactParams3D::r_cut)
        .def_readwrite("power", &ContactParams3D::power)
        .def_readwrite("pairs", &ContactParams3D::pairs)
        .def_readwrite("walls", &ContactParams3D::walls)
        .def_readwrite("damping_normal", &ContactParams3D::damping_normal)
        .def_readwrite("friction_coeff", &ContactParams3D::friction_coeff)
        .def_readwrite("tangential_damping", &ContactParams3D::tangential_damping)
        .def_readwrite("friction_model", &ContactParams3D::friction_model)
        .def_readwrite("static_friction_coeff", &ContactParams3D::static_friction_coeff)
        .def_readwrite("tangential_stiffness", &ContactParams3D::tangential_stiffness)
        .def_readwrite("slip_regularization", &ContactParams3D::slip_regularization);
    py::class_<LubricationParams3D>(m, "LubricationParams3D")
        .def(py::init<>())
        .def_readwrite("enabled", &LubricationParams3D::enabled)
        .def_readwrite("h_c", &LubricationParams3D::h_c)
        .def_readwrite("h_min", &LubricationParams3D::h_min)
        .def_readwrite("xi_max", &LubricationParams3D::xi_max)
        .def_readwrite("walls", &LubricationParams3D::walls);
    m.def("rigid_sphere_normal_force", &rigidSphereNormalForce, py::arg("R1"), py::arg("R2"), py::arg("h"),
          py::arg("params"), "contact normal force between rigid spheres (R2 = 0: a sphere and a flat wall)");
    m.def("brenner_factor", [](Real h_over_a) { return brennerFactor(h_over_a); }, py::arg("h_over_a"),
          "Brenner (1961) drag factor F / (6 pi mu a U) for a sphere approaching a plane wall");
    py::class_<AdhesionParams3D>(m, "AdhesionParams3D")
        .def(py::init<>())
        .def_readwrite("enabled", &AdhesionParams3D::enabled)
        .def_readwrite("k_on", &AdhesionParams3D::k_on)
        .def_readwrite("k_off", &AdhesionParams3D::k_off)
        .def_readwrite("k_bond", &AdhesionParams3D::k_bond)
        .def_readwrite("d_bond", &AdhesionParams3D::d_bond)
        .def_readwrite("F_crit", &AdhesionParams3D::F_crit)
        .def_readwrite("receptor_spacing", &AdhesionParams3D::receptor_spacing)
        .def_readwrite("tension_only", &AdhesionParams3D::tension_only)
        .def_readwrite("use_catch_slip", &AdhesionParams3D::use_catch_slip)
        .def_readwrite("k_off_catch", &AdhesionParams3D::k_off_catch)
        .def_readwrite("F_catch", &AdhesionParams3D::F_catch)
        .def_readwrite("k_off_slip", &AdhesionParams3D::k_off_slip)
        .def_readwrite("F_slip", &AdhesionParams3D::F_slip)
        .def_readwrite("cell_cell", &AdhesionParams3D::cell_cell)
        .def_readwrite("wall_adhesion", &AdhesionParams3D::wall_adhesion)
        .def_readwrite("wall_k_on", &AdhesionParams3D::wall_k_on)
        .def_readwrite("wall_k_off", &AdhesionParams3D::wall_k_off)
        .def_readwrite("wall_k_bond", &AdhesionParams3D::wall_k_bond)
        .def_readwrite("wall_ligand_spacing", &AdhesionParams3D::wall_ligand_spacing)
        .def_readwrite("seed", &AdhesionParams3D::seed)
        .def_readwrite("wall_k_off_catch", &AdhesionParams3D::wall_k_off_catch)
        .def_readwrite("wall_k_off_slip", &AdhesionParams3D::wall_k_off_slip)
        .def_readwrite("obstacle_adhesion", &AdhesionParams3D::obstacle_adhesion)
        .def_readwrite("obstacle_k_on", &AdhesionParams3D::obstacle_k_on)
        .def_readwrite("obstacle_k_off", &AdhesionParams3D::obstacle_k_off)
        .def_readwrite("obstacle_k_bond", &AdhesionParams3D::obstacle_k_bond)
        .def_readwrite("max_bonds_per_receptor", &AdhesionParams3D::max_bonds_per_receptor)
        .def_readwrite("max_bonds_per_ligand", &AdhesionParams3D::max_bonds_per_ligand)
        .def_readwrite("pair_allowed", &AdhesionParams3D::pair_allowed)
        .def_readwrite("wall_types", &AdhesionParams3D::wall_types);
    m.def("contact_pressure", &contactPressure, py::arg("d"), py::arg("params"));
    py::class_<TriMesh>(m, "TriMesh")
        .def(py::init<>())
        .def_readwrite("x", &TriMesh::x)
        .def_readwrite("f", &TriMesh::f)
        .def_static("icosphere", &TriMesh::icosphere, py::arg("level"), py::arg("radius"),
                    py::arg("center") = V3{0.0, 0.0, 0.0})
        .def_static("ellipsoid", &TriMesh::ellipsoid, py::arg("level"), py::arg("semi_axes"),
                    py::arg("center") = V3{0.0, 0.0, 0.0})
        .def_static("readObj", &TriMesh::readObj, py::arg("path"))
        .def_static("redCell", &TriMesh::redCell, py::arg("level"), py::arg("radius"),
                    py::arg("center") = V3{0.0, 0.0, 0.0}, py::arg("c0") = 0.1035805, py::arg("c1") = 1.001279,
                    py::arg("c2") = -0.561381)
        .def("minAngle", &TriMesh::minAngle)
        .def("orientOutward", &TriMesh::orientOutward)
        .def("volume", &TriMesh::volume)
        .def("area", &TriMesh::area);
    py::class_<Membrane3D>(m, "Membrane3D")
        .def(py::init<const TriMesh&, const MembraneParams3D&>(), py::arg("reference"), py::arg("params"))
        .def_property("positions", [](const Membrane3D& c) { return c.positions(); },
                      [](Membrane3D& c, const std::vector<V3>& x) {
                          if (x.size() != c.positions().size())
                              throw std::invalid_argument("positions: wrong number of vertices");
                          c.positions() = x;
                      })
        .def_property_readonly("faces", [](const Membrane3D& c) { return c.faces(); })
        .def("numVertices", &Membrane3D::numVertices)
        .def("forces", [](const Membrane3D& c) {
            std::vector<V3> F;
            const Real E = c.forces(F);
            return py::make_tuple(E, F);
        })
        .def("energy", &Membrane3D::energy)
        .def("volume", &Membrane3D::volume)
        .def("area", &Membrane3D::area)
        .def("centroid", &Membrane3D::centroid)
        .def("secondMoment", &Membrane3D::secondMoment)
        .def("taylorD", [](const Membrane3D& c, int i, int j) {
            Real a = 0.0;
            const Real D = c.taylorD(i, j, &a);
            return py::make_tuple(D, a);
        }, py::arg("i") = 0, py::arg("j") = 1)
        .def("referenceVolume", &Membrane3D::referenceVolume)
        .def("referenceArea", &Membrane3D::referenceArea);
    m.def("relax_static", [](Membrane3D& mem, const std::vector<V3>& F, Real ftol, int maxit,
                             const std::vector<std::vector<int>>& rigid) {
        return relaxStatic(mem, F, ftol, maxit, rigid);
    }, py::arg("membrane"), py::arg("external_forces"), py::arg("ftol"), py::arg("maxit") = 200000,
       py::arg("rigid_groups") = std::vector<std::vector<int>>{});
}

}  // namespace

template <class L>
void bindScalarFor(py::class_<Scalar3D>& c) {
    // one coupled loop in C++ per call: fluid (or suspension), scalar, sources
    c.def("step", [](Scalar3D& s, const LBFluid<L>& f) { s.step(f); }, py::arg("fluid"),
          py::call_guard<py::gil_scoped_release>())
     .def("runFluid", [](Scalar3D& s, LBFluid<L>& f, std::int64_t n) {
          for (std::int64_t k = 0; k < n; ++k) { f.step(); s.step(f); }
      }, py::arg("fluid"), py::arg("steps"), py::call_guard<py::gil_scoped_release>())
     .def("runSuspension", [](Scalar3D& s, SphereSuspension<L>& sus, std::int64_t n, const std::vector<int>& ct,
                              const std::vector<int>& st, const std::vector<ScalarSource3D>& src) {
          const bool any = !src.empty();
          for (std::int64_t k = 0; k < n; ++k) {
              sus.step();
              s.step(sus.fluid());
              if (any) s.applySources(sus, ct, st, src);
          }
      }, py::arg("suspension"), py::arg("steps"), py::arg("capsule_types") = std::vector<int>{},
         py::arg("sphere_types") = std::vector<int>{}, py::arg("sources") = std::vector<ScalarSource3D>{},
         py::call_guard<py::gil_scoped_release>())
     .def("sample", [](const Scalar3D& s, const LBFluid<L>& f, std::array<Real, 3> x, int sp) {
          return s.sample(f, x, sp);
      }, py::arg("fluid"), py::arg("x"), py::arg("species") = 0)
     .def("addAt", [](Scalar3D& s, const LBFluid<L>& f, std::array<Real, 3> x, Real a, int sp) {
          return s.addAt(f, x, a, sp);
      }, py::arg("fluid"), py::arg("x"), py::arg("amount"), py::arg("species") = 0);
}

template <class L>
void bindCheckpoint(py::module_& m) {
    // One file: the suspension (with its fluid) or the fluid alone, then the scalar if any.
    m.def("save_checkpoint_3d", [](const std::string& path, LBFluid<L>& f, SphereSuspension<L>* sus, Scalar3D* sc) {
        CheckpointWriter w(path);
        w.pod(static_cast<std::uint8_t>(sus != nullptr));
        if (sus) sus->save(w); else f.save(w);
        w.pod(static_cast<std::uint8_t>(sc != nullptr));
        if (sc) sc->save(w);
        w.close();
    }, py::arg("path"), py::arg("fluid"), py::arg("suspension") = nullptr, py::arg("scalar") = nullptr);
    m.def("load_checkpoint_3d", [](const std::string& path, LBFluid<L>& f, SphereSuspension<L>* sus, Scalar3D* sc) {
        CheckpointReader r(path);
        const bool has_sus = r.pod<std::uint8_t>() != 0;
        if (has_sus != (sus != nullptr))
            throw std::runtime_error(std::string("checkpoint: the saved run ") + (has_sus ? "had" : "had no") +
                                     " particles; this setup " + (sus ? "has" : "has none"));
        if (sus) sus->load(r); else f.load(r);
        const bool has_sc = r.pod<std::uint8_t>() != 0;
        if (has_sc != (sc != nullptr))
            throw std::runtime_error(std::string("checkpoint: scalar transport was ") + (has_sc ? "on" : "off") +
                                     " in the saved run and is " + (sc ? "on" : "off") + " in this setup");
        if (sc) sc->load(r);
        if (!r.atEnd()) throw std::runtime_error("checkpoint: data after the end; was it written by this version?");
        return f.currentStep();
    }, py::arg("path"), py::arg("fluid"), py::arg("suspension") = nullptr, py::arg("scalar") = nullptr);
}

void bindScalar(py::module_& m) {
    py::class_<ScalarSource3D>(m, "ScalarSource3D")
        .def(py::init<>())
        .def_readwrite("release_rate", &ScalarSource3D::release_rate)
        .def_readwrite("absorption_rate", &ScalarSource3D::absorption_rate)
        .def_readwrite("k_leach", &ScalarSource3D::k_leach)
        .def_readwrite("C_eq", &ScalarSource3D::C_eq)
        .def_readwrite("M_p_initial", &ScalarSource3D::M_p_initial)
        .def_readwrite("k_adsorb", &ScalarSource3D::k_adsorb)
        .def_readwrite("k_desorb", &ScalarSource3D::k_desorb)
        .def_readwrite("Gamma_max", &ScalarSource3D::Gamma_max);
    py::class_<ScalarParams3D>(m, "ScalarParams3D")
        .def(py::init<>())
        .def_readwrite("n_species", &ScalarParams3D::n_species)
        .def_readwrite("diffusivity", &ScalarParams3D::diffusivity)
        .def_readwrite("inlet_concentration", &ScalarParams3D::inlet_concentration);
    py::class_<Scalar3D> c(m, "Scalar3D");
    c.def(py::init<const LBFluidParams&, const ScalarParams3D&>(), py::arg("fluid_params"), py::arg("params"))
     .def(py::init([](const LBFluid<D3Q19Lattice>& f, const ScalarParams3D& p) { return Scalar3D(f.params(), p); }),
          py::arg("fluid"), py::arg("params"))
     .def(py::init([](const LBFluid<D3Q27Lattice>& f, const ScalarParams3D& p) { return Scalar3D(f.params(), p); }),
          py::arg("fluid"), py::arg("params"))
     .def("initialize", &Scalar3D::initialize, py::arg("C0") = 0.0)
     .def("setRegion", &Scalar3D::setRegion, py::arg("lo"), py::arg("hi"), py::arg("C"), py::arg("species") = 0)
     .def("concentration", [](const Scalar3D& s, int sp) {
          if (sp < 0 || sp >= s.numSpecies()) throw py::index_error("species out of range");
          const auto& g = s.grid();
          py::array_t<Real> out({g.n[2], g.n[1], g.n[0]});
          std::copy(s.concentration(sp).begin(), s.concentration(sp).end(), out.mutable_data());
          return out;
      }, py::arg("species") = 0)
     .def("totalMass", &Scalar3D::totalMass, py::arg("species") = 0)
     .def("numSpecies", &Scalar3D::numSpecies)
     .def("released", &Scalar3D::released)
     .def("absorbed", &Scalar3D::absorbed)
     .def("reservoir", &Scalar3D::reservoir)
     .def("adsorbed", &Scalar3D::adsorbed);
    bindScalarFor<D3Q19Lattice>(c);
    bindScalarFor<D3Q27Lattice>(c);
}

#ifdef SOFTFLOW_HAVE_MPI
template <class L>
void bindMPIFluid(py::module_& m, const char* name) {
    using F = MPIFluid<L>;
    auto grid3 = [](const F& f, std::vector<Real> v) {
        const auto& p = f.params();
        py::array_t<Real> out({p.nz, p.ny, p.nx});
        std::copy(v.begin(), v.end(), out.mutable_data());
        return out;
    };
    py::class_<F>(m, name, "The 3D fluid split into z slabs over MPI ranks (stage 6); same bits as one process.")
        .def(py::init<const LBFluidParams&>(), py::arg("params"))
        .def("rank", &F::rank).def("size", &F::size)
        .def("zBegin", &F::zBegin).def("zCount", &F::zCount)
        .def("setSolidMask", [](F& f, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> m) {
            std::vector<std::uint8_t> v(m.data(), m.data() + m.size());
            f.setSolidMask(v);
        }, py::arg("mask"))
        .def("setInletProfile", [](F& f, py::array_t<Real, py::array::c_style | py::array::forcecast> ux,
                                   py::array_t<Real, py::array::c_style | py::array::forcecast> uy,
                                   py::array_t<Real, py::array::c_style | py::array::forcecast> uz) {
            auto v = [](const py::array_t<Real, py::array::c_style | py::array::forcecast>& a) {
                return std::vector<Real>(a.data(), a.data() + a.size());
            };
            f.setInletProfile(v(ux), v(uy), v(uz));
        }, py::arg("ux"), py::arg("uy"), py::arg("uz"))
        .def("initialize", [](F& f, std::array<Real, 3> u) { f.initialize(u); },
             py::arg("u") = std::array<Real, 3>{0.0, 0.0, 0.0})
        .def("initializeFields", [](F& f, py::array_t<Real, py::array::c_style | py::array::forcecast> rho,
                                    py::array_t<Real, py::array::c_style | py::array::forcecast> ux,
                                    py::array_t<Real, py::array::c_style | py::array::forcecast> uy,
                                    py::array_t<Real, py::array::c_style | py::array::forcecast> uz) {
            auto v = [](const py::array_t<Real, py::array::c_style | py::array::forcecast>& a) {
                return std::vector<Real>(a.data(), a.data() + a.size());
            };
            f.initializeFields(v(rho), v(ux), v(uy), v(uz));
        }, py::arg("rho"), py::arg("ux"), py::arg("uy"), py::arg("uz"))
        .def("step", &F::step, py::call_guard<py::gil_scoped_release>())
        .def("run", &F::run, py::arg("steps"), py::call_guard<py::gil_scoped_release>())
        .def("currentStep", &F::currentStep)
        .def("density", [grid3](const F& f) { return grid3(f, f.density()); })
        .def("velocity", [grid3](const F& f, int axis) {
            if (axis < 0 || axis > 2) throw py::value_error("axis must be 0, 1 or 2");
            return grid3(f, f.velocity(axis));
        }, py::arg("axis"))
        .def("shearRate", [grid3](const F& f) { return grid3(f, f.shearRate()); })
        .def("relaxationTime", [grid3](const F& f) { return grid3(f, f.relaxationTime()); })
        .def("massFluxX", &F::massFluxX, py::arg("i"))
        .def("totalMass", &F::totalMass)
        .def("setBodyForce", &F::setBodyForce, py::arg("F"))
        .def("setGravity", &F::setGravity, py::arg("g"))
        .def("setInletScale", &F::setInletScale, py::arg("s"))
        .def("saveCheckpoint", &F::saveCheckpoint, py::arg("path"))
        .def("loadCheckpoint", [](F& f, const std::string& path) {
            f.loadCheckpoint(path);
            return f.currentStep();
        }, py::arg("path"))
        .def("deviceName", [](const F& f) { return std::string("mpi, ") + std::to_string(f.size()) + " ranks"; });
}

template <class L>
void bindMPISuspension(py::module_& m, const char* name) {
    using S = MPISuspension<L>;
    py::class_<S>(m, name, "Particles in an MPI run: all on every rank, against a gathered fluid (stage 6).")
        .def(py::init<MPIFluid<L>&, const SphereParams&>(), py::arg("fluid"), py::arg("params"),
             py::keep_alive<1, 2>())
        .def("suspension", &S::suspension, py::return_value_policy::reference_internal)
        .def("step", &S::step, py::call_guard<py::gil_scoped_release>())
        .def("run", &S::run, py::arg("steps"), py::call_guard<py::gil_scoped_release>())
        .def("saveCheckpoint", &S::saveCheckpoint, py::arg("path"))
        .def("loadCheckpoint", &S::loadCheckpoint, py::arg("path"));
}
#endif

void bind_lbfluid(py::module_& m) {
#ifdef SOFTFLOW_HAVE_MPI
    m.def("mpi_enabled", []() { return true; }, "Built with MPI (SOFTFLOW_ENABLE_MPI)?");
    m.def("mpi_rank", &mpiWorldRank, "This process's rank in MPI_COMM_WORLD (starts MPI if needed).");
    m.def("mpi_size", &mpiWorldSize, "Number of MPI ranks (starts MPI if needed).");
    m.def("mpi_finalize", &mpiFinalizeIfOurs, "Finalize MPI if SoftFlow started it (at exit).");
    bindMPIFluid<D3Q19Lattice>(m, "MPIFluid_D3Q19");
    bindMPIFluid<D3Q27Lattice>(m, "MPIFluid_D3Q27");
    bindMPISuspension<D3Q19Lattice>(m, "MPISuspension_D3Q19");
    bindMPISuspension<D3Q27Lattice>(m, "MPISuspension_D3Q27");
#else
    m.def("mpi_enabled", []() { return false; }, "Built with MPI (SOFTFLOW_ENABLE_MPI)?");
#endif
    m.def("kokkos_enabled", &kokkosEnabled, "Built with the Kokkos backend?");
    m.def("kokkos_has_gpu", &kokkosHasGPU, "Kokkos' default execution space is a GPU?");
    m.def("kokkos_space_name", &kokkosSpaceName, py::arg("space") = 1,
          "Kokkos' default (1) or host (2) execution space, e.g. 'Cuda' or 'OpenMP'.");
    m.def("kokkos_finalize", &kokkosFinalize, "Free the device buffers and finalize Kokkos (at exit).");
    py::enum_<LBCollision>(m, "LBCollision")
        .value("BGK", LBCollision::BGK).value("TRT", LBCollision::TRT)
        .value("REGULARIZED", LBCollision::REGULARIZED).value("MRT", LBCollision::MRT);
    py::enum_<LBRheology>(m, "LBRheology")
        .value("NEWTONIAN", LBRheology::NEWTONIAN).value("POWER_LAW", LBRheology::POWER_LAW)
        .value("CARREAU", LBRheology::CARREAU);
    py::enum_<LBFace>(m, "LBFace")
        .value("PERIODIC", LBFace::PERIODIC).value("WALL", LBFace::WALL)
        .value("VELOCITY", LBFace::VELOCITY).value("PRESSURE", LBFace::PRESSURE);
    py::class_<LBFluidParams>(m, "LBFluidParams")
        .def(py::init<>())
        .def_readwrite("nx", &LBFluidParams::nx).def_readwrite("ny", &LBFluidParams::ny)
        .def_readwrite("nz", &LBFluidParams::nz).def_readwrite("tau", &LBFluidParams::tau)
        .def_readwrite("rho0", &LBFluidParams::rho0).def_readwrite("collision", &LBFluidParams::collision)
        .def_readwrite("trt_lambda", &LBFluidParams::trt_lambda)
        .def_readwrite("body_force", &LBFluidParams::body_force)
        .def_readwrite("gravity", &LBFluidParams::gravity)
        .def_readwrite("mrt_lambda", &LBFluidParams::mrt_lambda)
        .def_readwrite("mrt_s_bulk", &LBFluidParams::mrt_s_bulk)
        .def_readwrite("mrt_s_ghost", &LBFluidParams::mrt_s_ghost)
        .def_readwrite("inlet_density", &LBFluidParams::inlet_density)
        .def_readwrite("sc_G", &LBFluidParams::sc_G).def_readwrite("sc_eos", &LBFluidParams::sc_eos)
        .def_readwrite("sc_rho0", &LBFluidParams::sc_rho0).def_readwrite("sc_a", &LBFluidParams::sc_a)
        .def_readwrite("sc_b", &LBFluidParams::sc_b).def_readwrite("sc_T", &LBFluidParams::sc_T)
        .def_readwrite("sc_R", &LBFluidParams::sc_R)
        .def_readwrite("free_surface", &LBFluidParams::free_surface)
        .def_readwrite("fs_rho_atm", &LBFluidParams::fs_rho_atm)
        .def_readwrite("fs_threshold", &LBFluidParams::fs_threshold)
        .def_readwrite("faces", &LBFluidParams::faces)
        .def_readwrite("wall_velocity", &LBFluidParams::wall_velocity)
        .def_readwrite("inlet_velocity", &LBFluidParams::inlet_velocity)
        .def_readwrite("outlet_density", &LBFluidParams::outlet_density)
        .def_readwrite("rheology", &LBFluidParams::rheology)
        .def_readwrite("nn_K", &LBFluidParams::nn_K).def_readwrite("nn_n", &LBFluidParams::nn_n)
        .def_readwrite("nn_nu_0", &LBFluidParams::nn_nu_0).def_readwrite("nn_nu_inf", &LBFluidParams::nn_nu_inf)
        .def_readwrite("nn_lambda", &LBFluidParams::nn_lambda)
        .def_readwrite("nn_tau_min", &LBFluidParams::nn_tau_min)
        .def_readwrite("nn_tau_max", &LBFluidParams::nn_tau_max);
    py::class_<SphereParams>(m, "SphereParams")
        .def(py::init<>())
        .def_readwrite("iterations", &SphereParams::iterations)
        .def_readwrite("retraction", &SphereParams::retraction)
        .def_readwrite("marker_spacing", &SphereParams::marker_spacing)
        .def_readwrite("gravity", &SphereParams::gravity)
        .def_readwrite("membrane_iterations", &SphereParams::membrane_iterations)
        .def_readwrite("membrane_relaxation", &SphereParams::membrane_relaxation)
        .def_readwrite("capsule_retraction", &SphereParams::capsule_retraction);
    py::class_<RigidSphere>(m, "RigidSphere")
        .def(py::init<>())
        .def_readwrite("center", &RigidSphere::center)
        .def_readwrite("velocity", &RigidSphere::velocity)
        .def_readwrite("omega", &RigidSphere::omega)
        .def_readwrite("radius", &RigidSphere::radius)
        .def_readwrite("density", &RigidSphere::density)
        .def_readwrite("fixed", &RigidSphere::fixed)
        .def_readwrite("external_force", &RigidSphere::external_force)
        .def_readwrite("external_torque", &RigidSphere::external_torque)
        .def_readonly("force", &RigidSphere::force)
        .def_readonly("torque", &RigidSphere::torque)
        .def_readonly("lubrication_force", &RigidSphere::lubrication_force)
        .def_readonly("capsule_force", &RigidSphere::capsule_force)
        .def_readonly("capsule_torque", &RigidSphere::capsule_torque)
        .def_readonly("contact_force", &RigidSphere::contact_force)
        .def_readonly("contact_torque", &RigidSphere::contact_torque)
        .def_readwrite("semi_axes", &RigidSphere::semi_axes)
        .def_readwrite("orientation", &RigidSphere::orientation)
        .def_property_readonly("is_ellipsoid", [](const RigidSphere& s) { return isEllipsoid(s); })
        .def_property_readonly("volume", [](const RigidSphere& s) { return rigidVolume(s); })
        .def_property_readonly("axis", [](const RigidSphere& s) {   // body axes in the lab frame (rows)
            std::array<std::array<Real, 3>, 3> r;
            for (int i = 0; i < 3; ++i) {
                V3 e{0, 0, 0};
                e[static_cast<size_t>(i)] = 1.0;
                r[static_cast<size_t>(i)] = qRotate(s.orientation, e);
            }
            return r;
        });
    m.def("peskin4", &peskin4, py::arg("r"));
    m.def("default_retraction", &defaultRetraction, py::arg("radius"));
    m.def("default_capsule_retraction", &defaultCapsuleRetraction, py::arg("radius"));
    bindFluid<D2Q9Lattice>(m, "LBFluid_D2Q9");
    bindFluid<D3Q19Lattice>(m, "LBFluid_D3Q19");
    bindFluid<D3Q27Lattice>(m, "LBFluid_D3Q27");
    bindMembranes(m);
    bindSpheres<D2Q9Lattice>(m, "SphereSuspension_D2Q9");
    bindSpheres<D3Q19Lattice>(m, "SphereSuspension_D3Q19");
    bindSpheres<D3Q27Lattice>(m, "SphereSuspension_D3Q27");
    bindScalar(m);
    bindCheckpoint<D3Q19Lattice>(m);
    bindCheckpoint<D3Q27Lattice>(m);
}
