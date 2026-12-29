// Python bindings for the SoftFlow 3.0 stage-1 3D fluid (src/nd/fluid3d.h).
// Arrays come back as NumPy arrays of shape (nz, ny, nx), index [z, y, x].
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "../src/nd/fluid3d.h"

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
    using F = Fluid3D<L>;
    py::class_<F>(m, name)
        .def(py::init<const Fluid3DParams&>(), py::arg("params"))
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
        .def("density", [](const F& f) { return field3(f, f.density()); })
        .def("velocity", [](const F& f, int axis) {
            if (axis < 0 || axis > 2) throw py::value_error("axis must be 0, 1 or 2");
            return field3(f, f.velocity(axis));
        }, py::arg("axis"))
        .def("shearRate", [](const F& f) { return field3(f, f.shearRate()); })
        .def("relaxationTime", [](const F& f) { return field3(f, f.relaxationTime()); })
        .def("distributions", [](const F& f) {
            const auto& g = f.grid();
            py::array_t<Real> out({static_cast<Index>(L::Q), g.n[2], g.n[1], g.n[0]});
            std::copy(f.distributions().begin(), f.distributions().end(), out.mutable_data());
            return out;
        })
        .def("massFluxX", &F::massFluxX, py::arg("i"))
        .def("totalMass", &F::totalMass)
        .def("viscosity", &F::viscosity)
        .def_property_readonly("shape", [](const F& f) {
            return py::make_tuple(f.grid().n[0], f.grid().n[1], f.grid().n[2]);
        })
        .def_property_readonly_static("Q", [](py::object) { return L::Q; });
}

}  // namespace

void bind_fluid3d(py::module_& m) {
    py::enum_<Collision3D>(m, "Collision3D")
        .value("BGK", Collision3D::BGK).value("TRT", Collision3D::TRT)
        .value("REGULARIZED", Collision3D::REGULARIZED);
    py::enum_<Rheology3D>(m, "Rheology3D")
        .value("NEWTONIAN", Rheology3D::NEWTONIAN).value("POWER_LAW", Rheology3D::POWER_LAW)
        .value("CARREAU", Rheology3D::CARREAU);
    py::enum_<Face3D>(m, "Face3D")
        .value("PERIODIC", Face3D::PERIODIC).value("WALL", Face3D::WALL)
        .value("VELOCITY", Face3D::VELOCITY).value("PRESSURE", Face3D::PRESSURE);
    py::class_<Fluid3DParams>(m, "Fluid3DParams")
        .def(py::init<>())
        .def_readwrite("nx", &Fluid3DParams::nx).def_readwrite("ny", &Fluid3DParams::ny)
        .def_readwrite("nz", &Fluid3DParams::nz).def_readwrite("tau", &Fluid3DParams::tau)
        .def_readwrite("rho0", &Fluid3DParams::rho0).def_readwrite("collision", &Fluid3DParams::collision)
        .def_readwrite("trt_lambda", &Fluid3DParams::trt_lambda)
        .def_readwrite("body_force", &Fluid3DParams::body_force)
        .def_readwrite("faces", &Fluid3DParams::faces)
        .def_readwrite("wall_velocity", &Fluid3DParams::wall_velocity)
        .def_readwrite("inlet_velocity", &Fluid3DParams::inlet_velocity)
        .def_readwrite("outlet_density", &Fluid3DParams::outlet_density)
        .def_readwrite("rheology", &Fluid3DParams::rheology)
        .def_readwrite("nn_K", &Fluid3DParams::nn_K).def_readwrite("nn_n", &Fluid3DParams::nn_n)
        .def_readwrite("nn_nu_0", &Fluid3DParams::nn_nu_0).def_readwrite("nn_nu_inf", &Fluid3DParams::nn_nu_inf)
        .def_readwrite("nn_lambda", &Fluid3DParams::nn_lambda)
        .def_readwrite("nn_tau_min", &Fluid3DParams::nn_tau_min)
        .def_readwrite("nn_tau_max", &Fluid3DParams::nn_tau_max);
    bindFluid<D3Q19Lattice>(m, "Fluid3D_D3Q19");
    bindFluid<D3Q27Lattice>(m, "Fluid3D_D3Q27");
}
