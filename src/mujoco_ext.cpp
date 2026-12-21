// src/mujoco_ext.cpp — MuJoCo Physics Engine Native C++17 Extension for LiTorch
//
// Exposes Google DeepMind's MuJoCo C API cleanly to LiTorch with direct PyTorch Tensor
// state/action/kinematics/dynamics/Jacobian/linearization I/O and memory-safe reference-counted
// mjModel / mjData handles.
//
// Build: `make mujoco` -> `build/liblitorch_mujoco.so`
// Install SDK: `./scripts/setup_mujoco.sh`

#include "litorch_ffi.hpp"

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace litorch_mj {

using namespace litorch;

namespace {

struct MjModelHandle {
    mjModel* m = nullptr;
    explicit MjModelHandle(mjModel* model) : m(model) {}
    ~MjModelHandle() {
        if (m) mj_deleteModel(m);
    }
    MjModelHandle(const MjModelHandle&) = delete;
    MjModelHandle& operator=(const MjModelHandle&) = delete;
};

struct MjDataHandle {
    std::shared_ptr<MjModelHandle> model_ref;
    mjData* d = nullptr;
    MjDataHandle(std::shared_ptr<MjModelHandle> mref, mjData* data)
        : model_ref(std::move(mref)), d(data) {}
    ~MjDataHandle() {
        if (d) mj_deleteData(d);
    }
    MjDataHandle(const MjDataHandle&) = delete;
    MjDataHandle& operator=(const MjDataHandle&) = delete;
};

struct MjModelBox {
    std::shared_ptr<MjModelHandle> ptr;
};

struct MjDataBox {
    std::shared_ptr<MjDataHandle> ptr;
};

Val wrap_model(mjModel* m) {
    auto* box = new MjModelBox{std::make_shared<MjModelHandle>(m)};
    return Val::adopt(new PointerObj(box, "mjModel", [](void* p) {
        delete static_cast<MjModelBox*>(p);
    }));
}

Val wrap_data(const std::shared_ptr<MjModelHandle>& mref, mjData* d) {
    auto* box = new MjDataBox{std::make_shared<MjDataHandle>(mref, d)};
    return Val::adopt(new PointerObj(box, "mjData", [](void* p) {
        delete static_cast<MjDataBox*>(p);
    }));
}

std::shared_ptr<MjModelHandle> unwrap_model(const Val& v, const char* ctx) {
    if (!v.is_pointer()) throw LispError(std::string(ctx) + ": expected mjModel pointer");
    auto* p = v.as_pointer();
    if (p->tag() != "mjModel" || !p->ptr()) {
        throw LispError(std::string(ctx) + ": invalid mjModel pointer");
    }
    return static_cast<MjModelBox*>(p->ptr())->ptr;
}

std::shared_ptr<MjDataHandle> unwrap_data(const Val& v, const char* ctx) {
    if (!v.is_pointer()) throw LispError(std::string(ctx) + ": expected mjData pointer");
    auto* p = v.as_pointer();
    if (p->tag() != "mjData" || !p->ptr()) {
        throw LispError(std::string(ctx) + ": invalid mjData pointer");
    }
    return static_cast<MjDataBox*>(p->ptr())->ptr;
}

std::string sym_or_str(const Val& v, const char* ctx) {
    if (v.is_symbol()) return v.as_symbol()->name();
    if (v.is_string()) return v.as_string()->value();
    throw LispError(std::string(ctx) + ": expected symbol or string");
}

mjtObj parse_obj_type(const Val& v, const char* ctx) {
    std::string s = sym_or_str(v, ctx);
    if (s == "body")     return mjOBJ_BODY;
    if (s == "xbody")    return mjOBJ_XBODY;
    if (s == "joint")    return mjOBJ_JOINT;
    if (s == "dof")      return mjOBJ_DOF;
    if (s == "geom")     return mjOBJ_GEOM;
    if (s == "site")     return mjOBJ_SITE;
    if (s == "camera")   return mjOBJ_CAMERA;
    if (s == "light")    return mjOBJ_LIGHT;
    if (s == "mesh")     return mjOBJ_MESH;
    if (s == "skin")     return mjOBJ_SKIN;
    if (s == "hfield")   return mjOBJ_HFIELD;
    if (s == "texture")  return mjOBJ_TEXTURE;
    if (s == "material") return mjOBJ_MATERIAL;
    if (s == "pair")     return mjOBJ_PAIR;
    if (s == "equality") return mjOBJ_EQUALITY;
    if (s == "tendon")   return mjOBJ_TENDON;
    if (s == "actuator") return mjOBJ_ACTUATOR;
    if (s == "sensor")   return mjOBJ_SENSOR;
    if (s == "numeric")  return mjOBJ_NUMERIC;
    if (s == "key")      return mjOBJ_KEY;
    throw LispError(std::string(ctx) + ": unknown MuJoCo object type '" + s + "'");
}

int obj_count(const mjModel* m, mjtObj t) {
    switch (t) {
        case mjOBJ_BODY:     return m->nbody;
        case mjOBJ_XBODY:    return m->nbody;
        case mjOBJ_JOINT:    return m->njnt;
        case mjOBJ_DOF:      return m->nv;
        case mjOBJ_GEOM:     return m->ngeom;
        case mjOBJ_SITE:     return m->nsite;
        case mjOBJ_CAMERA:   return m->ncam;
        case mjOBJ_LIGHT:    return m->nlight;
        case mjOBJ_MESH:     return m->nmesh;
        case mjOBJ_MATERIAL: return m->nmat;
        case mjOBJ_TENDON:   return m->ntendon;
        case mjOBJ_ACTUATOR: return m->nu;
        case mjOBJ_SENSOR:   return m->nsensor;
        case mjOBJ_KEY:      return m->nkey;
        default:             return 0;
    }
}

const char* geom_type_name(int gt) {
    switch (gt) {
        case mjGEOM_PLANE:     return "plane";
        case mjGEOM_HFIELD:    return "hfield";
        case mjGEOM_SPHERE:    return "sphere";
        case mjGEOM_CAPSULE:   return "capsule";
        case mjGEOM_ELLIPSOID: return "ellipsoid";
        case mjGEOM_CYLINDER:  return "cylinder";
        case mjGEOM_BOX:       return "box";
        case mjGEOM_MESH:      return "mesh";
        default:               return "other";
    }
}

Val copy_mjtnum_1d(const mjtNum* src, int64_t n, torch::ScalarType dt = torch::kFloat64) {
    torch::Tensor t = torch::empty({n}, torch::kFloat64);
    if (n > 0) std::memcpy(t.data_ptr<double>(), src, static_cast<size_t>(n) * sizeof(double));
    return make_tensor(dt == torch::kFloat64 ? std::move(t) : t.to(dt));
}

Val copy_mjtnum_nd(const mjtNum* src, std::vector<int64_t> shape, torch::ScalarType dt = torch::kFloat64) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    torch::Tensor t = torch::empty(shape, torch::kFloat64);
    if (n > 0) std::memcpy(t.data_ptr<double>(), src, static_cast<size_t>(n) * sizeof(double));
    return make_tensor(dt == torch::kFloat64 ? std::move(t) : t.to(dt));
}

void write_val_to_mjtnum(const Val& v, mjtNum* dst, int64_t expected_n, const char* ctx) {
    if (v.is_tensor()) {
        torch::Tensor t = v.as_tensor()->tensor().detach().to(torch::kCPU, torch::kFloat64).contiguous();
        if (t.numel() != expected_n) {
            throw LispError(std::string(ctx) + ": expected " + std::to_string(expected_n) +
                            " elements, got " + std::to_string(t.numel()));
        }
        if (expected_n > 0) {
            std::memcpy(dst, t.data_ptr<double>(), static_cast<size_t>(expected_n) * sizeof(double));
        }
        return;
    }
    if (v.is_cons() || v.is_nil()) {
        auto elems = list_to_vec(v, ctx);
        if (static_cast<int64_t>(elems.size()) != expected_n) {
            throw LispError(std::string(ctx) + ": expected " + std::to_string(expected_n) +
                            " elements, got " + std::to_string(elems.size()));
        }
        for (int64_t i = 0; i < expected_n; ++i) dst[i] = elems[i].as_number();
        return;
    }
    if (v.is_number() && expected_n == 1) {
        dst[0] = v.as_number();
        return;
    }
    throw LispError(std::string(ctx) + ": expected Tensor or list of numbers");
}

torch::ScalarType optional_dtype(const std::vector<Val>& args, size_t idx,
                                 torch::ScalarType def = torch::kFloat64) {
    if (args.size() <= idx) return def;
    std::string s = sym_or_str(args[idx], "dtype");
    if (s == "float32" || s == "f32" || s == "float") return torch::kFloat32;
    if (s == "float64" || s == "f64" || s == "double") return torch::kFloat64;
    throw LispError("mujoco: unsupported dtype '" + s + "' (use 'float32 or 'float64)");
}

}  // namespace

}  // namespace litorch_mj

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_mj;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // ==================== Version & Model Loading ====================

    def("mj-version", [](const std::vector<Val>&, EnvObj*) -> Val {
        return make_string(mj_versionString());
    });

    def("mj-load-xml", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1 || !args[0].is_string()) {
            throw LispError("mj-load-xml: expected (mj-load-xml path)");
        }
        char err[1024] = {0};
        mjModel* m = mj_loadXML(args[0].as_string()->value().c_str(), nullptr, err, sizeof(err));
        if (!m) {
            throw LispError(std::string("mj-load-xml: ") + (err[0] ? err : "failed to load XML"));
        }
        return wrap_model(m);
    });

    def("mj-load-xml-string", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1 || !args[0].is_string()) {
            throw LispError("mj-load-xml-string: expected (mj-load-xml-string xml-string)");
        }
        char err[1024] = {0};
        mjSpec* spec = mj_parseXMLString(args[0].as_string()->value().c_str(), nullptr, err, sizeof(err));
        if (!spec) {
            throw LispError(std::string("mj-load-xml-string: parse error: ") +
                            (err[0] ? err : "unknown error"));
        }
        mjModel* m = mj_compile(spec, nullptr);
        std::string comp_err = (!m && mjs_getError(spec)) ? mjs_getError(spec) : "";
        mj_deleteSpec(spec);
        if (!m) {
            throw LispError("mj-load-xml-string: compile error: " +
                            (comp_err.empty() ? "unknown error" : comp_err));
        }
        return wrap_model(m);
    });

    def("mj-load-binary", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1 || !args[0].is_string()) {
            throw LispError("mj-load-binary: expected (mj-load-binary path)");
        }
        mjModel* m = mj_loadModel(args[0].as_string()->value().c_str(), nullptr);
        if (!m) throw LispError("mj-load-binary: failed to load " + args[0].as_string()->value());
        return wrap_model(m);
    });

    def("mj-save-binary", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-save-binary");
        mj_saveModel(mh->m, args.at(1).as_string()->value().c_str(), nullptr, 0);
        return Val::make_void();
    });

    // ==================== Model Introspection ====================

    def("mj-model-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-model-info");
        const mjModel* m = mh->m;
        auto* dict = new DictObj();
        auto put_i = [&](const char* k, int v) { dict->map()[k] = Val::make_int(v); };
        put_i("nq", m->nq);
        put_i("nv", m->nv);
        put_i("nu", m->nu);
        put_i("na", m->na);
        put_i("nbody", m->nbody);
        put_i("njnt", m->njnt);
        put_i("ngeom", m->ngeom);
        put_i("nsite", m->nsite);
        put_i("ncam", m->ncam);
        put_i("nmesh", m->nmesh);
        put_i("nsensor", m->nsensor);
        put_i("nsensordata", m->nsensordata);
        put_i("ntendon", m->ntendon);
        put_i("nkey", m->nkey);
        dict->map()["timestep"] = Val::make_float(m->opt.timestep);
        dict->map()["gravity"] =
                  vec_to_list({Val::make_float(m->opt.gravity[0]),
                               Val::make_float(m->opt.gravity[1]),
                               Val::make_float(m->opt.gravity[2])});
        return Val::adopt(dict);
    });

    def("mj-set-timestep!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-set-timestep!");
        mh->m->opt.timestep = args.at(1).as_number();
        return Val::make_void();
    });

    def("mj-set-gravity!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-set-gravity!");
        write_val_to_mjtnum(args.at(1), mh->m->opt.gravity, 3, "mj-set-gravity!");
        return Val::make_void();
    });

    def("mj-enable-energy!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-enable-energy!");
        bool en = (args.size() < 2) || args[1].is_truthy();
        if (en) mh->m->opt.enableflags |= mjENBL_ENERGY;
        else    mh->m->opt.enableflags &= ~mjENBL_ENERGY;
        return Val::make_void();
    });

    def("mj-name->id", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-name->id");
        mjtObj t = parse_obj_type(args.at(1), "mj-name->id");
        std::string name = sym_or_str(args.at(2), "mj-name->id");
        int id = mj_name2id(mh->m, t, name.c_str());
        return Val::make_int(id);
    });

    def("mj-id->name", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-id->name");
        mjtObj t = parse_obj_type(args.at(1), "mj-id->name");
        int id = static_cast<int>(args.at(2).as_int());
        const char* nm = mj_id2name(mh->m, t, id);
        return nm ? make_string(nm) : Val::make_bool(false);
    });

    def("mj-names", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-names");
        mjtObj t = parse_obj_type(args.at(1), "mj-names");
        int n = obj_count(mh->m, t);
        std::vector<Val> out;
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const char* nm = mj_id2name(mh->m, t, i);
            out.push_back(nm ? make_string(nm) : make_string(""));
        }
        return vec_to_list(out);
    });

    def("mj-ctrl-range", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-ctrl-range");
        return copy_mjtnum_nd(mh->m->actuator_ctrlrange, {mh->m->nu, 2},
                              optional_dtype(args, 1, torch::kFloat32));
    });

    def("mj-jnt-range", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-jnt-range");
        return copy_mjtnum_nd(mh->m->jnt_range, {mh->m->njnt, 2},
                              optional_dtype(args, 1, torch::kFloat32));
    });

    // Geom metadata list for 3D rendering: (id name type body-id data-id size-list rgba-list)
    def("mj-geom-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-geom-info");
        const mjModel* m = mh->m;
        std::vector<Val> out;
        out.reserve(static_cast<size_t>(m->ngeom));
        for (int i = 0; i < m->ngeom; ++i) {
            const char* nm = mj_id2name(m, mjOBJ_GEOM, i);
            int mid = m->geom_matid[i];
            float r = m->geom_rgba[i * 4 + 0];
            float g = m->geom_rgba[i * 4 + 1];
            float b = m->geom_rgba[i * 4 + 2];
            float a = m->geom_rgba[i * 4 + 3];
            if (mid >= 0 && mid < m->nmat) {
                r = m->mat_rgba[mid * 4 + 0];
                g = m->mat_rgba[mid * 4 + 1];
                b = m->mat_rgba[mid * 4 + 2];
                a = m->mat_rgba[mid * 4 + 3];
            }
            Val sz = vec_to_list({Val::make_float(m->geom_size[i * 3 + 0]),
                                  Val::make_float(m->geom_size[i * 3 + 1]),
                                  Val::make_float(m->geom_size[i * 3 + 2])});
            Val col = vec_to_list({Val::make_float(r), Val::make_float(g),
                                   Val::make_float(b), Val::make_float(a)});
            out.push_back(vec_to_list({Val::make_int(i),
                                       make_string(nm ? nm : ""),
                                       make_symbol(geom_type_name(m->geom_type[i])),
                                       Val::make_int(m->geom_bodyid[i]),
                                       Val::make_int(m->geom_dataid[i]),
                                       sz, col}));
        }
        return vec_to_list(out);
    });

    // Extract MuJoCo mesh asset -> (list verts [N,3] f32, indices [3*F] i64)
    def("mj-mesh-data", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-mesh-data");
        const mjModel* m = mh->m;
        int mid = static_cast<int>(args.at(1).as_int());
        if (mid < 0 || mid >= m->nmesh) {
            throw LispError("mj-mesh-data: mesh id out of range");
        }
        int vadr = m->mesh_vertadr[mid];
        int vnum = m->mesh_vertnum[mid];
        int fadr = m->mesh_faceadr[mid];
        int fnum = m->mesh_facenum[mid];
        torch::Tensor verts = torch::empty({vnum, 3}, torch::kFloat32);
        if (vnum > 0) {
            std::memcpy(verts.data_ptr<float>(), m->mesh_vert + vadr * 3,
                        static_cast<size_t>(vnum * 3) * sizeof(float));
        }
        torch::Tensor idx = torch::empty({fnum * 3}, torch::kInt64);
        int64_t* ip = idx.data_ptr<int64_t>();
        const int* src = m->mesh_face + fadr * 3;
        for (int i = 0; i < fnum * 3; ++i) ip[i] = static_cast<int64_t>(src[i]);
        return vec_to_list({make_tensor(std::move(verts)), make_tensor(std::move(idx))});
    });

    // ==================== mjData Creation & Stepping ====================

    def("mj-data-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto mh = unwrap_model(args.at(0), "mj-data-new");
        mjData* d = mj_makeData(mh->m);
        if (!d) throw LispError("mj-data-new: mj_makeData failed");
        mj_forward(mh->m, d);
        return wrap_data(mh, d);
    });

    def("mj-reset!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-reset!");
        if (args.size() >= 2 && args[1].is_int()) {
            int kid = static_cast<int>(args[1].as_int());
            if (kid < 0 || kid >= dh->model_ref->m->nkey) {
                throw LispError("mj-reset!: keyframe id out of range");
            }
            mj_resetDataKeyframe(dh->model_ref->m, dh->d, kid);
        } else {
            mj_resetData(dh->model_ref->m, dh->d);
        }
        mj_forward(dh->model_ref->m, dh->d);
        return Val::make_void();
    });

    def("mj-step!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-step!");
        int nsteps = (args.size() >= 2) ? static_cast<int>(args[1].as_int()) : 1;
        for (int i = 0; i < nsteps; ++i) {
            mj_step(dh->model_ref->m, dh->d);
        }
        return Val::make_void();
    });

    def("mj-step1!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-step1!");
        mj_step1(dh->model_ref->m, dh->d);
        return Val::make_void();
    });

    def("mj-step2!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-step2!");
        mj_step2(dh->model_ref->m, dh->d);
        return Val::make_void();
    });

    def("mj-forward!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-forward!");
        mj_forward(dh->model_ref->m, dh->d);
        return Val::make_void();
    });

    def("mj-inverse!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-inverse!");
        mj_inverse(dh->model_ref->m, dh->d);
        return Val::make_void();
    });

    def("mj-kinematics!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-kinematics!");
        mj_kinematics(dh->model_ref->m, dh->d);
        return Val::make_void();
    });

    // ==================== State, Controls, Sensors & Kinematics Tensors ====================

    def("mj-time", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_float(unwrap_data(args.at(0), "mj-time")->d->time);
    });
    def("mj-set-time!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_data(args.at(0), "mj-set-time!")->d->time = args.at(1).as_number();
        return Val::make_void();
    });

    def("mj-energy", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-energy");
        return vec_to_list({Val::make_float(dh->d->energy[0]), Val::make_float(dh->d->energy[1])});
    });

    def("mj-qpos", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-qpos");
        return copy_mjtnum_1d(dh->d->qpos, dh->model_ref->m->nq, optional_dtype(args, 1));
    });
    def("mj-set-qpos!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-set-qpos!");
        write_val_to_mjtnum(args.at(1), dh->d->qpos, dh->model_ref->m->nq, "mj-set-qpos!");
        return Val::make_void();
    });

    def("mj-qvel", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-qvel");
        return copy_mjtnum_1d(dh->d->qvel, dh->model_ref->m->nv, optional_dtype(args, 1));
    });
    def("mj-set-qvel!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-set-qvel!");
        write_val_to_mjtnum(args.at(1), dh->d->qvel, dh->model_ref->m->nv, "mj-set-qvel!");
        return Val::make_void();
    });

    def("mj-qacc", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-qacc");
        return copy_mjtnum_1d(dh->d->qacc, dh->model_ref->m->nv, optional_dtype(args, 1));
    });

    def("mj-ctrl", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-ctrl");
        return copy_mjtnum_1d(dh->d->ctrl, dh->model_ref->m->nu, optional_dtype(args, 1));
    });
    def("mj-set-ctrl!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-set-ctrl!");
        write_val_to_mjtnum(args.at(1), dh->d->ctrl, dh->model_ref->m->nu, "mj-set-ctrl!");
        return Val::make_void();
    });
    def("mj-set-ctrl-at!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-set-ctrl-at!");
        int idx = static_cast<int>(args.at(1).as_int());
        if (idx < 0 || idx >= dh->model_ref->m->nu) {
            throw LispError("mj-set-ctrl-at!: actuator index out of range");
        }
        dh->d->ctrl[idx] = args.at(2).as_number();
        return Val::make_void();
    });

    def("mj-qfrc-applied", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-qfrc-applied");
        return copy_mjtnum_1d(dh->d->qfrc_applied, dh->model_ref->m->nv, optional_dtype(args, 1));
    });
    def("mj-set-qfrc-applied!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-set-qfrc-applied!");
        write_val_to_mjtnum(args.at(1), dh->d->qfrc_applied, dh->model_ref->m->nv, "mj-set-qfrc-applied!");
        return Val::make_void();
    });

    def("mj-xfrc-applied", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-xfrc-applied");
        return copy_mjtnum_nd(dh->d->xfrc_applied, {dh->model_ref->m->nbody, 6}, optional_dtype(args, 1));
    });
    def("mj-set-xfrc-applied!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-set-xfrc-applied!");
        write_val_to_mjtnum(args.at(1), dh->d->xfrc_applied,
                            static_cast<int64_t>(dh->model_ref->m->nbody) * 6, "mj-set-xfrc-applied!");
        return Val::make_void();
    });

    def("mj-qfrc-bias", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-qfrc-bias");
        return copy_mjtnum_1d(dh->d->qfrc_bias, dh->model_ref->m->nv, optional_dtype(args, 1));
    });

    def("mj-qfrc-inverse", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-qfrc-inverse");
        return copy_mjtnum_1d(dh->d->qfrc_inverse, dh->model_ref->m->nv, optional_dtype(args, 1));
    });

    def("mj-sensordata", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-sensordata");
        return copy_mjtnum_1d(dh->d->sensordata, dh->model_ref->m->nsensordata, optional_dtype(args, 1));
    });

    // World-frame poses
    def("mj-xpos", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-xpos");
        return copy_mjtnum_nd(dh->d->xpos, {dh->model_ref->m->nbody, 3}, optional_dtype(args, 1));
    });
    def("mj-xquat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-xquat");
        return copy_mjtnum_nd(dh->d->xquat, {dh->model_ref->m->nbody, 4}, optional_dtype(args, 1));
    });
    def("mj-xmat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-xmat");
        return copy_mjtnum_nd(dh->d->xmat, {dh->model_ref->m->nbody, 3, 3}, optional_dtype(args, 1));
    });
    def("mj-cvel", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-cvel");
        return copy_mjtnum_nd(dh->d->cvel, {dh->model_ref->m->nbody, 6}, optional_dtype(args, 1));
    });
    def("mj-subtree-com", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-subtree-com");
        return copy_mjtnum_nd(dh->d->subtree_com, {dh->model_ref->m->nbody, 3}, optional_dtype(args, 1));
    });

    def("mj-geom-xpos", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-geom-xpos");
        return copy_mjtnum_nd(dh->d->geom_xpos, {dh->model_ref->m->ngeom, 3}, optional_dtype(args, 1));
    });
    def("mj-geom-xmat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-geom-xmat");
        return copy_mjtnum_nd(dh->d->geom_xmat, {dh->model_ref->m->ngeom, 3, 3}, optional_dtype(args, 1));
    });

    def("mj-site-xpos", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-site-xpos");
        return copy_mjtnum_nd(dh->d->site_xpos, {dh->model_ref->m->nsite, 3}, optional_dtype(args, 1));
    });
    def("mj-site-xmat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-site-xmat");
        return copy_mjtnum_nd(dh->d->site_xmat, {dh->model_ref->m->nsite, 3, 3}, optional_dtype(args, 1));
    });

    // ==================== Jacobians, Mass Matrix, Contacts & Linearization ====================

    def("mj-jac-body", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-jac-body");
        int bid = static_cast<int>(args.at(1).as_int());
        const mjModel* m = dh->model_ref->m;
        if (bid < 0 || bid >= m->nbody) throw LispError("mj-jac-body: body id out of range");
        torch::Tensor jp = torch::zeros({3, m->nv}, torch::kFloat64);
        torch::Tensor jr = torch::zeros({3, m->nv}, torch::kFloat64);
        mj_jacBody(m, dh->d, jp.data_ptr<double>(), jr.data_ptr<double>(), bid);
        auto dt = optional_dtype(args, 2);
        return vec_to_list({make_tensor(dt == torch::kFloat64 ? std::move(jp) : jp.to(dt)),
                            make_tensor(dt == torch::kFloat64 ? std::move(jr) : jr.to(dt))});
    });

    def("mj-jac-site", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-jac-site");
        int sid = static_cast<int>(args.at(1).as_int());
        const mjModel* m = dh->model_ref->m;
        if (sid < 0 || sid >= m->nsite) throw LispError("mj-jac-site: site id out of range");
        torch::Tensor jp = torch::zeros({3, m->nv}, torch::kFloat64);
        torch::Tensor jr = torch::zeros({3, m->nv}, torch::kFloat64);
        mj_jacSite(m, dh->d, jp.data_ptr<double>(), jr.data_ptr<double>(), sid);
        auto dt = optional_dtype(args, 2);
        return vec_to_list({make_tensor(dt == torch::kFloat64 ? std::move(jp) : jp.to(dt)),
                            make_tensor(dt == torch::kFloat64 ? std::move(jr) : jr.to(dt))});
    });

    def("mj-full-mass-matrix", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-full-mass-matrix");
        const mjModel* m = dh->model_ref->m;
        torch::Tensor M = torch::zeros({m->nv, m->nv}, torch::kFloat64);
        if (m->nv > 0) mj_fullM(m, dh->d, M.data_ptr<double>());
        auto dt = optional_dtype(args, 1);
        return make_tensor(dt == torch::kFloat64 ? std::move(M) : M.to(dt));
    });

    // Active contacts -> list of (geom1 geom2 dist (px py pz) (nx ny nz))
    def("mj-contacts", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-contacts");
        std::vector<Val> out;
        out.reserve(static_cast<size_t>(dh->d->ncon));
        for (int i = 0; i < dh->d->ncon; ++i) {
            const mjContact& c = dh->d->contact[i];
            Val pos = vec_to_list({Val::make_float(c.pos[0]), Val::make_float(c.pos[1]), Val::make_float(c.pos[2])});
            Val nrm = vec_to_list({Val::make_float(c.frame[0]), Val::make_float(c.frame[1]), Val::make_float(c.frame[2])});
            out.push_back(vec_to_list({Val::make_int(c.geom1), Val::make_int(c.geom2),
                                       Val::make_float(c.dist), pos, nrm}));
        }
        return vec_to_list(out);
    });

    // Finite-difference discrete transition Jacobians (A, B) for LQR / iLQR control!
    def("mj-transition-fd", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-transition-fd");
        double eps = (args.size() >= 2) ? args[1].as_number() : 1e-6;
        mjtByte centered = (args.size() >= 3) ? (args[2].is_truthy() ? 1 : 0) : 1;
        const mjModel* m = dh->model_ref->m;
        if (m->opt.integrator == mjINT_RK4) {
            throw LispError("mj-transition-fd: MuJoCo's mjd_transitionFD does not support RK4 integrator (use Euler or implicitfast)");
        }
        int64_t nx = static_cast<int64_t>(2 * m->nv + m->na);
        int64_t nu = static_cast<int64_t>(m->nu);
        torch::Tensor A = torch::zeros({nx, nx}, torch::kFloat64);
        torch::Tensor B = torch::zeros({nx, nu}, torch::kFloat64);
        mjd_transitionFD(m, dh->d, eps, centered,
                         nx > 0 ? A.data_ptr<double>() : nullptr,
                         (nx > 0 && nu > 0) ? B.data_ptr<double>() : nullptr,
                         nullptr, nullptr);
        return vec_to_list({make_tensor(std::move(A)), make_tensor(std::move(B))});
    });

    // Full physics state snapshot / restore (for MPC / MCTS / deterministic rollouts)
    def("mj-get-state", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-get-state");
        const mjModel* m = dh->model_ref->m;
        int sz = mj_stateSize(m, mjSTATE_FULLPHYSICS);
        torch::Tensor st = torch::empty({sz}, torch::kFloat64);
        if (sz > 0) mj_getState(m, dh->d, st.data_ptr<double>(), mjSTATE_FULLPHYSICS);
        return make_tensor(std::move(st));
    });

    def("mj-set-state!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto dh = unwrap_data(args.at(0), "mj-set-state!");
        const mjModel* m = dh->model_ref->m;
        int sz = mj_stateSize(m, mjSTATE_FULLPHYSICS);
        torch::Tensor st = args.at(1).as_tensor()->tensor().detach().to(torch::kCPU, torch::kFloat64).contiguous();
        if (st.numel() != sz) {
            throw LispError("mj-set-state!: expected state vector of size " + std::to_string(sz) +
                            ", got " + std::to_string(st.numel()));
        }
        if (sz > 0) mj_setState(m, dh->d, st.data_ptr<double>(), mjSTATE_FULLPHYSICS);
        mj_forward(m, dh->d);
        return Val::make_void();
    });
}
