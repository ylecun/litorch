// src/pjrt_ext.cpp — Zero-Python Native PJRT C-API Extension (StableHLO / XLA / Shardy)
//
// Dynamically loads any OpenXLA PJRT C-API plugin via `dlopen`:
//   - CPU:         pjrt_c_api_cpu_plugin.so  (works everywhere, supports multi-device Shardy simulation)
//   - NVIDIA CUDA: xla_cuda_plugin.so / pjrt_c_api_gpu_plugin.so
//   - Google TPU:  libtpu.so
//   - AMD ROCm:    xla_rocm_plugin.so
//   - Apple MPS:   libpjrt_plugin_mps.dylib
//
// Build: `make pjrt` -> `build/liblitorch_pjrt.so`
// Zero Python at runtime, zero OpenXLA build dependency (uses pure C `pjrt_c_api.h`).

#include "litorch_ffi.hpp"
#include "third_party/pjrt_c_api.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace litorch;

using GetPjrtApiFn = const PJRT_Api* (*)();

// ==================== PJRT Error & Event Helpers ====================

void check_pjrt_error(const PJRT_Api* api, PJRT_Error* err, const char* ctx) {
    if (!err) return;
    PJRT_Error_Message_Args msg_args{};
    msg_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
    msg_args.error = err;
    api->PJRT_Error_Message(&msg_args);
    std::string msg(msg_args.message ? msg_args.message : "unknown PJRT error",
                    msg_args.message_size);
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = err;
    api->PJRT_Error_Destroy(&destroy_args);
    throw LispError(std::string(ctx) + ": " + msg);
}

void await_and_destroy_event(const PJRT_Api* api, PJRT_Event* ev, const char* ctx) {
    if (!ev) return;
    PJRT_Event_Await_Args await_args{};
    await_args.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    await_args.event = ev;
    PJRT_Error* err = api->PJRT_Event_Await(&await_args);

    PJRT_Event_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
    destroy_args.event = ev;
    PJRT_Error* derr = api->PJRT_Event_Destroy(&destroy_args);

    if (err) {
        if (derr) {
            PJRT_Error_Destroy_Args ed{};
            ed.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
            ed.error = derr;
            api->PJRT_Error_Destroy(&ed);
        }
        check_pjrt_error(api, err, ctx);
    }
    if (derr) check_pjrt_error(api, derr, ctx);
}

// ==================== Minimal Zero-Dep Protobuf Encoder ====================
// Exact wire tags verified against openxla/xla/main/xla/pjrt/proto/compile_options.proto:
//   CompileOptionsProto:
//     executable_build_options = 3 (length-delimited)
//   ExecutableBuildOptionsProto:
//     num_replicas             = 4 (int64 varint)
//     num_partitions           = 5 (int64 varint)
//     use_spmd_partitioning    = 6 (bool varint)
//     use_auto_spmd_partitioning = 7 (bool varint)
//     use_shardy_partitioner   = 19 (bool varint)

void pb_write_varint(std::string& out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

void pb_write_tag(std::string& out, uint32_t field_num, uint32_t wire_type) {
    pb_write_varint(out, (static_cast<uint64_t>(field_num) << 3) | wire_type);
}

void pb_write_int64(std::string& out, uint32_t field_num, int64_t val) {
    pb_write_tag(out, field_num, 0);
    pb_write_varint(out, static_cast<uint64_t>(val));
}

void pb_write_bool(std::string& out, uint32_t field_num, bool val) {
    pb_write_tag(out, field_num, 0);
    pb_write_varint(out, val ? 1u : 0u);
}

void pb_write_bytes(std::string& out, uint32_t field_num, const std::string& payload) {
    pb_write_tag(out, field_num, 2);
    pb_write_varint(out, payload.size());
    out.append(payload);
}

std::string encode_compile_options_proto(int64_t num_replicas,
                                         int64_t num_partitions,
                                         bool use_spmd,
                                         bool use_auto_spmd,
                                         bool use_shardy) {
    std::string ebo;
    if (num_replicas > 0) pb_write_int64(ebo, 4, num_replicas);
    if (num_partitions > 0) pb_write_int64(ebo, 5, num_partitions);
    if (use_spmd) pb_write_bool(ebo, 6, true);
    if (use_auto_spmd) pb_write_bool(ebo, 7, true);
    if (use_shardy) pb_write_bool(ebo, 19, true);

    std::string co;
    if (!ebo.empty()) pb_write_bytes(co, 3, ebo);
    return co;
}

// ==================== Dtype Conversion Helpers ====================

PJRT_Buffer_Type scalar_type_to_pjrt(torch::ScalarType st) {
    switch (st) {
        case torch::kBool:     return PJRT_Buffer_Type_PRED;
        case torch::kInt8:     return PJRT_Buffer_Type_S8;
        case torch::kInt16:    return PJRT_Buffer_Type_S16;
        case torch::kInt32:    return PJRT_Buffer_Type_S32;
        case torch::kInt64:    return PJRT_Buffer_Type_S64;
        case torch::kUInt8:    return PJRT_Buffer_Type_U8;
        case torch::kFloat16:  return PJRT_Buffer_Type_F16;
        case torch::kBFloat16: return PJRT_Buffer_Type_BF16;
        case torch::kFloat32:  return PJRT_Buffer_Type_F32;
        case torch::kFloat64:  return PJRT_Buffer_Type_F64;
        default:
            throw LispError("pjrt: unsupported torch tensor dtype");
    }
}

torch::ScalarType pjrt_to_scalar_type(PJRT_Buffer_Type ty) {
    switch (ty) {
        case PJRT_Buffer_Type_PRED: return torch::kBool;
        case PJRT_Buffer_Type_S8:   return torch::kInt8;
        case PJRT_Buffer_Type_S16:  return torch::kInt16;
        case PJRT_Buffer_Type_S32:  return torch::kInt32;
        case PJRT_Buffer_Type_S64:  return torch::kInt64;
        case PJRT_Buffer_Type_U8:   return torch::kUInt8;
        case PJRT_Buffer_Type_F16:  return torch::kFloat16;
        case PJRT_Buffer_Type_BF16: return torch::kBFloat16;
        case PJRT_Buffer_Type_F32:  return torch::kFloat32;
        case PJRT_Buffer_Type_F64:  return torch::kFloat64;
        default:
            throw LispError("pjrt: unsupported PJRT buffer type (" + std::to_string(static_cast<int>(ty)) + ")");
    }
}

std::string pjrt_type_name(PJRT_Buffer_Type ty) {
    switch (ty) {
        case PJRT_Buffer_Type_PRED: return "bool";
        case PJRT_Buffer_Type_S8:   return "int8";
        case PJRT_Buffer_Type_S16:  return "int16";
        case PJRT_Buffer_Type_S32:  return "int32";
        case PJRT_Buffer_Type_S64:  return "int64";
        case PJRT_Buffer_Type_U8:   return "uint8";
        case PJRT_Buffer_Type_F16:  return "float16";
        case PJRT_Buffer_Type_BF16: return "bfloat16";
        case PJRT_Buffer_Type_F32:  return "float32";
        case PJRT_Buffer_Type_F64:  return "float64";
        default:                    return "unknown";
    }
}

// ==================== Managed Runtime Handles ====================

struct PjrtClientBox {
    void* dl_handle = nullptr;
    const PJRT_Api* api = nullptr;
    PJRT_Client* client = nullptr;
    std::string plugin_path;
    std::string platform_name;
    std::string platform_version;
    std::vector<PJRT_Device*> devices;
    int api_major = 0;
    int api_minor = 0;
};

struct PjrtExecBox {
    int64_t client_id = -1;
    const PJRT_Api* api = nullptr;
    PJRT_LoadedExecutable* loaded_exec = nullptr;
    PJRT_Executable* exec = nullptr;
    size_t num_outputs = 0;
    size_t num_devices = 1;
    int64_t code_bytes = -1;
    std::vector<PJRT_Device*> exec_devices;
};

struct PjrtBufferBox {
    int64_t client_id = -1;
    const PJRT_Api* api = nullptr;
    PJRT_Buffer* buffer = nullptr;
};

static std::mutex g_pjrt_mu;
static std::vector<std::unique_ptr<PjrtClientBox>> g_clients;
static std::vector<std::unique_ptr<PjrtExecBox>> g_execs;
static std::vector<std::unique_ptr<PjrtBufferBox>> g_buffers;
static std::vector<int64_t> g_free_buffer_ids;

PjrtClientBox* get_client(int64_t cid) {
    std::lock_guard<std::mutex> lk(g_pjrt_mu);
    if (cid < 0 || static_cast<size_t>(cid) >= g_clients.size() || !g_clients[static_cast<size_t>(cid)]) {
        throw LispError("pjrt: invalid client handle " + std::to_string(cid));
    }
    return g_clients[static_cast<size_t>(cid)].get();
}

PjrtExecBox* get_exec(int64_t eid) {
    std::lock_guard<std::mutex> lk(g_pjrt_mu);
    if (eid < 0 || static_cast<size_t>(eid) >= g_execs.size() || !g_execs[static_cast<size_t>(eid)]) {
        throw LispError("pjrt: invalid executable handle " + std::to_string(eid));
    }
    return g_execs[static_cast<size_t>(eid)].get();
}

PjrtBufferBox* get_buffer(int64_t bid) {
    std::lock_guard<std::mutex> lk(g_pjrt_mu);
    if (bid < 0 || static_cast<size_t>(bid) >= g_buffers.size() || !g_buffers[static_cast<size_t>(bid)]) {
        throw LispError("pjrt: invalid buffer handle " + std::to_string(bid));
    }
    return g_buffers[static_cast<size_t>(bid)].get();
}

int64_t register_buffer(int64_t client_id, const PJRT_Api* api, PJRT_Buffer* buf) {
    auto b = std::make_unique<PjrtBufferBox>();
    b->client_id = client_id;
    b->api = api;
    b->buffer = buf;
    std::lock_guard<std::mutex> lk(g_pjrt_mu);
    if (!g_free_buffer_ids.empty()) {
        int64_t id = g_free_buffer_ids.back();
        g_free_buffer_ids.pop_back();
        g_buffers[static_cast<size_t>(id)] = std::move(b);
        return id;
    }
    g_buffers.push_back(std::move(b));
    return static_cast<int64_t>(g_buffers.size() - 1);
}

void destroy_buffer_raw(const PJRT_Api* api, PJRT_Buffer* buf) {
    if (!buf) return;
    PJRT_Buffer_Destroy_Args dargs{};
    dargs.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
    dargs.buffer = buf;
    PJRT_Error* err = api->PJRT_Buffer_Destroy(&dargs);
    if (err) {
        PJRT_Error_Destroy_Args ed{};
        ed.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
        ed.error = err;
        api->PJRT_Error_Destroy(&ed);
    }
}

PJRT_Buffer* tensor_to_pjrt_buffer_raw(PjrtClientBox* c, const torch::Tensor& t_in, size_t dev_idx) {
    if (dev_idx >= c->devices.size()) {
        throw LispError("pjrt: device index " + std::to_string(dev_idx) +
                        " out of range (num_devices=" + std::to_string(c->devices.size()) + ")");
    }
    torch::Tensor host_t = t_in.is_cpu() ? t_in.contiguous() : t_in.cpu().contiguous();
    std::vector<int64_t> dims(host_t.sizes().begin(), host_t.sizes().end());
    PJRT_Buffer_Type pty = scalar_type_to_pjrt(host_t.scalar_type());

    PJRT_Client_BufferFromHostBuffer_Args bargs{};
    bargs.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    bargs.client = c->client;
    bargs.data = host_t.data_ptr();
    bargs.type = pty;
    bargs.dims = dims.empty() ? nullptr : dims.data();
    bargs.num_dims = dims.size();
    bargs.byte_strides = nullptr;
    bargs.num_byte_strides = 0;
    bargs.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    bargs.device = c->devices[dev_idx];
    bargs.memory = nullptr;
    bargs.device_layout = nullptr;

    check_pjrt_error(c->api, c->api->PJRT_Client_BufferFromHostBuffer(&bargs),
                     "PJRT_Client_BufferFromHostBuffer");
    if (bargs.done_with_host_buffer) {
        await_and_destroy_event(c->api, bargs.done_with_host_buffer, "PJRT_BufferFromHostBuffer await");
    }
    return bargs.buffer;
}

torch::Tensor pjrt_buffer_to_tensor_raw(const PJRT_Api* api, PJRT_Buffer* buf) {
    PJRT_Buffer_ElementType_Args et_args{};
    et_args.struct_size = PJRT_Buffer_ElementType_Args_STRUCT_SIZE;
    et_args.buffer = buf;
    check_pjrt_error(api, api->PJRT_Buffer_ElementType(&et_args), "PJRT_Buffer_ElementType");

    PJRT_Buffer_Dimensions_Args dim_args{};
    dim_args.struct_size = PJRT_Buffer_Dimensions_Args_STRUCT_SIZE;
    dim_args.buffer = buf;
    check_pjrt_error(api, api->PJRT_Buffer_Dimensions(&dim_args), "PJRT_Buffer_Dimensions");

    std::vector<int64_t> shape(dim_args.dims, dim_args.dims + dim_args.num_dims);
    torch::ScalarType st = pjrt_to_scalar_type(et_args.type);
    torch::Tensor out = torch::empty(shape, torch::TensorOptions().dtype(st).device(torch::kCPU));

    PJRT_Buffer_ToHostBuffer_Args th_args{};
    th_args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    th_args.src = buf;
    th_args.host_layout = nullptr;
    th_args.dst = out.data_ptr();
    th_args.dst_size = out.nbytes();
    check_pjrt_error(api, api->PJRT_Buffer_ToHostBuffer(&th_args), "PJRT_Buffer_ToHostBuffer");
    if (th_args.event) {
        await_and_destroy_event(api, th_args.event, "PJRT_Buffer_ToHostBuffer await");
    }
    return out;
}

Val dict_lookup(const Val& dict_val, const char* sym_name) {
    if (!dict_val.is_dict()) return Val::nil();
    const auto& m = dict_val.as_dict()->map();
    auto it = m.find(make_symbol(sym_name));
    if (it != m.end()) return it->second;
    auto it2 = m.find(make_string(sym_name));
    if (it2 != m.end()) return it2->second;
    return Val::nil();
}

}  // namespace

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    auto def = [&](const char* name, litorch::BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // (pjrt-load-plugin! plugin-path [options-dict]) -> client-id
    def("pjrt-load-plugin!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 1 || args.size() > 2) {
            throw LispError("pjrt-load-plugin!: expects (plugin-path [options-dict])");
        }
        std::string path = args[0].as_string()->value();

        // Optional client create options (e.g., 'cpu-device-count -> "cpu_device_count")
        std::vector<std::string> opt_names;
        std::vector<std::string> opt_str_vals;
        std::vector<PJRT_NamedValue> named_opts;
        if (args.size() == 2 && args[1].is_dict()) {
            const auto& m = args[1].as_dict()->map();
            opt_names.reserve(m.size());
            opt_str_vals.reserve(m.size());
            named_opts.reserve(m.size());
            for (const auto& kv : m) {
                std::string k = kv.first.is_symbol() ? kv.first.as_symbol()->name()
                                                     : kv.first.as_string()->value();
                for (char& ch : k) {
                    if (ch == '-') ch = '_';
                }
                opt_names.push_back(k);
                PJRT_NamedValue nv{};
                nv.struct_size = PJRT_NamedValue_STRUCT_SIZE;
                nv.name = opt_names.back().c_str();
                nv.name_size = opt_names.back().size();
                if (kv.second.is_int()) {
                    nv.type = PJRT_NamedValue_kInt64;
                    nv.int64_value = kv.second.as_int();
                    nv.value_size = 1;
                } else if (kv.second.is_bool()) {
                    nv.type = PJRT_NamedValue_kBool;
                    nv.bool_value = kv.second.as_bool();
                    nv.value_size = 1;
                } else if (kv.second.is_float()) {
                    nv.type = PJRT_NamedValue_kFloat;
                    nv.float_value = static_cast<float>(kv.second.as_number());
                    nv.value_size = 1;
                } else if (kv.second.is_string()) {
                    opt_str_vals.push_back(kv.second.as_string()->value());
                    nv.type = PJRT_NamedValue_kString;
                    nv.string_value = opt_str_vals.back().c_str();
                    nv.value_size = opt_str_vals.back().size();
                } else {
                    throw LispError("pjrt-load-plugin!: unsupported option value type for " + k);
                }
                named_opts.push_back(nv);
            }
        }

        // Default XLA GPU BFC allocator to on-demand allocation (unless user explicitly set
        // XLA_PYTHON_CLIENT_PREALLOCATE / XLA_PYTHON_CLIENT_MEM_FRACTION) so LibTorch CUDA
        // and OpenXLA CUDA coexist cleanly in the same GPU process without grabbing 75% VRAM.
#ifndef _WIN32
        if (!std::getenv("XLA_PYTHON_CLIENT_MEM_FRACTION")) {
            setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false", 0);
        }
#endif
        void* dl = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!dl) {
            const char* e = dlerror();
            throw LispError("pjrt-load-plugin!: dlopen('" + path + "') failed: " + (e ? e : "unknown"));
        }
        auto get_api = reinterpret_cast<GetPjrtApiFn>(dlsym(dl, "GetPjrtApi"));
        if (!get_api) {
            throw LispError("pjrt-load-plugin!: symbol 'GetPjrtApi' not found in " + path);
        }
        const PJRT_Api* api = get_api();
        if (!api) {
            throw LispError("pjrt-load-plugin!: GetPjrtApi() returned null");
        }

        // One-time plugin initialization
        if (api->PJRT_Plugin_Initialize) {
            PJRT_Plugin_Initialize_Args init_args{};
            init_args.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
            check_pjrt_error(api, api->PJRT_Plugin_Initialize(&init_args), "PJRT_Plugin_Initialize");
        }

        PJRT_Client_Create_Args cargs{};
        cargs.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
        cargs.create_options = named_opts.empty() ? nullptr : named_opts.data();
        cargs.num_options = named_opts.size();
        check_pjrt_error(api, api->PJRT_Client_Create(&cargs), "PJRT_Client_Create");

        auto box = std::make_unique<PjrtClientBox>();
        box->dl_handle = dl;
        box->api = api;
        box->client = cargs.client;
        box->plugin_path = path;
        box->api_major = api->pjrt_api_version.major_version;
        box->api_minor = api->pjrt_api_version.minor_version;

        // Platform name & version
        PJRT_Client_PlatformName_Args pn{};
        pn.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
        pn.client = box->client;
        check_pjrt_error(api, api->PJRT_Client_PlatformName(&pn), "PJRT_Client_PlatformName");
        box->platform_name.assign(pn.platform_name, pn.platform_name_size);

        PJRT_Client_PlatformVersion_Args pv{};
        pv.struct_size = PJRT_Client_PlatformVersion_Args_STRUCT_SIZE;
        pv.client = box->client;
        check_pjrt_error(api, api->PJRT_Client_PlatformVersion(&pv), "PJRT_Client_PlatformVersion");
        box->platform_version.assign(pv.platform_version, pv.platform_version_size);

        // Addressable devices
        PJRT_Client_AddressableDevices_Args da{};
        da.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
        da.client = box->client;
        check_pjrt_error(api, api->PJRT_Client_AddressableDevices(&da), "PJRT_Client_AddressableDevices");
        box->devices.assign(da.addressable_devices, da.addressable_devices + da.num_addressable_devices);

        std::lock_guard<std::mutex> lk(g_pjrt_mu);
        g_clients.push_back(std::move(box));
        return Val::make_int(static_cast<int64_t>(g_clients.size() - 1));
    });

    // (pjrt-client-info client-id) -> dict
    def("pjrt-client-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("pjrt-client-info: expects (client-id)");
        PjrtClientBox* c = get_client(args[0].as_int());

        Val d = make_dict();
        auto& m = d.as_dict()->map();
        m[make_symbol("platform")] = make_string(c->platform_name);
        m[make_symbol("version")] = make_string(c->platform_version);
        m[make_symbol("plugin-path")] = make_string(c->plugin_path);
        m[make_symbol("api-major")] = Val::make_int(c->api_major);
        m[make_symbol("api-minor")] = Val::make_int(c->api_minor);
        m[make_symbol("num-devices")] = Val::make_int(static_cast<int64_t>(c->devices.size()));

        std::vector<Val> dev_list;
        for (PJRT_Device* dev : c->devices) {
            PJRT_Device_GetDescription_Args gd{};
            gd.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
            gd.device = dev;
            check_pjrt_error(c->api, c->api->PJRT_Device_GetDescription(&gd), "PJRT_Device_GetDescription");

            PJRT_DeviceDescription_Id_Args id_a{};
            id_a.struct_size = PJRT_DeviceDescription_Id_Args_STRUCT_SIZE;
            id_a.device_description = gd.device_description;
            check_pjrt_error(c->api, c->api->PJRT_DeviceDescription_Id(&id_a), "PJRT_DeviceDescription_Id");

            PJRT_DeviceDescription_Kind_Args kind_a{};
            kind_a.struct_size = PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE;
            kind_a.device_description = gd.device_description;
            check_pjrt_error(c->api, c->api->PJRT_DeviceDescription_Kind(&kind_a), "PJRT_DeviceDescription_Kind");

            PJRT_DeviceDescription_ToString_Args ts_a{};
            ts_a.struct_size = PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE;
            ts_a.device_description = gd.device_description;
            check_pjrt_error(c->api, c->api->PJRT_DeviceDescription_ToString(&ts_a), "PJRT_DeviceDescription_ToString");

            Val dd = make_dict();
            auto& dm = dd.as_dict()->map();
            dm[make_symbol("id")] = Val::make_int(id_a.id);
            dm[make_symbol("kind")] = make_string(std::string(kind_a.device_kind, kind_a.device_kind_size));
            dm[make_symbol("name")] = make_string(std::string(ts_a.to_string, ts_a.to_string_size));
            dev_list.push_back(dd);
        }
        m[make_symbol("devices")] = vec_to_list(dev_list);
        return d;
    });

    // (pjrt-compile client-id mlir-code [opts-dict]) -> exec-id
    def("pjrt-compile", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("pjrt-compile: expects (client-id mlir-code [opts-dict])");
        }
        int64_t cid = args[0].as_int();
        PjrtClientBox* c = get_client(cid);
        std::string code = args[1].as_string()->value();

        int64_t num_replicas = 1;
        int64_t num_partitions = 1;
        bool use_spmd = false;
        bool use_auto_spmd = false;
        bool use_shardy = false;
        std::string format = "mlir";

        if (args.size() == 3 && args[2].is_dict()) {
            Val v;
            if (!(v = dict_lookup(args[2], "num-replicas")).is_nil()) num_replicas = v.as_int();
            if (!(v = dict_lookup(args[2], "num-partitions")).is_nil()) num_partitions = v.as_int();
            if (!(v = dict_lookup(args[2], "spmd?")).is_nil()) use_spmd = v.is_truthy();
            if (!(v = dict_lookup(args[2], "auto-spmd?")).is_nil()) use_auto_spmd = v.is_truthy();
            if (!(v = dict_lookup(args[2], "shardy?")).is_nil()) use_shardy = v.is_truthy();
            if (!(v = dict_lookup(args[2], "format")).is_nil()) format = v.as_string()->value();
        }
        if (num_partitions > 1 || use_shardy) {
            use_spmd = true;
        }

        std::string opts_proto = encode_compile_options_proto(
            num_replicas, num_partitions, use_spmd, use_auto_spmd, use_shardy);

        PJRT_Program prog{};
        prog.struct_size = PJRT_Program_STRUCT_SIZE;
        prog.code = code.data();
        prog.code_size = code.size();
        prog.format = format.c_str();
        prog.format_size = format.size();

        PJRT_Client_Compile_Args ca{};
        ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
        ca.client = c->client;
        ca.program = &prog;
        ca.compile_options = opts_proto.data();
        ca.compile_options_size = opts_proto.size();
        check_pjrt_error(c->api, c->api->PJRT_Client_Compile(&ca), "PJRT_Client_Compile");

        auto eb = std::make_unique<PjrtExecBox>();
        eb->client_id = cid;
        eb->api = c->api;
        eb->loaded_exec = ca.executable;

        // Get PJRT_Executable handle for num_outputs & code size
        PJRT_LoadedExecutable_GetExecutable_Args ge{};
        ge.struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE;
        ge.loaded_executable = eb->loaded_exec;
        check_pjrt_error(c->api, c->api->PJRT_LoadedExecutable_GetExecutable(&ge),
                         "PJRT_LoadedExecutable_GetExecutable");
        eb->exec = ge.executable;

        PJRT_Executable_NumOutputs_Args no{};
        no.struct_size = PJRT_Executable_NumOutputs_Args_STRUCT_SIZE;
        no.executable = eb->exec;
        check_pjrt_error(c->api, c->api->PJRT_Executable_NumOutputs(&no), "PJRT_Executable_NumOutputs");
        eb->num_outputs = no.num_outputs;

        if (c->api->PJRT_Executable_SizeOfGeneratedCodeInBytes) {
            PJRT_Executable_SizeOfGeneratedCodeInBytes_Args cs{};
            cs.struct_size = PJRT_Executable_SizeOfGeneratedCodeInBytes_Args_STRUCT_SIZE;
            cs.executable = eb->exec;
            PJRT_Error* cerr = c->api->PJRT_Executable_SizeOfGeneratedCodeInBytes(&cs);
            if (!cerr) {
                eb->code_bytes = cs.size_in_bytes;
            } else {
                PJRT_Error_Destroy_Args ed{};
                ed.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
                ed.error = cerr;
                c->api->PJRT_Error_Destroy(&ed);
            }
        }

        PJRT_LoadedExecutable_AddressableDevices_Args ad{};
        ad.struct_size = PJRT_LoadedExecutable_AddressableDevices_Args_STRUCT_SIZE;
        ad.executable = eb->loaded_exec;
        check_pjrt_error(c->api, c->api->PJRT_LoadedExecutable_AddressableDevices(&ad),
                         "PJRT_LoadedExecutable_AddressableDevices");
        eb->exec_devices.assign(ad.addressable_devices, ad.addressable_devices + ad.num_addressable_devices);
        eb->num_devices = eb->exec_devices.size();

        std::lock_guard<std::mutex> lk(g_pjrt_mu);
        g_execs.push_back(std::move(eb));
        return Val::make_int(static_cast<int64_t>(g_execs.size() - 1));
    });

    // (pjrt-executable-info exec-id) -> dict
    def("pjrt-executable-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("pjrt-executable-info: expects (exec-id)");
        PjrtExecBox* eb = get_exec(args[0].as_int());
        Val d = make_dict();
        auto& m = d.as_dict()->map();
        m[make_symbol("num-outputs")] = Val::make_int(static_cast<int64_t>(eb->num_outputs));
        m[make_symbol("num-devices")] = Val::make_int(static_cast<int64_t>(eb->num_devices));
        m[make_symbol("code-bytes")] = Val::make_int(eb->code_bytes);
        return d;
    });

    // (pjrt-buffer-from-tensor client-id tensor [device-idx]) -> buf-id
    def("pjrt-buffer-from-tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("pjrt-buffer-from-tensor: expects (client-id tensor [device-idx])");
        }
        int64_t cid = args[0].as_int();
        PjrtClientBox* c = get_client(cid);
        if (!args[1].is_tensor()) throw LispError("pjrt-buffer-from-tensor: arg 2 must be a Tensor");
        size_t dev_idx = (args.size() == 3) ? static_cast<size_t>(args[2].as_int()) : 0;
        PJRT_Buffer* buf = tensor_to_pjrt_buffer_raw(c, args[1].as_tensor()->tensor(), dev_idx);
        return Val::make_int(register_buffer(cid, c->api, buf));
    });

    // (pjrt-buffer->tensor buf-id) -> Tensor
    def("pjrt-buffer->tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("pjrt-buffer->tensor: expects (buf-id)");
        PjrtBufferBox* b = get_buffer(args[0].as_int());
        torch::Tensor t = pjrt_buffer_to_tensor_raw(b->api, b->buffer);
        return Val::adopt(new TensorObj(std::move(t)));
    });

    // (pjrt-buffer-info buf-id) -> dict
    def("pjrt-buffer-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("pjrt-buffer-info: expects (buf-id)");
        PjrtBufferBox* b = get_buffer(args[0].as_int());

        PJRT_Buffer_ElementType_Args et{};
        et.struct_size = PJRT_Buffer_ElementType_Args_STRUCT_SIZE;
        et.buffer = b->buffer;
        check_pjrt_error(b->api, b->api->PJRT_Buffer_ElementType(&et), "PJRT_Buffer_ElementType");

        PJRT_Buffer_Dimensions_Args dm{};
        dm.struct_size = PJRT_Buffer_Dimensions_Args_STRUCT_SIZE;
        dm.buffer = b->buffer;
        check_pjrt_error(b->api, b->api->PJRT_Buffer_Dimensions(&dm), "PJRT_Buffer_Dimensions");

        std::vector<Val> sh;
        for (size_t i = 0; i < dm.num_dims; ++i) sh.push_back(Val::make_int(dm.dims[i]));

        Val d = make_dict();
        auto& m = d.as_dict()->map();
        m[make_symbol("shape")] = vec_to_list(sh);
        m[make_symbol("dtype")] = make_symbol(pjrt_type_name(et.type));
        return d;
    });

    // (pjrt-buffer-free! buf-id)
    def("pjrt-buffer-free!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("pjrt-buffer-free!: expects (buf-id)");
        int64_t bid = args[0].as_int();
        std::unique_ptr<PjrtBufferBox> owned;
        {
            std::lock_guard<std::mutex> lk(g_pjrt_mu);
            if (bid >= 0 && static_cast<size_t>(bid) < g_buffers.size() && g_buffers[static_cast<size_t>(bid)]) {
                owned = std::move(g_buffers[static_cast<size_t>(bid)]);
                g_free_buffer_ids.push_back(bid);
            }
        }
        if (owned && owned->buffer) {
            destroy_buffer_raw(owned->api, owned->buffer);
        }
        return Val::make_void();
    });

    // (pjrt-run! exec-id arg-tensors-list) -> list of output Tensors (single-device convenience)
    def("pjrt-run!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("pjrt-run!: expects (exec-id arg-tensors-list)");
        PjrtExecBox* eb = get_exec(args[0].as_int());
        PjrtClientBox* c = get_client(eb->client_id);
        auto in_vals = list_to_vec(args[1], "pjrt-run! args");
        if (eb->num_devices != 1) {
            throw LispError("pjrt-run!: executable spans " + std::to_string(eb->num_devices) +
                            " devices — use (pjrt-run-spmd! exec-id per-device-tensor-lists)");
        }

        std::vector<PJRT_Buffer*> in_bufs;
        std::vector<bool> owned_in;
        in_bufs.reserve(in_vals.size());
        owned_in.reserve(in_vals.size());
        for (const Val& v : in_vals) {
            if (v.is_tensor()) {
                in_bufs.push_back(tensor_to_pjrt_buffer_raw(c, v.as_tensor()->tensor(), 0));
                owned_in.push_back(true);
            } else if (v.is_int()) {
                in_bufs.push_back(get_buffer(v.as_int())->buffer);
                owned_in.push_back(false);
            } else {
                throw LispError("pjrt-run!: arguments must be Tensors or PJRT buffer handles");
            }
        }

        PJRT_Buffer* const* arg_lists[1] = { in_bufs.empty() ? nullptr : in_bufs.data() };
        std::vector<PJRT_Buffer*> out_bufs(eb->num_outputs, nullptr);
        PJRT_Buffer** out_lists[1] = { out_bufs.empty() ? nullptr : out_bufs.data() };
        PJRT_Event* done_ev[1] = { nullptr };

        PJRT_ExecuteOptions eopts{};
        eopts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;

        PJRT_LoadedExecutable_Execute_Args exa{};
        exa.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
        exa.executable = eb->loaded_exec;
        exa.options = &eopts;
        exa.argument_lists = arg_lists;
        exa.num_devices = 1;
        exa.num_args = in_bufs.size();
        exa.output_lists = out_lists;
        exa.device_complete_events = done_ev;
        exa.execute_device = nullptr;

        PJRT_Error* err = eb->api->PJRT_LoadedExecutable_Execute(&exa);
        if (err) {
            for (size_t i = 0; i < in_bufs.size(); ++i) {
                if (owned_in[i]) destroy_buffer_raw(eb->api, in_bufs[i]);
            }
            check_pjrt_error(eb->api, err, "PJRT_LoadedExecutable_Execute");
        }
        if (done_ev[0]) {
            await_and_destroy_event(eb->api, done_ev[0], "PJRT_LoadedExecutable_Execute await");
        }
        for (size_t i = 0; i < in_bufs.size(); ++i) {
            if (owned_in[i]) destroy_buffer_raw(eb->api, in_bufs[i]);
        }

        std::vector<Val> outs;
        outs.reserve(out_bufs.size());
        for (PJRT_Buffer* ob : out_bufs) {
            torch::Tensor t = pjrt_buffer_to_tensor_raw(eb->api, ob);
            destroy_buffer_raw(eb->api, ob);
            outs.push_back(Val::adopt(new TensorObj(std::move(t))));
        }
        return vec_to_list(outs);
    });

    // (pjrt-run-spmd! exec-id per-device-arg-lists) -> list of per-device output Tensor lists
    def("pjrt-run-spmd!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) {
            throw LispError("pjrt-run-spmd!: expects (exec-id per-device-arg-lists)");
        }
        PjrtExecBox* eb = get_exec(args[0].as_int());
        PjrtClientBox* c = get_client(eb->client_id);
        auto dev_lists = list_to_vec(args[1], "pjrt-run-spmd! per-device-arg-lists");
        if (dev_lists.size() != eb->num_devices) {
            throw LispError("pjrt-run-spmd!: expected " + std::to_string(eb->num_devices) +
                            " device argument lists, got " + std::to_string(dev_lists.size()));
        }

        size_t ndev = eb->num_devices;
        size_t nargs = 0;
        std::vector<std::vector<PJRT_Buffer*>> in_bufs(ndev);
        std::vector<std::vector<bool>> owned_in(ndev);
        for (size_t d = 0; d < ndev; ++d) {
            auto d_vals = list_to_vec(dev_lists[d], "pjrt-run-spmd! device args");
            if (d == 0) nargs = d_vals.size();
            else if (d_vals.size() != nargs) {
                throw LispError("pjrt-run-spmd!: all devices must receive the same number of arguments");
            }
            in_bufs[d].reserve(nargs);
            owned_in[d].reserve(nargs);
            for (const Val& v : d_vals) {
                if (v.is_tensor()) {
                    in_bufs[d].push_back(tensor_to_pjrt_buffer_raw(c, v.as_tensor()->tensor(), d));
                    owned_in[d].push_back(true);
                } else if (v.is_int()) {
                    in_bufs[d].push_back(get_buffer(v.as_int())->buffer);
                    owned_in[d].push_back(false);
                } else {
                    throw LispError("pjrt-run-spmd!: arguments must be Tensors or PJRT buffer handles");
                }
            }
        }

        std::vector<PJRT_Buffer* const*> arg_ptrs(ndev, nullptr);
        std::vector<std::vector<PJRT_Buffer*>> out_bufs(ndev, std::vector<PJRT_Buffer*>(eb->num_outputs, nullptr));
        std::vector<PJRT_Buffer**> out_ptrs(ndev, nullptr);
        std::vector<PJRT_Event*> done_evs(ndev, nullptr);
        for (size_t d = 0; d < ndev; ++d) {
            arg_ptrs[d] = in_bufs[d].empty() ? nullptr : in_bufs[d].data();
            out_ptrs[d] = out_bufs[d].empty() ? nullptr : out_bufs[d].data();
        }

        PJRT_ExecuteOptions eopts{};
        eopts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;

        PJRT_LoadedExecutable_Execute_Args exa{};
        exa.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
        exa.executable = eb->loaded_exec;
        exa.options = &eopts;
        exa.argument_lists = arg_ptrs.data();
        exa.num_devices = ndev;
        exa.num_args = nargs;
        exa.output_lists = out_ptrs.data();
        exa.device_complete_events = done_evs.data();
        exa.execute_device = nullptr;

        PJRT_Error* err = eb->api->PJRT_LoadedExecutable_Execute(&exa);
        if (err) {
            for (size_t d = 0; d < ndev; ++d) {
                for (size_t i = 0; i < in_bufs[d].size(); ++i) {
                    if (owned_in[d][i]) destroy_buffer_raw(eb->api, in_bufs[d][i]);
                }
            }
            check_pjrt_error(eb->api, err, "PJRT_LoadedExecutable_Execute (SPMD)");
        }
        for (size_t d = 0; d < ndev; ++d) {
            if (done_evs[d]) {
                await_and_destroy_event(eb->api, done_evs[d], "PJRT_LoadedExecutable_Execute (SPMD) await");
            }
        }
        for (size_t d = 0; d < ndev; ++d) {
            for (size_t i = 0; i < in_bufs[d].size(); ++i) {
                if (owned_in[d][i]) destroy_buffer_raw(eb->api, in_bufs[d][i]);
            }
        }

        std::vector<Val> dev_outs;
        dev_outs.reserve(ndev);
        for (size_t d = 0; d < ndev; ++d) {
            std::vector<Val> one_dev;
            one_dev.reserve(eb->num_outputs);
            for (PJRT_Buffer* ob : out_bufs[d]) {
                torch::Tensor t = pjrt_buffer_to_tensor_raw(eb->api, ob);
                destroy_buffer_raw(eb->api, ob);
                one_dev.push_back(Val::adopt(new TensorObj(std::move(t))));
            }
            dev_outs.push_back(vec_to_list(one_dev));
        }
        return vec_to_list(dev_outs);
    });

    // (pjrt-execute! exec-id buf-id-list) -> list of persistent output buf-ids (for keeping tensors on device!)
    def("pjrt-execute!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("pjrt-execute!: expects (exec-id buf-id-list)");
        PjrtExecBox* eb = get_exec(args[0].as_int());
        auto in_vals = list_to_vec(args[1], "pjrt-execute! buf-id-list");
        if (eb->num_devices != 1) {
            throw LispError("pjrt-execute!: single-device buffer execution requires num_devices == 1");
        }
        std::vector<PJRT_Buffer*> in_bufs;
        in_bufs.reserve(in_vals.size());
        for (const Val& v : in_vals) in_bufs.push_back(get_buffer(v.as_int())->buffer);

        PJRT_Buffer* const* arg_lists[1] = { in_bufs.empty() ? nullptr : in_bufs.data() };
        std::vector<PJRT_Buffer*> out_bufs(eb->num_outputs, nullptr);
        PJRT_Buffer** out_lists[1] = { out_bufs.empty() ? nullptr : out_bufs.data() };
        PJRT_Event* done_ev[1] = { nullptr };

        PJRT_ExecuteOptions eopts{};
        eopts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;

        PJRT_LoadedExecutable_Execute_Args exa{};
        exa.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
        exa.executable = eb->loaded_exec;
        exa.options = &eopts;
        exa.argument_lists = arg_lists;
        exa.num_devices = 1;
        exa.num_args = in_bufs.size();
        exa.output_lists = out_lists;
        exa.device_complete_events = done_ev;
        exa.execute_device = nullptr;

        check_pjrt_error(eb->api, eb->api->PJRT_LoadedExecutable_Execute(&exa), "PJRT_LoadedExecutable_Execute");
        if (done_ev[0]) {
            await_and_destroy_event(eb->api, done_ev[0], "PJRT_LoadedExecutable_Execute await");
        }

        std::vector<Val> out_ids;
        out_ids.reserve(out_bufs.size());
        for (PJRT_Buffer* ob : out_bufs) {
            out_ids.push_back(Val::make_int(register_buffer(eb->client_id, eb->api, ob)));
        }
        return vec_to_list(out_ids);
    });

    // (pjrt-execute-spmd! exec-id per-device-buf-id-lists) -> list of per-device output buf-id lists
    def("pjrt-execute-spmd!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) {
            throw LispError("pjrt-execute-spmd!: expects (exec-id per-device-buf-id-lists)");
        }
        PjrtExecBox* eb = get_exec(args[0].as_int());
        auto dev_lists = list_to_vec(args[1], "pjrt-execute-spmd! per-device-buf-id-lists");
        if (dev_lists.size() != eb->num_devices) {
            throw LispError("pjrt-execute-spmd!: expected " + std::to_string(eb->num_devices) +
                            " device argument lists, got " + std::to_string(dev_lists.size()));
        }

        size_t ndev = eb->num_devices;
        size_t nargs = 0;
        std::vector<std::vector<PJRT_Buffer*>> in_bufs(ndev);
        for (size_t d = 0; d < ndev; ++d) {
            auto d_vals = list_to_vec(dev_lists[d], "pjrt-execute-spmd! device args");
            if (d == 0) nargs = d_vals.size();
            else if (d_vals.size() != nargs) {
                throw LispError("pjrt-execute-spmd!: all devices must receive the same number of arguments");
            }
            in_bufs[d].reserve(nargs);
            for (const Val& v : d_vals) {
                in_bufs[d].push_back(get_buffer(v.as_int())->buffer);
            }
        }

        std::vector<PJRT_Buffer* const*> arg_ptrs(ndev, nullptr);
        std::vector<std::vector<PJRT_Buffer*>> out_bufs(ndev, std::vector<PJRT_Buffer*>(eb->num_outputs, nullptr));
        std::vector<PJRT_Buffer**> out_ptrs(ndev, nullptr);
        std::vector<PJRT_Event*> done_evs(ndev, nullptr);
        for (size_t d = 0; d < ndev; ++d) {
            arg_ptrs[d] = in_bufs[d].empty() ? nullptr : in_bufs[d].data();
            out_ptrs[d] = out_bufs[d].empty() ? nullptr : out_bufs[d].data();
        }

        PJRT_ExecuteOptions eopts{};
        eopts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;

        PJRT_LoadedExecutable_Execute_Args exa{};
        exa.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
        exa.executable = eb->loaded_exec;
        exa.options = &eopts;
        exa.argument_lists = arg_ptrs.data();
        exa.num_devices = ndev;
        exa.num_args = nargs;
        exa.output_lists = out_ptrs.data();
        exa.device_complete_events = done_evs.data();
        exa.execute_device = nullptr;

        check_pjrt_error(eb->api, eb->api->PJRT_LoadedExecutable_Execute(&exa), "PJRT_LoadedExecutable_Execute (SPMD)");
        for (size_t d = 0; d < ndev; ++d) {
            if (done_evs[d]) {
                await_and_destroy_event(eb->api, done_evs[d], "PJRT_LoadedExecutable_Execute (SPMD) await");
            }
        }

        std::vector<Val> dev_outs;
        dev_outs.reserve(ndev);
        for (size_t d = 0; d < ndev; ++d) {
            std::vector<Val> one_dev;
            one_dev.reserve(eb->num_outputs);
            for (PJRT_Buffer* ob : out_bufs[d]) {
                one_dev.push_back(Val::make_int(register_buffer(eb->client_id, eb->api, ob)));
            }
            dev_outs.push_back(vec_to_list(one_dev));
        }
        return vec_to_list(dev_outs);
    });
}
