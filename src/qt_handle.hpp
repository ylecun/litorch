#pragma once

#include "litorch_ffi.hpp"

#include <QObject>
#include <QPointer>
#include <string>

namespace litorch_qt {

// Shared guarded handle around QObject* so GUI widgets (`liblitorch_qt.so`)
// and 3D OpenGL widgets (`liblitorch_gl3d.so`) interoperate seamlessly in layouts.
struct QtHandle {
    QPointer<QObject> obj;
    explicit QtHandle(QObject* p) : obj(p) {}
};

inline litorch::Val wrap_qobj(QObject* p, const char* tag) {
    auto* h = new QtHandle(p);
    return litorch::Val::adopt(new litorch::PointerObj(h, tag, [](void* raw) {
        delete static_cast<QtHandle*>(raw);
    }));
}

template <typename T>
inline T* unwrap_qobj(const litorch::Val& v, const char* ctx) {
    if (!v.is_pointer()) {
        throw litorch::LispError(std::string(ctx) + ": expected Qt handle pointer, got " + v.type_name());
    }
    auto* h = static_cast<QtHandle*>(v.as_pointer()->ptr());
    if (!h || h->obj.isNull()) {
        throw litorch::LispError(std::string(ctx) + ": Qt object has been destroyed or is null");
    }
    T* casted = qobject_cast<T*>(h->obj.data());
    if (!casted) {
        throw litorch::LispError(std::string(ctx) + ": Qt handle type mismatch");
    }
    return casted;
}

}  // namespace litorch_qt
