#include "value.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace litorch {

// ---------------- Interned Symbol Table ----------------

SymbolObj* intern_symbol(const std::string& name) {
    static std::unordered_map<std::string, Rc<SymbolObj>> table;
    auto it = table.find(name);
    if (it != table.end()) {
        return it->second.get();
    }
    auto sym = make_rc<SymbolObj>(name);
    SymbolObj* raw = sym.get();
    table.emplace(name, std::move(sym));
    return raw;
}

Val make_symbol(const std::string& name) {
    return Val::borrow(intern_symbol(name));
}

// ---------------- Val Cast Helpers ----------------

#define DEFINE_VAL_CAST(METHOD, KIND, TYPE) \
    TYPE* Val::METHOD() const { \
        if (kind_ != ValKind::KIND) { \
            throw LispError(std::string("type error: expected ") + #KIND + ", got " + type_name()); \
        } \
        return reinterpret_cast<TYPE*>(obj_); \
    }

DEFINE_VAL_CAST(as_symbol, Symbol, SymbolObj)
DEFINE_VAL_CAST(as_string, String, StringObj)
DEFINE_VAL_CAST(as_cons, Cons, ConsObj)
DEFINE_VAL_CAST(as_vector, Vector, VectorObj)
DEFINE_VAL_CAST(as_dict, Dict, DictObj)
DEFINE_VAL_CAST(as_env, Env, EnvObj)
DEFINE_VAL_CAST(as_macro, Macro, MacroObj)
DEFINE_VAL_CAST(as_builtin, Builtin, BuiltinObj)
DEFINE_VAL_CAST(as_tensor, Tensor, TensorObj)
DEFINE_VAL_CAST(as_optimizer, Optimizer, OptimizerObj)
DEFINE_VAL_CAST(as_pointer, Pointer, PointerObj)
DEFINE_VAL_CAST(as_ffi_lib, FFILib, FFILibObj)
DEFINE_VAL_CAST(as_ffi_func, FFIFunc, FFIFuncObj)
DEFINE_VAL_CAST(as_ffi_callback, FFICallback, FFICallbackObj)
DEFINE_VAL_CAST(as_class, Class, ClassObj)
DEFINE_VAL_CAST(as_instance, Instance, InstanceObj)
DEFINE_VAL_CAST(as_super, Super, SuperObj)
DEFINE_VAL_CAST(as_box, Box, BoxObj)
DEFINE_VAL_CAST(as_proto, Proto, ProtoObj)
DEFINE_VAL_CAST(as_vm_closure, VmClosure, VmClosureObj)

#undef DEFINE_VAL_CAST

std::string Val::type_name() const {
    switch (kind_) {
        case ValKind::Nil: return "null";
        case ValKind::Void: return "void";
        case ValKind::Bool: return "boolean";
        case ValKind::Int: return "integer";
        case ValKind::Float: return "float";
        case ValKind::Char: return "char";
        default:
            return obj_ ? obj_->type_name() : "null";
    }
}

static std::string format_float(double d) {
    if (std::isnan(d)) return "+nan.0";
    if (std::isinf(d)) return d > 0 ? "+inf.0" : "-inf.0";
    std::ostringstream oss;
    oss << std::setprecision(15) << d;
    std::string s = oss.str();
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

std::string Val::to_repr() const {
    switch (kind_) {
        case ValKind::Nil: return "()";
        case ValKind::Void: return "#<void>";
        case ValKind::Bool: return b_ ? "#t" : "#f";
        case ValKind::Int: return std::to_string(i_);
        case ValKind::Float: return format_float(f_);
        case ValKind::Char: {
            if (c_ == '\n') return "#\\newline";
            if (c_ == ' ') return "#\\space";
            if (c_ == '\t') return "#\\tab";
            return std::string("#\\") + c_;
        }
        default:
            return obj_ ? obj_->to_repr() : "()";
    }
}

std::string Val::to_display() const {
    switch (kind_) {
        case ValKind::Char: return std::string(1, c_);
        case ValKind::Nil:
        case ValKind::Void:
        case ValKind::Bool:
        case ValKind::Int:
        case ValKind::Float:
            return to_repr();
        default:
            return obj_ ? obj_->to_display() : "()";
    }
}

bool Val::eq(const Val& other) const {
    if (kind_ != other.kind_) return false;
    switch (kind_) {
        case ValKind::Nil:
        case ValKind::Void:
            return true;
        case ValKind::Bool: return b_ == other.b_;
        case ValKind::Int: return i_ == other.i_;
        case ValKind::Float: return f_ == other.f_;
        case ValKind::Char: return c_ == other.c_;
        default:
            return obj_ == other.obj_;
    }
}

bool Val::eqv(const Val& other) const {
    return eq(other);
}

bool Val::equal(const Val& other) const {
    if (eq(other)) return true;
    if (kind_ != other.kind_) return false;
    if (is_heap() && obj_ && other.obj_) {
        return obj_->equal_to(other.obj_);
    }
    return false;
}

// ---------------- HeapObject Formatting & Equality ----------------

std::string StringObj::to_repr() const {
    std::string out = "\"";
    for (char c : value_) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            default: out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

bool StringObj::equal_to(const HeapObject* other) const {
    if (other->kind() != ValKind::String) return false;
    return value_ == static_cast<const StringObj*>(other)->value_;
}

static std::string cons_format(const ConsObj* head, bool display) {
    std::string out = "(";
    std::unordered_set<const ConsObj*> seen;
    const ConsObj* cur = head;
    bool first = true;
    while (cur) {
        if (!first) out += " ";
        first = false;
        if (seen.count(cur)) {
            out += "...";
            break;
        }
        seen.insert(cur);
        out += display ? cur->car().to_display() : cur->car().to_repr();
        const Val& next = cur->cdr();
        if (next.is_nil()) {
            break;
        } else if (next.is_cons()) {
            cur = next.as_cons();
        } else {
            out += " . ";
            out += display ? next.to_display() : next.to_repr();
            break;
        }
    }
    out += ")";
    return out;
}

std::string ConsObj::to_repr() const {
    return cons_format(this, false);
}

std::string ConsObj::to_display() const {
    return cons_format(this, true);
}

bool ConsObj::equal_to(const HeapObject* other) const {
    if (other->kind() != ValKind::Cons) return false;
    const ConsObj* a = this;
    const ConsObj* b = static_cast<const ConsObj*>(other);
    std::unordered_set<const ConsObj*> seen;
    while (a && b) {
        if (a == b) return true;
        if (seen.count(a)) return true;
        seen.insert(a);
        if (!a->car_.equal(b->car_)) return false;
        if (a->cdr_.is_cons() && b->cdr_.is_cons()) {
            a = a->cdr_.as_cons();
            b = b->cdr_.as_cons();
        } else {
            return a->cdr_.equal(b->cdr_);
        }
    }
    return false;
}

std::string VectorObj::to_repr() const {
    std::string out = "#(";
    for (size_t i = 0; i < elems_.size(); ++i) {
        if (i > 0) out += " ";
        out += elems_[i].to_repr();
    }
    out += ")";
    return out;
}

bool VectorObj::equal_to(const HeapObject* other) const {
    if (other->kind() != ValKind::Vector) return false;
    const auto& o = static_cast<const VectorObj*>(other)->elems_;
    if (elems_.size() != o.size()) return false;
    for (size_t i = 0; i < elems_.size(); ++i) {
        if (!elems_[i].equal(o[i])) return false;
    }
    return true;
}

size_t ValKeyHash::operator()(const Val& v) const noexcept {
    size_t h_kind = static_cast<size_t>(v.kind()) * 0x9e3779b97f4a7c15ULL;
    size_t h_val = 0;
    switch (v.kind()) {
        case ValKind::Nil:
        case ValKind::Void:
            h_val = 0;
            break;
        case ValKind::Bool:
            h_val = v.as_bool() ? 1 : 0;
            break;
        case ValKind::Int:
            h_val = std::hash<int64_t>{}(v.as_int());
            break;
        case ValKind::Float: {
            double d = v.as_float();
            if (d == 0.0) d = 0.0;  // normalize -0.0
            h_val = std::hash<double>{}(d);
            break;
        }
        case ValKind::Char:
            h_val = static_cast<size_t>(static_cast<unsigned char>(v.as_char()));
            break;
        case ValKind::String:
            h_val = std::hash<std::string>{}(v.as_string()->value());
            break;
        default:
            // Interned symbols and other heap objects hash by pointer identity.
            h_val = std::hash<const void*>{}(v.as_heap());
            break;
    }
    return h_kind ^ (h_val + 0x9e3779b97f4a7c15ULL + (h_kind << 6) + (h_kind >> 2));
}

bool ValKeyEq::operator()(const Val& a, const Val& b) const noexcept {
    if (a.kind() != b.kind()) return false;
    switch (a.kind()) {
        case ValKind::Nil:
        case ValKind::Void:
            return true;
        case ValKind::Bool:
            return a.as_bool() == b.as_bool();
        case ValKind::Int:
            return a.as_int() == b.as_int();
        case ValKind::Float: {
            double da = a.as_float(), db = b.as_float();
            if (std::isnan(da) && std::isnan(db)) return true;
            return da == db;
        }
        case ValKind::Char:
            return a.as_char() == b.as_char();
        case ValKind::String:
            return a.as_string()->value() == b.as_string()->value();
        default:
            return a.as_heap() == b.as_heap();
    }
}

std::string DictObj::to_repr() const {
    std::string out = "#dict(";
    bool first = true;
    for (const auto& kv : map_) {
        if (!first) out += " ";
        first = false;
        out += "(" + kv.first.to_repr() + " . " + kv.second.to_repr() + ")";
    }
    out += ")";
    return out;
}

bool DictObj::equal_to(const HeapObject* other) const {
    if (other->kind() != ValKind::Dict) return false;
    const auto& o = static_cast<const DictObj*>(other)->map_;
    if (map_.size() != o.size()) return false;
    for (const auto& kv : map_) {
        auto it = o.find(kv.first);
        if (it == o.end() || !kv.second.equal(it->second)) return false;
    }
    return true;
}

std::string PointerObj::to_repr() const {
    std::ostringstream oss;
    oss << "#<pointer:" << tag_ << " " << ptr_ << ">";
    return oss.str();
}

bool PointerObj::equal_to(const HeapObject* other) const {
    if (other->kind() != ValKind::Pointer) return false;
    return ptr_ == static_cast<const PointerObj*>(other)->ptr_;
}

// ---------------- EnvObj ----------------

static bool is_tracked_prim(SymbolObj* sym) {
    static SymbolObj* s_add = intern_symbol("+");
    static SymbolObj* s_sub = intern_symbol("-");
    static SymbolObj* s_mul = intern_symbol("*");
    static SymbolObj* s_div = intern_symbol("/");
    static SymbolObj* s_lt = intern_symbol("<");
    static SymbolObj* s_le = intern_symbol("<=");
    static SymbolObj* s_gt = intern_symbol(">");
    static SymbolObj* s_ge = intern_symbol(">=");
    static SymbolObj* s_eq = intern_symbol("=");
    static SymbolObj* s_not = intern_symbol("not");
    static SymbolObj* s_zero = intern_symbol("zero?");
    static SymbolObj* s_null = intern_symbol("null?");
    static SymbolObj* s_cons = intern_symbol("cons");
    static SymbolObj* s_car = intern_symbol("car");
    static SymbolObj* s_cdr = intern_symbol("cdr");
    static SymbolObj* s_eqp = intern_symbol("eq?");
    return sym == s_add || sym == s_sub || sym == s_mul || sym == s_div ||
           sym == s_lt || sym == s_le || sym == s_gt || sym == s_ge || sym == s_eq ||
           sym == s_not || sym == s_zero || sym == s_null ||
           sym == s_cons || sym == s_car || sym == s_cdr || sym == s_eqp;
}

uint64_t EnvObj::g_shape_epoch_ = 1;

EnvObj::EnvObj(Rc<EnvObj> parent, Rc<InstanceObj> bound_self)
    : HeapObject(ValKind::Env),
      parent_(std::move(parent)),
      bound_self_(std::move(bound_self)) {}

EnvObj::~EnvObj() {
    if (observed_by_cache_) {
        bump_global_shape_epoch();
    }
}

bool EnvObj::is_reserved_syntax_keyword(SymbolObj* sym) {
    static const std::unordered_set<SymbolObj*> kReserved = {
        intern_symbol("quote"),
        intern_symbol("quasiquote"),
        intern_symbol("unquote"),
        intern_symbol("unquote-splicing"),
        intern_symbol("if"),
        intern_symbol("begin"),
        intern_symbol("define"),
        intern_symbol("set!"),
        intern_symbol("setq"),
        intern_symbol("lambda"),
        intern_symbol("λ"),
        intern_symbol("let"),
        intern_symbol("let*"),
        intern_symbol("letrec"),
        intern_symbol("letrec*"),
        intern_symbol("cond"),
        intern_symbol("else"),
        intern_symbol("=>"),
        intern_symbol("case"),
        intern_symbol("and"),
        intern_symbol("or"),
        intern_symbol("when"),
        intern_symbol("unless"),
        intern_symbol("do"),
        intern_symbol("define-macro"),
        intern_symbol("define-class"),
        intern_symbol("define-method"),
        intern_symbol("fields"),
        intern_symbol("constructor"),
        intern_symbol("method"),
        intern_symbol("self"),
        intern_symbol("super"),
        intern_symbol("try"),
        intern_symbol("catch"),
    };
    return kReserved.count(sym) > 0;
}

void EnvObj::protect(SymbolObj* sym) {
    if (sym) protected_.insert(sym);
}

void EnvObj::protect(const std::string& name) {
    protect(intern_symbol(name));
}

void EnvObj::unprotect(SymbolObj* sym) {
    if (!sym) return;
    if (is_reserved_syntax_keyword(sym)) {
        throw LispError("cannot unprotect core syntax keyword '" + sym->name() + "'");
    }
    protected_.erase(sym);
}

void EnvObj::unprotect(const std::string& name) {
    unprotect(intern_symbol(name));
}

bool EnvObj::is_protected_local(SymbolObj* sym) const {
    return protected_.count(sym) > 0;
}

bool EnvObj::is_protected(SymbolObj* sym) const {
    if (is_reserved_syntax_keyword(sym)) return true;
    const EnvObj* cur = this;
    while (cur) {
        if (cur->protected_.count(sym) > 0) return true;
        if (cur->bindings_.count(sym) > 0) return false;
        cur = cur->parent_.get();
    }
    return false;
}

static bool is_earmuff_dynamic_var(const std::string& name) {
    return name.size() >= 3 && name.front() == '*' && name.back() == '*';
}

static bool is_internal_private_var(const std::string& name) {
    return name.size() >= 2 && name.front() == '%';
}

void EnvObj::protect_all_core_bindings() {
    // Protect all hardwired special-form / OOP syntax keywords
    static const char* const kSyntaxNames[] = {
        "quote", "quasiquote", "unquote", "unquote-splicing",
        "if", "begin", "define", "set!", "setq", "lambda", "λ",
        "let", "let*", "letrec", "letrec*", "cond", "else", "=>",
        "case", "and", "or", "when", "unless", "do",
        "define-macro", "define-class", "define-method",
        "fields", "field", "constructor", "method", "self", "super",
        "try", "catch", "doc", "help",
    };
    for (const char* kw : kSyntaxNames) {
        protected_.insert(intern_symbol(kw));
    }
    // Protect all core global bindings registered at startup (except mutable
    // *earmuff* dynamic vars and private %internal runtime state)
    for (const auto& kv : bindings_) {
        const std::string& nm = kv.first->name();
        if (!is_earmuff_dynamic_var(nm) && !is_internal_private_var(nm)) {
            protected_.insert(kv.first);
        }
    }
}

void EnvObj::define_force(SymbolObj* sym, Val val) {
    if (track_prims_ && is_tracked_prim(sym)) {
        ++prim_epoch_;
    }
    auto it = bindings_.find(sym);
    if (it != bindings_.end()) {
        it->second = std::move(val);
    } else {
        bindings_.emplace(sym, std::move(val));
        if (observed_by_cache_) {
            bump_global_shape_epoch();
        }
    }
}

void EnvObj::define_force(const std::string& name, Val val) {
    define_force(intern_symbol(name), std::move(val));
}

void EnvObj::define(SymbolObj* sym, Val val) {
    if (protected_.count(sym) > 0) {
        if (is_reserved_syntax_keyword(sym)) {
            throw LispError("cannot redefine core syntax keyword '" + sym->name() + "'");
        }
        throw LispError("cannot redefine protected symbol '" + sym->name() +
                        "' (use (unprotect! '" + sym->name() + ") to override)");
    }
    define_force(sym, std::move(val));
}

void EnvObj::define(const std::string& name, Val val) {
    define(intern_symbol(name), std::move(val));
}

Val* EnvObj::find_local_slot(SymbolObj* sym) {
    auto it = bindings_.find(sym);
    return (it != bindings_.end()) ? &it->second : nullptr;
}

bool EnvObj::lookup(SymbolObj* sym, Val& out) const {
    const EnvObj* cur = this;
    while (cur) {
        auto it = cur->bindings_.find(sym);
        if (it != cur->bindings_.end()) {
            out = it->second;
            return true;
        }
        if (cur->bound_self_ && cur->bound_self_->has_field(sym)) {
            out = cur->bound_self_->get_field(sym);
            return true;
        }
        cur = cur->parent_.get();
    }
    return false;
}

Val EnvObj::get(SymbolObj* sym) const {
    Val out;
    if (!lookup(sym, out)) {
        throw LispError("unbound variable: " + sym->name());
    }
    return out;
}

void EnvObj::set(SymbolObj* sym, Val val) {
    EnvObj* cur = this;
    while (cur) {
        auto it = cur->bindings_.find(sym);
        if (it != cur->bindings_.end()) {
            if (cur->protected_.count(sym) > 0) {
                throw LispError("cannot mutate protected symbol '" + sym->name() +
                                "' (use (unprotect! '" + sym->name() + ") to override)");
            }
            if (cur->track_prims_ && is_tracked_prim(sym)) {
                ++cur->prim_epoch_;
            }
            it->second = std::move(val);
            return;
        }
        if (cur->bound_self_ && cur->bound_self_->has_field(sym)) {
            cur->bound_self_->set_field(sym, std::move(val));
            return;
        }
        if (!cur->parent_ && (is_reserved_syntax_keyword(sym) || cur->protected_.count(sym) > 0)) {
            throw LispError("cannot mutate protected core syntax keyword '" + sym->name() + "'");
        }
        cur = cur->parent_.get();
    }
    throw LispError("set!/setq: unbound variable or field: " + sym->name());
}

void EnvObj::trace_children(const std::function<void(RcObject*)>& fn) const {
    if (parent_) fn(parent_.get());
    if (bound_self_) fn(bound_self_.get());
    for (const auto& kv : bindings_) {
        if (kv.second.is_heap()) fn(kv.second.as_heap());
    }
}

void EnvObj::clear_children() {
    if (observed_by_cache_) {
        bump_global_shape_epoch();
    }
    bindings_.clear();
    bound_self_.reset();
    parent_.reset();
}

// ---------------- ClassObj & InstanceObj ----------------

uint64_t ClassObj::next_layout_id() {
    static uint64_t seq = 1;
    return seq++;
}

void ClassObj::rebuild_layout() const {
    std::vector<const ClassObj*> chain;
    for (const ClassObj* c = this; c != nullptr; c = c->parent_.get()) {
        chain.push_back(c);
    }
    resolved_fields_.clear();
    field_index_.clear();
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        for (const auto& f : (*it)->fields_) {
            auto found = field_index_.find(f.name);
            if (found != field_index_.end()) {
                resolved_fields_[found->second].default_thunk = f.default_thunk;
            } else {
                field_index_[f.name] = static_cast<uint32_t>(resolved_fields_.size());
                resolved_fields_.push_back(f);
            }
        }
    }
    layout_dirty_ = false;
}

void ClassObj::add_field(SymbolObj* sym, Val default_thunk) {
    for (auto& f : fields_) {
        if (f.name == sym) {
            f.default_thunk = std::move(default_thunk);
            layout_dirty_ = true;
            layout_id_ = next_layout_id();
            return;
        }
    }
    fields_.push_back(FieldSpec{sym, std::move(default_thunk)});
    layout_dirty_ = true;
    layout_id_ = next_layout_id();
}

void ClassObj::add_method(SymbolObj* sym, Val proc, bool inject_super) {
    methods_[sym] = MethodEntry{std::move(proc), inject_super};
}

std::vector<FieldSpec> ClassObj::all_fields() const {
    return resolved_fields();
}

std::vector<SymbolObj*> ClassObj::all_method_names() const {
    std::vector<SymbolObj*> result;
    std::unordered_set<SymbolObj*> seen;
    for (const ClassObj* c = this; c != nullptr; c = c->parent_.get()) {
        for (const auto& kv : c->methods_) {
            if (seen.insert(kv.first).second) {
                result.push_back(kv.first);
            }
        }
    }
    return result;
}

const MethodEntry* ClassObj::lookup_method(SymbolObj* sym, ClassObj** out_owner) const {
    for (const ClassObj* c = this; c != nullptr; c = c->parent_.get()) {
        auto it = c->methods_.find(sym);
        if (it != c->methods_.end()) {
            if (out_owner) *out_owner = const_cast<ClassObj*>(c);
            return &it->second;
        }
    }
    return nullptr;
}

bool ClassObj::is_subclass_of(const ClassObj* ancestor) const {
    if (!ancestor) return false;
    for (const ClassObj* c = this; c != nullptr; c = c->parent_.get()) {
        if (c == ancestor) return true;
    }
    return false;
}

Val InstanceObj::get_field(SymbolObj* sym) const {
    if (cls_) {
        int32_t slot = cls_->find_field_slot(sym);
        if (slot >= 0) {
            return slot_get(static_cast<uint32_t>(slot));
        }
    }
    if (extra_fields_) {
        auto it = extra_fields_->find(sym);
        if (it != extra_fields_->end()) return it->second;
    }
    throw LispError("instance of " + (cls_ ? cls_->name() : "<unknown>") +
                    " has no field '" + sym->name() + "'");
}

void InstanceObj::set_field(SymbolObj* sym, Val val) {
    if (cls_) {
        int32_t slot = cls_->find_field_slot(sym);
        if (slot >= 0) {
            slot_set(static_cast<uint32_t>(slot), std::move(val));
            return;
        }
    }
    if (!extra_fields_) {
        extra_fields_ = std::make_unique<std::unordered_map<SymbolObj*, Val>>();
    }
    (*extra_fields_)[sym] = std::move(val);
}

std::string InstanceObj::to_repr() const {
    static thread_local std::unordered_set<const InstanceObj*> printing;
    if (printing.count(this)) {
        return "#<" + (cls_ ? cls_->name() : "instance") + " ...>";
    }
    printing.insert(this);
    struct Guard {
        const InstanceObj* p;
        ~Guard() { printing.erase(p); }
    } guard{this};

    std::string out = "#<" + (cls_ ? cls_->name() : "instance");
    for_each_field([&](SymbolObj* name, const Val& val) {
        out += " " + name->name() + "=" + val.to_repr();
    });
    out += ">";
    return out;
}

bool InstanceObj::equal_to(const HeapObject* other) const {
    if (other->kind() != ValKind::Instance) return false;
    const auto* o = static_cast<const InstanceObj*>(other);
    if (this == o) return true;
    if (cls_.get() != o->cls_.get()) return false;
    if (field_count() != o->field_count()) return false;
    static thread_local std::unordered_set<const InstanceObj*> comparing;
    if (comparing.count(this)) return true;
    comparing.insert(this);
    struct Guard {
        const InstanceObj* p;
        ~Guard() { comparing.erase(p); }
    } guard{this};
    size_t n = std::min(slots_.size(), o->slots_.size());
    for (size_t i = 0; i < n; ++i) {
        if (!slots_[i].equal(o->slots_[i])) return false;
    }
    if (slots_.size() != o->slots_.size()) return false;
    if (extra_fields_ || o->extra_fields_) {
        size_t ea = extra_fields_ ? extra_fields_->size() : 0;
        size_t eb = o->extra_fields_ ? o->extra_fields_->size() : 0;
        if (ea != eb) return false;
        if (extra_fields_) {
            for (const auto& kv : *extra_fields_) {
                auto it = o->extra_fields_->find(kv.first);
                if (it == o->extra_fields_->end() || !kv.second.equal(it->second)) return false;
            }
        }
    }
    return true;
}

// ---------------- Runtime ABI Fingerprint & Extension Guard ----------------

const LitorchAbiInfo& host_abi_info() {
    static const LitorchAbiInfo kHost = make_current_abi_info(kCurrentTorchBackend, kCurrentTorchPrefix);
    return kHost;
}

std::string litorch_abi_fingerprint_str() {
    const auto& h = host_abi_info();
    auto fnv_mix = [](uint64_t hash, const void* data, size_t len) -> uint64_t {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            hash ^= p[i];
            hash *= 1099511628211ULL;
        }
        return hash;
    };
    uint64_t hash = 14695981039346656037ULL;
    uint32_t nums[] = {
        h.abi_version, h.val_size, h.cons_size, h.dict_size, h.instance_size,
        h.valkind_builtin, h.valkind_tensor, h.valkind_vm_closure, h.cxx11_abi
    };
    hash = fnv_mix(hash, nums, sizeof(nums));
    if (h.torch_backend) hash = fnv_mix(hash, h.torch_backend, std::strlen(h.torch_backend));
    if (h.torch_prefix)  hash = fnv_mix(hash, h.torch_prefix,  std::strlen(h.torch_prefix));
    char buf[64];
    std::snprintf(buf, sizeof(buf), "v%u-%s-%016llx",
                  h.abi_version,
                  h.torch_backend ? h.torch_backend : "cpu",
                  static_cast<unsigned long long>(hash));
    return std::string(buf);
}

void validate_extension_abi(const LitorchAbiInfo* ext, const std::string& path) {
    if (!ext) return;
    const auto& h = host_abi_info();
    auto fail = [&](const std::string& reason) {
        throw LispError("ABI mismatch loading '" + path + "': " + reason +
                        ". Rebuild the extension with matching LiTorch headers and USE_XPU/USE_CUDA flags.");
    };
    if (ext->abi_version != h.abi_version) {
        fail("extension ABI v" + std::to_string(ext->abi_version) +
             " != host ABI v" + std::to_string(h.abi_version));
    }
    if (ext->val_size != h.val_size || ext->cons_size != h.cons_size ||
        ext->dict_size != h.dict_size || ext->instance_size != h.instance_size) {
        fail("core object layout sizes differ (Val=" + std::to_string(ext->val_size) + "/" + std::to_string(h.val_size) +
             ", Cons=" + std::to_string(ext->cons_size) + "/" + std::to_string(h.cons_size) +
             ", Dict=" + std::to_string(ext->dict_size) + "/" + std::to_string(h.dict_size) +
             ", Instance=" + std::to_string(ext->instance_size) + "/" + std::to_string(h.instance_size) + ")");
    }
    if (ext->valkind_builtin != h.valkind_builtin ||
        ext->valkind_tensor != h.valkind_tensor ||
        ext->valkind_vm_closure != h.valkind_vm_closure) {
        fail("ValKind enum discriminants differ");
    }
    if (ext->cxx11_abi != h.cxx11_abi) {
        fail("_GLIBCXX_USE_CXX11_ABI=" + std::to_string(ext->cxx11_abi) +
             " != host " + std::to_string(h.cxx11_abi));
    }
    std::string ext_be = ext->torch_backend ? ext->torch_backend : "core";
    if (ext_be != "core") {
        std::string host_be = h.torch_backend ? h.torch_backend : "cpu";
        std::string ext_pfx = ext->torch_prefix ? ext->torch_prefix : "";
        std::string host_pfx = h.torch_prefix ? h.torch_prefix : "";
        if (ext_be != host_be) {
            fail("extension was built for torch backend '" + ext_be +
                 "' while host litorch expects '" + host_be + "'");
        }
        if (!ext_pfx.empty() && !host_pfx.empty() && ext_pfx != host_pfx) {
            fail("extension was built against TORCH_PREFIX='" + ext_pfx +
                 "' while host litorch expects '" + host_pfx + "'");
        }
    }
}

// ---------------- List Utilities ----------------

std::vector<Val> list_to_vec(const Val& list, const char* context) {
    std::vector<Val> result;
    Val cur = list;
    while (cur.is_cons()) {
        ConsObj* c = cur.as_cons();
        result.push_back(c->car());
        cur = c->cdr();
    }
    if (!cur.is_nil()) {
        throw LispError(std::string(context) + ": expected proper list");
    }
    return result;
}

Val vec_to_list(const std::vector<Val>& vec) {
    Val res = Val::nil();
    for (auto it = vec.rbegin(); it != vec.rend(); ++it) {
        res = make_cons(*it, std::move(res));
    }
    return res;
}

bool is_proper_list(const Val& v) {
    Val slow = v;
    Val fast = v;
    while (fast.is_cons()) {
        fast = fast.as_cons()->cdr();
        if (!fast.is_cons()) break;
        fast = fast.as_cons()->cdr();
        slow = slow.as_cons()->cdr();
        if (slow.eq(fast)) return false;  // circular list
    }
    return fast.is_nil();
}

size_t list_length(const Val& v) {
    size_t n = 0;
    Val cur = v;
    while (cur.is_cons()) {
        ++n;
        cur = cur.as_cons()->cdr();
    }
    if (!cur.is_nil()) {
        throw LispError("length: expected proper list");
    }
    return n;
}

// ---------------- Signatures & Online Documentation Registry ----------------

static std::string build_sig(const std::string& name,
                             const std::vector<SymbolObj*>& params,
                             SymbolObj* rest_param,
                             size_t skip_params) {
    std::string out = "(";
    out += name.empty() ? "lambda" : name;
    for (size_t i = skip_params; i < params.size(); ++i) {
        out += " " + params[i]->name();
    }
    if (rest_param) {
        out += " . " + rest_param->name();
    }
    out += ")";
    return out;
}

std::string MacroObj::format_signature() const {
    return build_sig(name_, params_, rest_param_, 0);
}

namespace {

std::unordered_map<SymbolObj*, std::string>& doc_table() {
    static std::unordered_map<SymbolObj*, std::string> tbl;
    return tbl;
}

std::unordered_map<SymbolObj*, std::string>& doc_source_table() {
    static std::unordered_map<SymbolObj*, std::string> tbl;
    return tbl;
}

std::string& active_source_file() {
    static std::string src;
    return src;
}

}  // namespace

void set_symbol_doc(SymbolObj* sym, std::string doc, std::string source_file) {
    doc_table()[sym] = std::move(doc);
    if (!source_file.empty()) {
        doc_source_table()[sym] = std::move(source_file);
    } else if (!current_source_file().empty() && doc_source_table().find(sym) == doc_source_table().end()) {
        doc_source_table()[sym] = current_source_file();
    }
}

std::string get_symbol_doc(SymbolObj* sym) {
    auto it = doc_table().find(sym);
    return (it != doc_table().end()) ? it->second : "";
}

std::string get_symbol_doc_source(SymbolObj* sym) {
    auto it = doc_source_table().find(sym);
    return (it != doc_source_table().end()) ? it->second : "";
}

const std::unordered_map<SymbolObj*, std::string>& all_symbol_docs() {
    return doc_table();
}

std::string vm_closure_get_doc(VmClosureObj* cl);

std::string get_object_doc(const Val& v) {
    if (v.is_vm_closure()) return vm_closure_get_doc(v.as_vm_closure());
    if (v.is_macro()) return v.as_macro()->doc();
    if (v.is_builtin()) return v.as_builtin()->doc();
    if (v.is_class()) return v.as_class()->doc();
    if (v.is_instance()) return v.as_instance()->cls()->doc();
    return "";
}

const std::string& current_source_file() {
    return active_source_file();
}

ScopedSourceFile::ScopedSourceFile(std::string filename) : prev_(active_source_file()) {
    active_source_file() = std::move(filename);
}

ScopedSourceFile::~ScopedSourceFile() {
    active_source_file() = std::move(prev_);
}

}  // namespace litorch
