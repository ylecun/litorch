;; ============================================================================
;; packages/triton/metal.scm — Native S-Expr & Fused SSA -> Apple Metal (MSL)
;; ============================================================================
;;
;; Compiles LiTorch homoiconic Triton S-expression kernels (`define-triton`) and
;; fused forward+backward autograd tapes (`define-triton-fused`, `triton-map`,
;; `triton-fuse`) directly into Apple Metal Shading Language (MSL C++14) shaders
;; with ZERO Python dependency.
;;
;; Execution model on Apple Silicon GPUs (M1/M2/M3/M4/M5):
;;   - Each Triton program instance (`tl-program-id 0/1/2`) maps to 1 Metal
;;     threadgroup (`[[threadgroup_position_in_grid]]`) of `LT_TG` threads
;;     (power-of-two `<= 256`, matching Apple Silicon's 32-wide SIMD groups).
;;   - 1D block vectors `[BLOCK]` map to register-striped `LtVec<T, N>` across
;;     the `LT_TG` threads (zero shared memory for elementwise/broadcast ops!).
;;   - Block reductions (`tl-sum`, `tl-max`, `tl-min`) use hardware `simd_sum` /
;;     `simd_max` / `simd_min` intrinsics + a race-free 2-barrier 8-word
;;     threadgroup tree reduction.
;;   - 2D tiles `[BLOCK_R, BLOCK_C]` (`[:, None]` x `[None, :]`) stage column
;;     broadcasts through fast threadgroup SRAM and reduce `axis=0` in registers.
;;   - Supports `float32`, `float16` (`half`), `bfloat16` (IEEE round-to-nearest-even),
;;     `int32`, `int64` (`long`), `int16`, `int8`, `uint8`, `bool`, and atomic f32 add.

(define (%msl-float-str s)
  ;; Ensure string `s` is a valid MSL `float` literal ending in `f` (never `double`).
  (let* ((n (string-length s))
         (has-dot-or-exp
           (let lp ((i 0))
             (cond ((>= i n) #f)
                   ((let ((c (string-ref s i)))
                      (or (eq? c #\.) (eq? c #\e) (eq? c #\E))) #t)
                   (else (lp (+ i 1)))))))
    (if has-dot-or-exp
        (string-append s "f")
        (string-append s ".0f"))))

(define (%msl-num-lit x)
  (if (integer? x)
      (number->string x)
      (let ((s (number->string x)))
        (cond ((or (string=? s "inf") (string=? s "+inf") (string=? s "+inf.0")) "INFINITY")
              ((or (string=? s "-inf") (string=? s "-inf.0")) "(-INFINITY)")
              ((or (string=? s "nan") (string=? s "+nan.0") (string=? s "-nan.0")) "NAN")
              (else (%msl-float-str s))))))

(define (%msl-choose-tg-size ce-alist num-warps)
  ;; Choose power-of-two threadgroup size `LT_TG` in [1, 256].
  ;; If `BLOCK_C` is present (2D tile kernel), align `LT_TG` with `min(BLOCK_C, 256)`;
  ;; else if `BLOCK` is present, align with `min(BLOCK, clamp(num_warps*32, 32, 256))`.
  (let* ((blk-c (let ((p (assoc "BLOCK_C" ce-alist))) (and p (integer? (cdr p)) (cdr p))))
         (blk-1 (let ((p (assoc "BLOCK" ce-alist)))   (and p (integer? (cdr p)) (cdr p))))
         (target-blk (or blk-c blk-1 256))
         (warp-threads (max 32 (min 256 (* (max 1 num-warps) 32))))
         (raw (if blk-c
                  (min 256 (max 1 blk-c))
                  (min target-blk warp-threads))))
    ;; Largest power of 2 <= raw (at least 1)
    (let lp ((p 1))
      (if (<= (* p 2) raw) (lp (* p 2)) p))))

(define (%msl-storage-type ty-str)
  (cond
    ((string=? ty-str "*fp32") "float")
    ((string=? ty-str "*fp16") "half")
    ((string=? ty-str "*bf16") "lt_bf16")
    ((string=? ty-str "*i32")  "int")
    ((string=? ty-str "*i64")  "long")
    ((string=? ty-str "*i16")  "short")
    ((string=? ty-str "*i8")   "char")
    ((string=? ty-str "*u8")   "uchar")
    ((string=? ty-str "*i1")   "bool")
    ;; Fallback if a `fp64` tensor ever reaches MPS (MPS tensors are max 32-bit float)
    ((string=? ty-str "*fp64") "float")
    (else (error "triton(mps): unsupported pointer signature type" ty-str))))

(define (%msl-scalar-type ty-str)
  (cond
    ((or (string=? ty-str "i32") (string=? ty-str "int32"))  "int")
    ((or (string=? ty-str "u32") (string=? ty-str "uint32")) "uint")
    ((or (string=? ty-str "i64") (string=? ty-str "int64"))  "long")
    ((or (string=? ty-str "u64") (string=? ty-str "uint64")) "ulong")
    ((string=? ty-str "i16") "short")
    ((string=? ty-str "u16") "ushort")
    ((string=? ty-str "i8")  "char")
    ((string=? ty-str "u8")  "uchar")
    ((string=? ty-str "i1")  "int")
    ((or (string=? ty-str "fp32") (string=? ty-str "f32") (string=? ty-str "float")) "float")
    ((or (string=? ty-str "fp16") (string=? ty-str "bf16")) "float")
    ((or (string=? ty-str "fp64") (string=? ty-str "f64"))  "float")
    (else (error "triton(mps): unsupported scalar signature type" ty-str))))

(define (%msl-arg-kind-str ty-str)
  (if (and (> (string-length ty-str) 0) (eq? (string-ref ty-str 0) #\*))
      "ptr"
      ty-str))

(define (%msl-constexpr-cpp-line kv)
  (let ((k (car kv))
        (v (cdr kv)))
    (cond
      ((boolean? v) (format "constant constexpr bool ~a = ~a;" k (if v "true" "false")))
      ((integer? v) (format "constant constexpr int ~a = ~a;" k v))
      ((number? v)  (format "constant constexpr float ~a = ~a;" k (%msl-num-lit v)))
      (else         (format "constant constexpr int ~a = ~a;" k v)))))

;; ==================== Reusable C++14 Metal Block-Tile Runtime Header ====================

(define (%triton-msl-preamble tg-size)
  (string-append
    "#include <metal_stdlib>\n"
    "#include <metal_atomic>\n"
    "using namespace metal;\n\n"
    (format "constant constexpr int LT_TG = ~a;\n\n" tg-size)
    "struct lt_bf16 { ushort bits; };\n\n"
    "inline float lt_from_storage(float x)   { return x; }\n"
    "inline float lt_from_storage(half x)    { return float(x); }\n"
    "inline float lt_from_storage(lt_bf16 b) { return as_type<float>(uint(b.bits) << 16); }\n"
    "inline int   lt_from_storage(int x)     { return x; }\n"
    "inline long  lt_from_storage(long x)    { return x; }\n"
    "inline int   lt_from_storage(short x)   { return int(x); }\n"
    "inline int   lt_from_storage(char x)    { return int(x); }\n"
    "inline int   lt_from_storage(uchar x)   { return int(x); }\n"
    "inline bool  lt_from_storage(bool x)    { return x; }\n\n"
    "template <typename S> struct lt_loaded_type { using type = decltype(lt_from_storage(S())); };\n\n"
    "inline float   lt_pack_storage(float v, device float*)   { return v; }\n"
    "inline half    lt_pack_storage(float v, device half*)    { return half(v); }\n"
    "inline lt_bf16 lt_pack_storage(float v, device lt_bf16*) {\n"
    "  uint u = as_type<uint>(v);\n"
    "  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return lt_bf16{0x7FC0u};\n"
    "  u += 0x7FFFu + ((u >> 16) & 1u);\n"
    "  return lt_bf16{ushort(u >> 16)};\n"
    "}\n"
    "template <typename S, typename V>\n"
    "inline S lt_pack_storage(V v, device S*) { return static_cast<S>(v); }\n"
    "inline lt_bf16 lt_pack_storage(int v, device lt_bf16* tag) { return lt_pack_storage(float(v), tag); }\n\n"
    "template <typename P> struct lt_ptr_elem { using type = float; };\n"
    "template <typename T> struct lt_ptr_elem<device T*> { using type = T; };\n\n"
    "// Overflow-safe math helpers\n"
    "inline float lt_tanh(float x) {\n"
    "  float e = exp(-2.0f * fabs(x));\n"
    "  float t = (1.0f - e) / (1.0f + e);\n"
    "  return (x >= 0.0f) ? t : -t;\n"
    "}\n"
    "inline float lt_sigmoid(float x) {\n"
    "  return 1.0f / (1.0f + exp(-x));\n"
    "}\n"
    "inline float lt_softplus(float x) {\n"
    "  return (x > 20.0f) ? x : log(1.0f + exp(min(x, 20.0f)));\n"
    "}\n"
    "inline float lt_erf(float x) {\n"
    "  float s = (x < 0.0f) ? -1.0f : 1.0f;\n"
    "  float ax = min(fabs(x), 10.0f);\n"
    "  float t = 1.0f / (1.0f + 0.3275911f * ax);\n"
    "  float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;\n"
    "  return s * (1.0f - poly * exp(-ax * ax));\n"
    "}\n"
    "inline float lt_gelu(float x) {\n"
    "  return 0.5f * x * (1.0f + lt_erf(x * 0.70710678f));\n"
    "}\n"
    "inline float lt_silu(float x) { return x * lt_sigmoid(x); }\n"
    "inline float lt_relu(float x) { return max(x, 0.0f); }\n\n"
    "inline void lt_atomic_add_one(device float* addr, float val) {\n"
    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 300\n"
    "  atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(addr), val, memory_order_relaxed);\n"
    "#else\n"
    "  device atomic_uint* uaddr = reinterpret_cast<device atomic_uint*>(addr);\n"
    "  uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);\n"
    "  while (!atomic_compare_exchange_weak_explicit(\n"
    "      uaddr, &expected, as_type<uint>(as_type<float>(expected) + val),\n"
    "      memory_order_relaxed, memory_order_relaxed)) {}\n"
    "#endif\n"
    "}\n\n"
    "// 1D Register-Striped Block Vector `[N]`\n"
    "template <typename T, int N>\n"
    "struct LtVec {\n"
    "  enum : int { K = (N >= LT_TG) ? (N / LT_TG) : 1 };\n"
    "  T v[K];\n"
    "};\n\n"
    "template <typename S, typename I, int N>\n"
    "struct LtVecPtr {\n"
    "  device S* base;\n"
    "  LtVec<I, N> offs;\n"
    "};\n\n"
    "template <typename S, typename I, int N>\n"
    "inline LtVecPtr<S, I, N> operator+(device S* base, LtVec<I, N> offs) { return {base, offs}; }\n"
    "template <typename S, typename I, int N>\n"
    "inline LtVecPtr<S, I, N> operator+(LtVec<I, N> offs, device S* base) { return {base, offs}; }\n"
    "template <typename S, typename I, int N>\n"
    "inline LtVecPtr<S, I, N> operator+(LtVecPtr<S, I, N> p, int off)  { return {p.base + off, p.offs}; }\n"
    "template <typename S, typename I, int N>\n"
    "inline LtVecPtr<S, I, N> operator+(LtVecPtr<S, I, N> p, long off) { return {p.base + off, p.offs}; }\n"
    "template <typename S, typename I, int N, typename J>\n"
    "inline auto operator+(LtVecPtr<S, I, N> p, LtVec<J, N> o2) -> LtVecPtr<S, decltype(I() + J()), N> {\n"
    "  LtVec<decltype(I() + J()), N> r;\n"
    "  for (int k = 0; k < LtVec<I, N>::K; ++k) r.v[k] = p.offs.v[k] + o2.v[k];\n"
    "  return {p.base, r};\n"
    "}\n\n"
    "template <int START, int END>\n"
    "inline LtVec<int, END - START> lt_arange(uint tid) {\n"
    "  constexpr int N = END - START;\n"
    "  LtVec<int, N> out;\n"
    "  for (int k = 0; k < LtVec<int, N>::K; ++k) out.v[k] = START + int(tid) + k * LT_TG;\n"
    "  return out;\n"
    "}\n\n"
    "template <typename T, int N>\n"
    "inline LtVec<T, N> lt_zeros() {\n"
    "  LtVec<T, N> out;\n"
    "  for (int k = 0; k < LtVec<T, N>::K; ++k) out.v[k] = T(0);\n"
    "  return out;\n"
    "}\n\n"
    "template <typename T, int N>\n"
    "inline LtVec<T, N> lt_full(T val) {\n"
    "  LtVec<T, N> out;\n"
    "  for (int k = 0; k < LtVec<T, N>::K; ++k) out.v[k] = val;\n"
    "  return out;\n"
    "}\n\n"
    "// Casts (`lt_cast<Dst>`): map storage tags `half` / `lt_bf16` to compute `float` in registers\n"
    "template <typename D> struct lt_reg_type { using type = D; };\n"
    "template <> struct lt_reg_type<half>    { using type = float; };\n"
    "template <> struct lt_reg_type<lt_bf16> { using type = float; };\n\n"
    "template <typename D, typename S>\n"
    "inline typename lt_reg_type<D>::type lt_cast(S x) {\n"
    "  return static_cast<typename lt_reg_type<D>::type>(x);\n"
    "}\n"
    "template <typename D, typename S, int N>\n"
    "inline LtVec<typename lt_reg_type<D>::type, N> lt_cast(LtVec<S, N> x) {\n"
    "  using R = typename lt_reg_type<D>::type;\n"
    "  LtVec<R, N> out;\n"
    "  for (int k = 0; k < LtVec<S, N>::K; ++k) out.v[k] = static_cast<R>(x.v[k]);\n"
    "  return out;\n"
    "}\n\n"
    "// True division (`/` in Python/Triton is floating-point division)\n"
    "inline float lt_truediv(float a, float b) { return a / b; }\n"
    "inline float lt_truediv(float a, int b)   { return a / float(b); }\n"
    "inline float lt_truediv(int a, float b)   { return float(a) / b; }\n"
    "inline float lt_truediv(int a, int b)     { return float(a) / float(b); }\n"
    "inline float lt_truediv(float a, long b)  { return a / float(b); }\n"
    "inline float lt_truediv(long a, float b)  { return float(a) / b; }\n"
    "template <typename A, typename B, int N>\n"
    "inline LtVec<float, N> lt_truediv(LtVec<A, N> a, LtVec<B, N> b) {\n"
    "  LtVec<float, N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = float(a.v[k]) / float(b.v[k]); return o;\n"
    "}\n"
    "template <typename A, typename B, int N>\n"
    "inline LtVec<float, N> lt_truediv(LtVec<A, N> a, B b) {\n"
    "  float fb = float(b); LtVec<float, N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = float(a.v[k]) / fb; return o;\n"
    "}\n"
    "template <typename A, typename B, int N>\n"
    "inline LtVec<float, N> lt_truediv(A a, LtVec<B, N> b) {\n"
    "  float fa = float(a); LtVec<float, N> o; for (int k = 0; k < LtVec<B, N>::K; ++k) o.v[k] = fa / float(b.v[k]); return o;\n"
    "}\n\n"
    "// Elementwise unary & binary vector operators\n"
    "#define LT_DEF_UNOP(OP) \\\n"
    "template <typename A, int N> inline auto operator OP(LtVec<A, N> a) -> LtVec<decltype(OP A()), N> { \\\n"
    "  LtVec<decltype(OP A()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = OP a.v[k]; return o; }\n"
    "LT_DEF_UNOP(-)\n"
    "LT_DEF_UNOP(!)\n\n"
    "template <int N> inline LtVec<bool, N> lt_bitnot(LtVec<bool, N> a) {\n"
    "  LtVec<bool, N> o; for (int k = 0; k < LtVec<bool, N>::K; ++k) o.v[k] = !a.v[k]; return o;\n"
    "}\n"
    "template <typename I, int N> inline LtVec<I, N> lt_bitnot(LtVec<I, N> a) {\n"
    "  LtVec<I, N> o; for (int k = 0; k < LtVec<I, N>::K; ++k) o.v[k] = ~a.v[k]; return o;\n"
    "}\n"
    "inline bool lt_bitnot(bool a) { return !a; }\n"
    "inline int  lt_bitnot(int a)  { return ~a; }\n\n"
    "#define LT_DEF_BINOP(OP) \\\n"
    "template <typename A, typename B, int N> \\\n"
    "inline auto operator OP(LtVec<A, N> a, LtVec<B, N> b) -> LtVec<decltype(A() OP B()), N> { \\\n"
    "  LtVec<decltype(A() OP B()), N> o; \\\n"
    "  for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a.v[k] OP b.v[k]; \\\n"
    "  return o; \\\n"
    "} \\\n"
    "template <typename A, int N> \\\n"
    "inline auto operator OP(LtVec<A, N> a, float b) -> LtVec<decltype(A() OP float()), N> { \\\n"
    "  LtVec<decltype(A() OP float()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a.v[k] OP b; return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline auto operator OP(float a, LtVec<A, N> b) -> LtVec<decltype(float() OP A()), N> { \\\n"
    "  LtVec<decltype(float() OP A()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a OP b.v[k]; return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline auto operator OP(LtVec<A, N> a, int b) -> LtVec<decltype(A() OP int()), N> { \\\n"
    "  LtVec<decltype(A() OP int()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a.v[k] OP b; return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline auto operator OP(int a, LtVec<A, N> b) -> LtVec<decltype(int() OP A()), N> { \\\n"
    "  LtVec<decltype(int() OP A()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a OP b.v[k]; return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline auto operator OP(LtVec<A, N> a, long b) -> LtVec<decltype(A() OP long()), N> { \\\n"
    "  LtVec<decltype(A() OP long()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a.v[k] OP b; return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline auto operator OP(long a, LtVec<A, N> b) -> LtVec<decltype(long() OP A()), N> { \\\n"
    "  LtVec<decltype(long() OP A()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a OP b.v[k]; return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline auto operator OP(LtVec<A, N> a, bool b) -> LtVec<decltype(A() OP bool()), N> { \\\n"
    "  LtVec<decltype(A() OP bool()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a.v[k] OP b; return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline auto operator OP(bool a, LtVec<A, N> b) -> LtVec<decltype(bool() OP A()), N> { \\\n"
    "  LtVec<decltype(bool() OP A()), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = a OP b.v[k]; return o; }\n\n"
    "LT_DEF_BINOP(+)\n"
    "LT_DEF_BINOP(-)\n"
    "LT_DEF_BINOP(*)\n"
    "LT_DEF_BINOP(/)\n"
    "LT_DEF_BINOP(%)\n"
    "LT_DEF_BINOP(<)\n"
    "LT_DEF_BINOP(<=)\n"
    "LT_DEF_BINOP(>)\n"
    "LT_DEF_BINOP(>=)\n"
    "LT_DEF_BINOP(==)\n"
    "LT_DEF_BINOP(!=)\n"
    "LT_DEF_BINOP(<<)\n"
    "LT_DEF_BINOP(>>)\n\n"
    "template <typename A, typename B> struct lt_bit_ret { using type = decltype(A() & B()); };\n"
    "template <> struct lt_bit_ret<bool, bool> { using type = bool; };\n"
    "#define LT_DEF_BITOP(OP) \\\n"
    "template <typename A, typename B, int N> \\\n"
    "inline LtVec<typename lt_bit_ret<A, B>::type, N> operator OP(LtVec<A, N> a, LtVec<B, N> b) { \\\n"
    "  using R = typename lt_bit_ret<A, B>::type; LtVec<R, N> o; \\\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = static_cast<R>(a.v[k] OP b.v[k]); return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline LtVec<typename lt_bit_ret<A, bool>::type, N> operator OP(LtVec<A, N> a, bool b) { \\\n"
    "  using R = typename lt_bit_ret<A, bool>::type; LtVec<R, N> o; \\\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = static_cast<R>(a.v[k] OP b); return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline LtVec<typename lt_bit_ret<bool, A>::type, N> operator OP(bool a, LtVec<A, N> b) { \\\n"
    "  using R = typename lt_bit_ret<bool, A>::type; LtVec<R, N> o; \\\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = static_cast<R>(a OP b.v[k]); return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline LtVec<typename lt_bit_ret<A, int>::type, N> operator OP(LtVec<A, N> a, int b) { \\\n"
    "  using R = typename lt_bit_ret<A, int>::type; LtVec<R, N> o; \\\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = static_cast<R>(a.v[k] OP b); return o; } \\\n"
    "template <typename A, int N> \\\n"
    "inline LtVec<typename lt_bit_ret<int, A>::type, N> operator OP(int a, LtVec<A, N> b) { \\\n"
    "  using R = typename lt_bit_ret<int, A>::type; LtVec<R, N> o; \\\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = static_cast<R>(a OP b.v[k]); return o; }\n\n"
    "LT_DEF_BITOP(&)\n"
    "LT_DEF_BITOP(|)\n"
    "LT_DEF_BITOP(^)\n\n"
    "// Vectorized math functions\n"
    "#define LT_DEF_MATH1(FN, IMPL) \\\n"
    "inline float FN(float x) { return IMPL(x); } \\\n"
    "inline float FN(int x)   { return IMPL(float(x)); } \\\n"
    "template <typename A, int N> inline LtVec<float, N> FN(LtVec<A, N> a) { \\\n"
    "  LtVec<float, N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = IMPL(float(a.v[k])); return o; }\n\n"
    "LT_DEF_MATH1(lt_exp, exp)\n"
    "LT_DEF_MATH1(lt_log, log)\n"
    "LT_DEF_MATH1(lt_sqrt, sqrt)\n"
    "LT_DEF_MATH1(lt_rsqrt, rsqrt)\n"
    "LT_DEF_MATH1(lt_sin, sin)\n"
    "LT_DEF_MATH1(lt_cos, cos)\n"
    "LT_DEF_MATH1(lt_vec_tanh, lt_tanh)\n"
    "LT_DEF_MATH1(lt_vec_sigmoid, lt_sigmoid)\n"
    "LT_DEF_MATH1(lt_vec_softplus, lt_softplus)\n"
    "LT_DEF_MATH1(lt_vec_erf, lt_erf)\n"
    "LT_DEF_MATH1(lt_vec_gelu, lt_gelu)\n"
    "LT_DEF_MATH1(lt_vec_silu, lt_silu)\n"
    "LT_DEF_MATH1(lt_vec_relu, lt_relu)\n\n"
    "inline float lt_abs(float x) { return fabs(x); }\n"
    "inline int   lt_abs(int x)   { return abs(x); }\n"
    "inline long  lt_abs(long x)  { return abs(x); }\n"
    "template <typename A, int N> inline LtVec<A, N> lt_abs(LtVec<A, N> a) {\n"
    "  LtVec<A, N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = lt_abs(a.v[k]); return o;\n"
    "}\n\n"
    "#define LT_DEF_MATH2(FN, IMPL) \\\n"
    "inline float FN(float a, float b) { return IMPL(a, b); } \\\n"
    "inline int   FN(int a, int b)     { return IMPL(a, b); } \\\n"
    "inline float FN(float a, int b)   { return IMPL(a, float(b)); } \\\n"
    "inline float FN(int a, float b)   { return IMPL(float(a), b); } \\\n"
    "template <typename A, typename B, int N> \\\n"
    "inline auto FN(LtVec<A, N> a, LtVec<B, N> b) -> LtVec<decltype(FN(A(), B())), N> { \\\n"
    "  LtVec<decltype(FN(A(), B())), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = FN(a.v[k], b.v[k]); return o; } \\\n"
    "template <typename A, typename B, int N> \\\n"
    "inline auto FN(LtVec<A, N> a, B b) -> LtVec<decltype(FN(A(), B())), N> { \\\n"
    "  LtVec<decltype(FN(A(), B())), N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = FN(a.v[k], b); return o; } \\\n"
    "template <typename A, typename B, int N> \\\n"
    "inline auto FN(A a, LtVec<B, N> b) -> LtVec<decltype(FN(A(), B())), N> { \\\n"
    "  LtVec<decltype(FN(A(), B())), N> o; for (int k = 0; k < LtVec<B, N>::K; ++k) o.v[k] = FN(a, b.v[k]); return o; }\n\n"
    "LT_DEF_MATH2(lt_maximum, max)\n"
    "LT_DEF_MATH2(lt_minimum, min)\n\n"
    "inline float lt_pow(float a, float b) { return pow(fabs(a) + 1e-30f, b); }\n"
    "template <typename A, typename B, int N>\n"
    "inline LtVec<float, N> lt_pow(LtVec<A, N> a, LtVec<B, N> b) {\n"
    "  LtVec<float, N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = pow(fabs(float(a.v[k])) + 1e-30f, float(b.v[k])); return o;\n"
    "}\n"
    "template <typename A, typename B, int N>\n"
    "inline LtVec<float, N> lt_pow(LtVec<A, N> a, B b) {\n"
    "  float fb = float(b); LtVec<float, N> o; for (int k = 0; k < LtVec<A, N>::K; ++k) o.v[k] = pow(fabs(float(a.v[k])) + 1e-30f, fb); return o;\n"
    "}\n"
    "template <typename A, typename B, int N>\n"
    "inline LtVec<float, N> lt_pow(A a, LtVec<B, N> b) {\n"
    "  float fa = fabs(float(a)) + 1e-30f; LtVec<float, N> o; for (int k = 0; k < LtVec<B, N>::K; ++k) o.v[k] = pow(fa, float(b.v[k])); return o;\n"
    "}\n\n"
    "// `tl.where` across all scalar & vector combinations\n"
    "template <typename A, typename B>\n"
    "inline auto lt_where(bool c, A a, B b) -> decltype(true ? A() : B()) {\n"
    "  using R = decltype(true ? A() : B()); return c ? R(a) : R(b);\n"
    "}\n"
    "template <typename A, typename B, int N>\n"
    "inline auto lt_where(LtVec<bool, N> c, LtVec<A, N> a, LtVec<B, N> b) -> LtVec<decltype(true ? A() : B()), N> {\n"
    "  using R = decltype(true ? A() : B()); LtVec<R, N> o;\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = c.v[k] ? R(a.v[k]) : R(b.v[k]);\n"
    "  return o;\n"
    "}\n"
    "template <typename A, typename B, int N>\n"
    "inline auto lt_where(LtVec<bool, N> c, LtVec<A, N> a, B b) -> LtVec<decltype(true ? A() : B()), N> {\n"
    "  using R = decltype(true ? A() : B()); LtVec<R, N> o;\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = c.v[k] ? R(a.v[k]) : R(b);\n"
    "  return o;\n"
    "}\n"
    "template <typename A, typename B, int N>\n"
    "inline auto lt_where(LtVec<bool, N> c, A a, LtVec<B, N> b) -> LtVec<decltype(true ? A() : B()), N> {\n"
    "  using R = decltype(true ? A() : B()); LtVec<R, N> o;\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = c.v[k] ? R(a) : R(b.v[k]);\n"
    "  return o;\n"
    "}\n"
    "template <typename A, typename B, int N>\n"
    "inline auto lt_where(LtVec<bool, N> c, A a, B b) -> LtVec<decltype(true ? A() : B()), N> {\n"
    "  using R = decltype(true ? A() : B()); LtVec<R, N> o;\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) o.v[k] = c.v[k] ? R(a) : R(b);\n"
    "  return o;\n"
    "}\n\n"
    "// 1D Scalar & Vector `lt_load` / `lt_store` / `lt_atomic_add`\n"
    "template <typename S>\n"
    "inline typename lt_loaded_type<S>::type lt_load(device S* p, uint /*tid*/) {\n"
    "  return lt_from_storage(p[0]);\n"
    "}\n"
    "template <typename S, typename O>\n"
    "inline typename lt_loaded_type<S>::type lt_load(device S* p, uint /*tid*/, bool mask, O other) {\n"
    "  using R = typename lt_loaded_type<S>::type;\n"
    "  return mask ? lt_from_storage(p[0]) : static_cast<R>(other);\n"
    "}\n"
    "template <typename S, typename I, int N>\n"
    "inline LtVec<typename lt_loaded_type<S>::type, N> lt_load(LtVecPtr<S, I, N> p, uint tid) {\n"
    "  using R = typename lt_loaded_type<S>::type;\n"
    "  LtVec<R, N> o;\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    o.v[k] = (lane < N) ? lt_from_storage(p.base[p.offs.v[k]]) : R(0);\n"
    "  }\n"
    "  return o;\n"
    "}\n"
    "template <typename S, typename I, int N>\n"
    "inline LtVec<typename lt_loaded_type<S>::type, N> lt_load(LtVecPtr<S, I, N> p, uint tid, LtVec<bool, N> mask) {\n"
    "  using R = typename lt_loaded_type<S>::type;\n"
    "  LtVec<R, N> o;\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    o.v[k] = (lane < N && mask.v[k]) ? lt_from_storage(p.base[p.offs.v[k]]) : R(0);\n"
    "  }\n"
    "  return o;\n"
    "}\n"
    "template <typename S, typename I, int N, typename O>\n"
    "inline LtVec<typename lt_loaded_type<S>::type, N> lt_load(LtVecPtr<S, I, N> p, uint tid, LtVec<bool, N> mask, O other) {\n"
    "  using R = typename lt_loaded_type<S>::type;\n"
    "  LtVec<R, N> o;\n"
    "  R fother = static_cast<R>(other);\n"
    "  for (int k = 0; k < LtVec<R, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    o.v[k] = (lane < N && mask.v[k]) ? lt_from_storage(p.base[p.offs.v[k]]) : fother;\n"
    "  }\n"
    "  return o;\n"
    "}\n\n"
    "template <typename S, typename V>\n"
    "inline void lt_store(device S* p, V val, uint tid) {\n"
    "  if (tid == 0) p[0] = lt_pack_storage(val, p);\n"
    "}\n"
    "template <typename S, typename V>\n"
    "inline void lt_store(device S* p, V val, uint tid, bool mask) {\n"
    "  if (tid == 0 && mask) p[0] = lt_pack_storage(val, p);\n"
    "}\n"
    "template <typename S, typename I, typename V, int N>\n"
    "inline void lt_store(LtVecPtr<S, I, N> p, LtVec<V, N> val, uint tid) {\n"
    "  for (int k = 0; k < LtVec<V, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    if (lane < N) p.base[p.offs.v[k]] = lt_pack_storage(val.v[k], p.base);\n"
    "  }\n"
    "}\n"
    "template <typename S, typename I, typename V, int N>\n"
    "inline void lt_store(LtVecPtr<S, I, N> p, LtVec<V, N> val, uint tid, LtVec<bool, N> mask) {\n"
    "  for (int k = 0; k < LtVec<V, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    if (lane < N && mask.v[k]) p.base[p.offs.v[k]] = lt_pack_storage(val.v[k], p.base);\n"
    "  }\n"
    "}\n\n"
    "template <typename I, typename V, int N>\n"
    "inline void lt_atomic_add(LtVecPtr<float, I, N> p, LtVec<V, N> val, uint tid) {\n"
    "  for (int k = 0; k < LtVec<V, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    if (lane < N) lt_atomic_add_one(&p.base[p.offs.v[k]], float(val.v[k]));\n"
    "  }\n"
    "}\n"
    "template <typename I, typename V, int N>\n"
    "inline void lt_atomic_add(LtVecPtr<float, I, N> p, LtVec<V, N> val, uint tid, LtVec<bool, N> mask) {\n"
    "  for (int k = 0; k < LtVec<V, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    if (lane < N && mask.v[k]) lt_atomic_add_one(&p.base[p.offs.v[k]], float(val.v[k]));\n"
    "  }\n"
    "}\n\n"
    "// Hardware SIMD + 2-Barrier Threadgroup Reductions (`lt_sum`, `lt_max`, `lt_min`)\n"
    "template <typename T, int N>\n"
    "inline float lt_reduce_sum(LtVec<T, N> x, threadgroup float* red_buf, uint tid, uint simd_lane, uint simd_id) {\n"
    "  float acc = 0.0f;\n"
    "  for (int k = 0; k < LtVec<T, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    if (lane < N) acc += float(x.v[k]);\n"
    "  }\n"
    "  if (LT_TG <= 32) {\n"
    "    acc = simd_sum(acc);\n"
    "    if (tid == 0) red_buf[0] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float res = red_buf[0];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return res;\n"
    "  }\n"
    "  acc = simd_sum(acc);\n"
    "  if (simd_lane == 0) red_buf[simd_id] = acc;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  constexpr int NUM_SG = (LT_TG + 31) / 32;\n"
    "  float total = 0.0f;\n"
    "  for (int s = 0; s < NUM_SG; ++s) total += red_buf[s];\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  return total;\n"
    "}\n\n"
    "template <typename T, int N>\n"
    "inline float lt_reduce_max(LtVec<T, N> x, threadgroup float* red_buf, uint tid, uint simd_lane, uint simd_id) {\n"
    "  float acc = -INFINITY;\n"
    "  for (int k = 0; k < LtVec<T, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    if (lane < N) acc = max(acc, float(x.v[k]));\n"
    "  }\n"
    "  if (LT_TG <= 32) {\n"
    "    acc = simd_max(acc);\n"
    "    if (tid == 0) red_buf[0] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float res = red_buf[0];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return res;\n"
    "  }\n"
    "  acc = simd_max(acc);\n"
    "  if (simd_lane == 0) red_buf[simd_id] = acc;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  constexpr int NUM_SG = (LT_TG + 31) / 32;\n"
    "  float best = -INFINITY;\n"
    "  for (int s = 0; s < NUM_SG; ++s) best = max(best, red_buf[s]);\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  return best;\n"
    "}\n\n"
    "template <typename T, int N>\n"
    "inline float lt_reduce_min(LtVec<T, N> x, threadgroup float* red_buf, uint tid, uint simd_lane, uint simd_id) {\n"
    "  float acc = INFINITY;\n"
    "  for (int k = 0; k < LtVec<T, N>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    if (lane < N) acc = min(acc, float(x.v[k]));\n"
    "  }\n"
    "  acc = simd_min(acc);\n"
    "  if (simd_lane == 0) red_buf[simd_id] = acc;\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  constexpr int NUM_SG = (LT_TG + 31) / 32;\n"
    "  float best = (LT_TG <= 32) ? red_buf[0] : INFINITY;\n"
    "  if (LT_TG > 32) { for (int s = 0; s < NUM_SG; ++s) best = min(best, red_buf[s]); }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  return best;\n"
    "}\n\n"
    "// 2D Tile Support (`[:, None]` x `[None, :]` -> `LtMat<T, R, C>`)\n"
    "template <typename T, int R> struct LtColVec { T v[R]; };\n"
    "template <typename T, int C> struct LtRowVec { LtVec<T, C> row; };\n"
    "template <typename T, int R, int C>\n"
    "struct LtMat {\n"
    "  enum : int { KC = (C >= LT_TG) ? (C / LT_TG) : 1 };\n"
    "  T v[R][KC];\n"
    "};\n"
    "template <typename S, typename I, int R, int C>\n"
    "struct LtMatPtr {\n"
    "  device S* base;\n"
    "  LtMat<I, R, C> offs;\n"
    "};\n\n"
    "template <typename T, int R>\n"
    "inline LtColVec<T, R> lt_expand_col(LtVec<T, R> x, threadgroup char* sh_raw, uint tid) {\n"
    "  threadgroup T* sh = reinterpret_cast<threadgroup T*>(sh_raw);\n"
    "  for (int k = 0; k < LtVec<T, R>::K; ++k) {\n"
    "    int lane = int(tid) + k * LT_TG;\n"
    "    if (lane < R) sh[lane] = x.v[k];\n"
    "  }\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  LtColVec<T, R> out;\n"
    "  for (int r = 0; r < R; ++r) out.v[r] = sh[r];\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  return out;\n"
    "}\n"
    "template <typename T, int C>\n"
    "inline LtRowVec<T, C> lt_expand_row(LtVec<T, C> x) { return {x}; }\n\n"
    "#define LT_DEF_2D_BINOP(OP) \\\n"
    "template <typename A, int R> inline auto operator OP(LtColVec<A, R> a, int b) -> LtColVec<decltype(A() OP int()), R> { \\\n"
    "  LtColVec<decltype(A() OP int()), R> o; for (int r = 0; r < R; ++r) o.v[r] = a.v[r] OP b; return o; } \\\n"
    "template <typename A, int R> inline auto operator OP(LtColVec<A, R> a, float b) -> LtColVec<decltype(A() OP float()), R> { \\\n"
    "  LtColVec<decltype(A() OP float()), R> o; for (int r = 0; r < R; ++r) o.v[r] = a.v[r] OP b; return o; } \\\n"
    "template <typename A, typename B, int R, int C> \\\n"
    "inline auto operator OP(LtColVec<A, R> a, LtRowVec<B, C> b) -> LtMat<decltype(A() OP B()), R, C> { \\\n"
    "  using O = decltype(A() OP B()); LtMat<O, R, C> m; \\\n"
    "  for (int r = 0; r < R; ++r) for (int k = 0; k < LtMat<O, R, C>::KC; ++k) m.v[r][k] = a.v[r] OP b.row.v[k]; \\\n"
    "  return m; } \\\n"
    "template <typename A, typename B, int R, int C> \\\n"
    "inline auto operator OP(LtMat<A, R, C> a, LtMat<B, R, C> b) -> LtMat<decltype(A() OP B()), R, C> { \\\n"
    "  using O = decltype(A() OP B()); LtMat<O, R, C> m; \\\n"
    "  for (int r = 0; r < R; ++r) for (int k = 0; k < LtMat<O, R, C>::KC; ++k) m.v[r][k] = a.v[r][k] OP b.v[r][k]; \\\n"
    "  return m; } \\\n"
    "template <typename A, typename B, int R, int C> \\\n"
    "inline auto operator OP(LtMat<A, R, C> a, LtColVec<B, R> b) -> LtMat<decltype(A() OP B()), R, C> { \\\n"
    "  using O = decltype(A() OP B()); LtMat<O, R, C> m; \\\n"
    "  for (int r = 0; r < R; ++r) for (int k = 0; k < LtMat<O, R, C>::KC; ++k) m.v[r][k] = a.v[r][k] OP b.v[r]; \\\n"
    "  return m; } \\\n"
    "template <typename A, typename B, int R, int C> \\\n"
    "inline auto operator OP(LtColVec<A, R> a, LtMat<B, R, C> b) -> LtMat<decltype(A() OP B()), R, C> { \\\n"
    "  using O = decltype(A() OP B()); LtMat<O, R, C> m; \\\n"
    "  for (int r = 0; r < R; ++r) for (int k = 0; k < LtMat<O, R, C>::KC; ++k) m.v[r][k] = a.v[r] OP b.v[r][k]; \\\n"
    "  return m; } \\\n"
    "template <typename A, typename B, int R, int C> \\\n"
    "inline auto operator OP(LtMat<A, R, C> a, LtRowVec<B, C> b) -> LtMat<decltype(A() OP B()), R, C> { \\\n"
    "  using O = decltype(A() OP B()); LtMat<O, R, C> m; \\\n"
    "  for (int r = 0; r < R; ++r) for (int k = 0; k < LtMat<O, R, C>::KC; ++k) m.v[r][k] = a.v[r][k] OP b.row.v[k]; \\\n"
    "  return m; }\n\n"
    "LT_DEF_2D_BINOP(+)\n"
    "LT_DEF_2D_BINOP(-)\n"
    "LT_DEF_2D_BINOP(*)\n\n"
    "#define LT_DEF_2D_BITOP(OP) \\\n"
    "template <typename A, typename B, int R, int C> \\\n"
    "inline LtMat<typename lt_bit_ret<A, B>::type, R, C> operator OP(LtColVec<A, R> a, LtRowVec<B, C> b) { \\\n"
    "  using O = typename lt_bit_ret<A, B>::type; LtMat<O, R, C> m; \\\n"
    "  for (int r = 0; r < R; ++r) for (int k = 0; k < LtMat<O, R, C>::KC; ++k) m.v[r][k] = static_cast<O>(a.v[r] OP b.row.v[k]); \\\n"
    "  return m; } \\\n"
    "template <typename A, typename B, int R, int C> \\\n"
    "inline LtMat<typename lt_bit_ret<A, B>::type, R, C> operator OP(LtMat<A, R, C> a, LtMat<B, R, C> b) { \\\n"
    "  using O = typename lt_bit_ret<A, B>::type; LtMat<O, R, C> m; \\\n"
    "  for (int r = 0; r < R; ++r) for (int k = 0; k < LtMat<O, R, C>::KC; ++k) m.v[r][k] = static_cast<O>(a.v[r][k] OP b.v[r][k]); \\\n"
    "  return m; }\n\n"
    "LT_DEF_2D_BITOP(&)\n"
    "LT_DEF_2D_BITOP(|)\n\n"
    "template <typename S, typename I, int R, int C>\n"
    "inline LtMatPtr<S, I, R, C> operator+(device S* base, LtMat<I, R, C> offs) { return {base, offs}; }\n\n"
    "template <typename S, typename I, int R, int C, typename O>\n"
    "inline LtMat<typename lt_loaded_type<S>::type, R, C> lt_load(\n"
    "    LtMatPtr<S, I, R, C> p, uint tid, LtMat<bool, R, C> mask, O other) {\n"
    "  using V = typename lt_loaded_type<S>::type;\n"
    "  LtMat<V, R, C> out;\n"
    "  V fother = static_cast<V>(other);\n"
    "  for (int r = 0; r < R; ++r) {\n"
    "    for (int k = 0; k < LtMat<V, R, C>::KC; ++k) {\n"
    "      int col = int(tid) + k * LT_TG;\n"
    "      out.v[r][k] = (col < C && mask.v[r][k]) ? lt_from_storage(p.base[p.offs.v[r][k]]) : fother;\n"
    "    }\n"
    "  }\n"
    "  return out;\n"
    "}\n"
    "template <typename D, typename S, int R, int C>\n"
    "inline LtMat<typename lt_reg_type<D>::type, R, C> lt_cast(LtMat<S, R, C> x) {\n"
    "  using O = typename lt_reg_type<D>::type;\n"
    "  LtMat<O, R, C> out;\n"
    "  for (int r = 0; r < R; ++r) for (int k = 0; k < LtMat<S, R, C>::KC; ++k) out.v[r][k] = static_cast<O>(x.v[r][k]);\n"
    "  return out;\n"
    "}\n"
    "// 2D axis=0 reduction (`tl.sum(mat, axis=0)`) -> pure register reduction to `LtVec<float, C>`!\n"
    "template <typename T, int R, int C>\n"
    "inline LtVec<float, C> lt_reduce_sum(LtMat<T, R, C> m, threadgroup float* /*red_buf*/, uint /*tid*/, uint /*sl*/, uint /*si*/) {\n"
    "  LtVec<float, C> out;\n"
    "  for (int k = 0; k < LtMat<T, R, C>::KC; ++k) {\n"
    "    float s = 0.0f;\n"
    "    for (int r = 0; r < R; ++r) s += float(m.v[r][k]);\n"
    "    out.v[k] = s;\n"
    "  }\n"
    "  return out;\n"
    "}\n\n"))

;; ==================== Homoiconic Triton S-Expr -> Metal MSL Emitter ====================

(define %msl-dtype-map
  '((tl-float32 . "float")  (tl-fp32 . "float")
    (tl-float16 . "half")   (tl-fp16 . "half")
    (tl-bfloat16 . "lt_bf16") (tl-bf16 . "lt_bf16")
    (tl-float64 . "float")  (tl-fp64 . "float")
    (tl-int64 . "long")     (tl-i64 . "long")
    (tl-int32 . "int")      (tl-i32 . "int")
    (tl-int16 . "short")    (tl-i16 . "short")
    (tl-int8 . "char")      (tl-i8 . "char")
    (tl-uint8 . "uchar")    (tl-u8 . "uchar")
    (tl-int1 . "bool")      (tl-i1 . "bool") (tl-bool . "bool")))

(define (%msl-extract-kw-args args)
  ;; Split mixed positional and `'kw val` args into `(cons pos-list kw-alist)`.
  (let loop ((xs args) (pos '()) (kws '()))
    (cond
      ((null? xs) (cons (reverse pos) (reverse kws)))
      ((and (%triton-quote-sym? (car xs)) (pair? (cdr xs)))
       (loop (cddr xs) pos (cons (cons (cadr (car xs)) (cadr xs)) kws)))
      (else
       (loop (cdr xs) (cons (car xs) pos) kws)))))

(define (%msl-resolve-cast-type ty-expr)
  ;; Resolve target C++ type for `(tl-cast x ty-expr)`:
  ;; - `tl-float32` / `'tl-float32` -> `"float"`
  ;; - `(attr (attr out-ptr dtype) element_ty)` -> `"typename lt_ptr_elem<decltype(out_ptr)>::type"`
  (cond
    ((symbol? ty-expr)
     (let ((hit (assq ty-expr %msl-dtype-map)))
       (if hit (cdr hit) (%triton-ident ty-expr))))
    ((and (%triton-quote-sym? ty-expr) (assq (cadr ty-expr) %msl-dtype-map))
     (cdr (assq (cadr ty-expr) %msl-dtype-map)))
    ((and (pair? ty-expr) (eq? (car ty-expr) 'attr)
          (pair? (cadr ty-expr)) (eq? (car (cadr ty-expr)) 'attr))
     (let ((ptr-expr (cadr (cadr ty-expr))))
       (format "typename lt_ptr_elem<decltype(~a)>::type" (%msl-emit-expr ptr-expr))))
    (else "float")))

(define (%msl-shape-first-dim sh-expr)
  ;; Extract `BLOCK` from `(tuple BLOCK)`, `(shape BLOCK)`, `(list BLOCK)`, or `BLOCK`.
  (cond
    ((and (pair? sh-expr) (memq (car sh-expr) '(tuple shape list quote)) (pair? (cdr sh-expr)))
     (%msl-emit-expr (cadr sh-expr)))
    (else (%msl-emit-expr sh-expr))))

(define (%msl-emit-binop-chain op args)
  (cond
    ((null? args) (error "triton(mps) DSL: operator requires >= 1 arg" op))
    ((null? (cdr args))
     (if (string=? op "-")
         (string-append "(-" (%msl-emit-expr (car args)) ")")
         (%msl-emit-expr (car args))))
    (else
     (let loop ((xs (cdr args)) (acc (%msl-emit-expr (car args))))
       (if (null? xs)
           acc
           (loop (cdr xs) (string-append "(" acc " " op " " (%msl-emit-expr (car xs)) ")")))))))

(define (%msl-emit-expr e)
  (cond
    ((boolean? e) (if e "true" "false"))
    ((number? e)  (%msl-num-lit e))
    ((symbol? e)
     (let ((dt (assq e %msl-dtype-map)))
       (cond
         (dt (cdr dt))
         ((eq? e '+inf) "INFINITY")
         ((eq? e '-inf) "(-INFINITY)")
         ((eq? e 'nan)  "NAN")
         (else (%triton-ident e)))))
    ((not (pair? e))
     (error "triton(mps) DSL: unsupported literal" e))
    (else
     (let ((head (car e))
           (args (cdr e)))
       (cond
         ;; Arithmetic & bitwise
         ((eq? head '+)  (%msl-emit-binop-chain "+" args))
         ((eq? head '-)  (%msl-emit-binop-chain "-" args))
         ((eq? head '*)  (%msl-emit-binop-chain "*" args))
         ((eq? head '/)
          (if (= (length args) 1)
              (string-append "lt_truediv(1.0f, " (%msl-emit-expr (car args)) ")")
              (let loop ((xs (cdr args)) (acc (%msl-emit-expr (car args))))
                (if (null? xs)
                    acc
                    (loop (cdr xs) (string-append "lt_truediv(" acc ", " (%msl-emit-expr (car xs)) ")"))))))
         ((or (eq? head '//) (eq? head 'quotient)) (%msl-emit-binop-chain "/" args))
         ((or (eq? head '%) (eq? head 'modulo))    (%msl-emit-binop-chain "%" args))
         ((or (eq? head '**) (eq? head 'expt) (eq? head 'pow) (eq? head 'tl-pow))
          (string-append "lt_pow(" (%msl-emit-expr (car args)) ", " (%msl-emit-expr (cadr args)) ")"))

         ;; Comparisons
         ((eq? head '<)  (%msl-emit-binop-chain "<" args))
         ((eq? head '<=) (%msl-emit-binop-chain "<=" args))
         ((eq? head '>)  (%msl-emit-binop-chain ">" args))
         ((eq? head '>=) (%msl-emit-binop-chain ">=" args))
         ((or (eq? head '=) (eq? head '==)) (%msl-emit-binop-chain "==" args))
         ((eq? head '!=) (%msl-emit-binop-chain "!=" args))

         ;; Bitwise / mask boolean ops
         ((or (eq? head '&) (eq? head 'and) (eq? head 'bit-and)) (%msl-emit-binop-chain "&" args))
         ((or (eq? head '\|) (eq? head 'or) (eq? head 'bit-or))  (%msl-emit-binop-chain "|" args))
         ((or (eq? head '^) (eq? head 'bit-xor))                 (%msl-emit-binop-chain "^" args))
         ((eq? head '<<) (%msl-emit-binop-chain "<<" args))
         ((eq? head '>>) (%msl-emit-binop-chain ">>" args))
         ((or (eq? head '~) (eq? head 'not) (eq? head 'bit-not))
          (string-append "lt_bitnot(" (%msl-emit-expr (car args)) ")"))

         ;; Program ID & block constructors
         ((eq? head 'tl-program-id)
          (let ((axis (car args)))
            (cond ((equal? axis 0) "int(_lt_tgid.x)")
                  ((equal? axis 1) "int(_lt_tgid.y)")
                  ((equal? axis 2) "int(_lt_tgid.z)")
                  (else (format "int(_lt_tgid[~a])" (%msl-emit-expr axis))))))
         ((eq? head 'tl-arange)
          (format "lt_arange<~a, ~a>(_lt_tid)"
                  (%msl-emit-expr (car args))
                  (%msl-emit-expr (cadr args))))
         ((eq? head 'tl-zeros)
          (let* ((sp (%msl-extract-kw-args args))
                 (pos (car sp))
                 (kws (cdr sp))
                 (dt-kv (assq 'dtype kws))
                 (dt-s  (if dt-kv (%msl-resolve-cast-type (cdr dt-kv)) "float"))
                 (dim-s (%msl-shape-first-dim (car pos))))
            (format "lt_zeros<~a, ~a>()" dt-s dim-s)))
         ((eq? head 'tl-full)
          (let* ((sp (%msl-extract-kw-args args))
                 (pos (car sp))
                 (dim-s (%msl-shape-first-dim (car pos)))
                 (val-s (%msl-emit-expr (cadr pos)))
                 (dt-s  (if (pair? (cddr pos)) (%msl-resolve-cast-type (caddr pos)) "float")))
            (format "lt_full<~a, ~a>(static_cast<~a>(~a))" dt-s dim-s dt-s val-s)))

         ;; Loads, Stores & Atomics
         ((eq? head 'tl-load)
          (let* ((sp    (%msl-extract-kw-args args))
                 (pos   (car sp))
                 (kws   (cdr sp))
                 (ptr-s (%msl-emit-expr (car pos)))
                 (m-kv  (assq 'mask kws))
                 (o-kv  (assq 'other kws)))
            (cond
              ((and m-kv o-kv)
               (format "lt_load(~a, _lt_tid, ~a, ~a)" ptr-s (%msl-emit-expr (cdr m-kv)) (%msl-emit-expr (cdr o-kv))))
              (m-kv
               (format "lt_load(~a, _lt_tid, ~a)" ptr-s (%msl-emit-expr (cdr m-kv))))
              (else
               (format "lt_load(~a, _lt_tid)" ptr-s)))))

         ((eq? head 'tl-store)
          (let* ((sp    (%msl-extract-kw-args args))
                 (pos   (car sp))
                 (kws   (cdr sp))
                 (ptr-s (%msl-emit-expr (car pos)))
                 (val-s (%msl-emit-expr (cadr pos)))
                 (m-kv  (assq 'mask kws)))
            (if m-kv
                (format "lt_store(~a, ~a, _lt_tid, ~a)" ptr-s val-s (%msl-emit-expr (cdr m-kv)))
                (format "lt_store(~a, ~a, _lt_tid)" ptr-s val-s))))

         ((eq? head 'tl-atomic-add)
          (let* ((sp    (%msl-extract-kw-args args))
                 (pos   (car sp))
                 (kws   (cdr sp))
                 (ptr-s (%msl-emit-expr (car pos)))
                 (val-s (%msl-emit-expr (cadr pos)))
                 (m-kv  (assq 'mask kws)))
            (if m-kv
                (format "lt_atomic_add(~a, ~a, _lt_tid, ~a)" ptr-s val-s (%msl-emit-expr (cdr m-kv)))
                (format "lt_atomic_add(~a, ~a, _lt_tid)" ptr-s val-s))))

         ;; Casts & 2D broadcast slices
         ((eq? head 'tl-cast)
          (format "lt_cast<~a>(~a)" (%msl-resolve-cast-type (cadr args)) (%msl-emit-expr (car args))))

         ((eq? head 'slice)
          (let ((base (%msl-emit-expr (car args)))
                (idxs (cdr args)))
            (if (= (length idxs) 2)
                (let ((i0 (car idxs)) (i1 (cadr idxs)))
                  (define (is-all? x) (or (eq? x 'all) (and (%triton-quote-sym? x) (eq? (cadr x) 'all))))
                  (define (is-none? x) (or (eq? x 'newaxis) (eq? x 'None)
                                           (and (%triton-quote-sym? x) (memq (cadr x) '(newaxis None)))))
                  (cond
                    ((and (is-all? i0) (is-none? i1))
                     (format "lt_expand_col(~a, _lt_sh_bytes, _lt_tid)" base))
                    ((and (is-none? i0) (is-all? i1))
                     (format "lt_expand_row(~a)" base))
                    (else (error "triton(mps) DSL: unsupported 2D slice pattern" e))))
                (error "triton(mps) DSL: unsupported slice rank" e))))

         ;; Reductions (`tl-sum`, `tl-max`, `tl-min`)
         ((eq? head 'tl-sum)
          (let* ((sp (%msl-extract-kw-args args))
                 (x  (%msl-emit-expr (caar sp))))
            (format "lt_reduce_sum(~a, _lt_red_buf, _lt_tid, _lt_simd_lane, _lt_simd_id)" x)))
         ((eq? head 'tl-max)
          (let* ((sp (%msl-extract-kw-args args))
                 (x  (%msl-emit-expr (caar sp))))
            (format "lt_reduce_max(~a, _lt_red_buf, _lt_tid, _lt_simd_lane, _lt_simd_id)" x)))
         ((eq? head 'tl-min)
          (let* ((sp (%msl-extract-kw-args args))
                 (x  (%msl-emit-expr (caar sp))))
            (format "lt_reduce_min(~a, _lt_red_buf, _lt_tid, _lt_simd_lane, _lt_simd_id)" x)))

         ;; Conditional select (`tl-where` / `if`)
         ((or (eq? head 'tl-where) (eq? head 'if))
          (format "lt_where(~a, ~a, ~a)"
                  (%msl-emit-expr (car args))
                  (%msl-emit-expr (cadr args))
                  (%msl-emit-expr (caddr args))))

         ;; Math intrinsics
         ((or (eq? head 'tl-exp) (eq? head 'exp))           (format "lt_exp(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-log) (eq? head 'log))           (format "lt_log(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-sqrt) (eq? head 'sqrt))         (format "lt_sqrt(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-rsqrt) (eq? head 'rsqrt))       (format "lt_rsqrt(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-abs) (eq? head 'abs))           (format "lt_abs(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-sin) (eq? head 'sin))           (format "lt_sin(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-cos) (eq? head 'cos))           (format "lt_cos(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-erf) (eq? head 'erf))           (format "lt_vec_erf(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-tanh) (eq? head 'tanh) (eq? head '_lt_tanh))
          (format "lt_vec_tanh(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-sigmoid) (eq? head 'sigmoid))   (format "lt_vec_sigmoid(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-softplus) (eq? head 'softplus) (eq? head '_lt_softplus))
          (format "lt_vec_softplus(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-silu) (eq? head 'silu))         (format "lt_vec_silu(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-gelu) (eq? head 'gelu) (eq? head '_lt_gelu))
          (format "lt_vec_gelu(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-relu) (eq? head 'relu))         (format "lt_vec_relu(~a)" (%msl-emit-expr (car args))))
         ((or (eq? head 'tl-maximum) (eq? head 'maximum) (eq? head 'max))
          (format "lt_maximum(~a, ~a)" (%msl-emit-expr (car args)) (%msl-emit-expr (cadr args))))
         ((or (eq? head 'tl-minimum) (eq? head 'minimum) (eq? head 'min))
          (format "lt_minimum(~a, ~a)" (%msl-emit-expr (car args)) (%msl-emit-expr (cadr args))))
         ((eq? head 'tl-debug-barrier)
          "threadgroup_barrier(mem_flags::mem_threadgroup)")

         (else
          (error "triton(mps) DSL: unsupported expression head" head)))))))

(define (%msl-indent depth)
  (let lp ((i 0) (acc '()))
    (if (>= i depth) (string-join acc "") (lp (+ i 1) (cons "  " acc)))))

(define (%msl-emit-stmts stmts depth decl-box)
  ;; `decl-box` is `(list declared-var-names)` tracking mutable C++ locals in current scope
  ;; so `define` / Python re-assignment emits `auto v = ...;` once and `v = ...;` thereafter.
  (let loop ((xs stmts) (acc '()))
    (if (null? xs)
        acc
        (loop (cdr xs) (append acc (%msl-emit-stmt (car xs) depth decl-box))))))

(define (%msl-emit-stmt s depth decl-box)
  (let ((ind (%msl-indent depth)))
    (cond
      ((not (pair? s))
       (list (string-append ind (%msl-emit-expr s) ";")))

      ((eq? (car s) 'begin)
       (%msl-emit-stmts (cdr s) depth decl-box))

      ((or (eq? (car s) 'let) (eq? (car s) 'let*))
       (let* ((bindings (cadr s))
              (body (cddr s))
              (inner-box (list (car decl-box)))
              (bind-lines
                (map (lambda (b)
                       (let ((vn (%triton-ident (car b)))
                             (ve (%msl-emit-expr (cadr b))))
                         (set-car! inner-box (cons vn (car inner-box)))
                         (string-append ind "  auto " vn " = " ve ";")))
                     bindings)))
         (append (list (string-append ind "{"))
                 bind-lines
                 (%msl-emit-stmts body (+ depth 1) inner-box)
                 (list (string-append ind "}")))))

      ((eq? (car s) 'define)
       (let ((vn (%triton-ident (cadr s)))
             (ve (%msl-emit-expr (caddr s))))
         (if (member vn (car decl-box))
             (list (string-append ind vn " = " ve ";"))
             (begin
               (set-car! decl-box (cons vn (car decl-box)))
               (list (string-append ind "auto " vn " = " ve ";"))))))

      ((eq? (car s) 'set!)
       (let ((vn (%triton-ident (cadr s)))
             (ve (%msl-emit-expr (caddr s))))
         (if (member vn (car decl-box))
             (list (string-append ind vn " = " ve ";"))
             (begin
               (set-car! decl-box (cons vn (car decl-box)))
               (list (string-append ind "auto " vn " = " ve ";"))))))

      ((eq? (car s) 'when)
       (let ((inner-box (list (car decl-box))))
         (append (list (string-append ind "if (" (%msl-emit-expr (cadr s)) ") {"))
                 (%msl-emit-stmts (cddr s) (+ depth 1) inner-box)
                 (list (string-append ind "}")))))

      ((eq? (car s) 'unless)
       (let ((inner-box (list (car decl-box))))
         (append (list (string-append ind "if (!(" (%msl-emit-expr (cadr s)) ")) {"))
                 (%msl-emit-stmts (cddr s) (+ depth 1) inner-box)
                 (list (string-append ind "}")))))

      ((eq? (car s) 'if)
       (let ((cond-s (%msl-emit-expr (cadr s)))
             (t-box  (list (car decl-box)))
             (f-box  (list (car decl-box))))
         (if (pair? (cdddr s))
             (append (list (string-append ind "if (" cond-s ") {"))
                     (%msl-emit-stmt (caddr s) (+ depth 1) t-box)
                     (list (string-append ind "} else {"))
                     (%msl-emit-stmt (cadddr s) (+ depth 1) f-box)
                     (list (string-append ind "}")))
             (append (list (string-append ind "if (" cond-s ") {"))
                     (%msl-emit-stmt (caddr s) (+ depth 1) t-box)
                     (list (string-append ind "}"))))))

      ((eq? (car s) 'for)
       (let* ((spec  (cadr s))
              (var   (%triton-ident (car spec)))
              (rargs (cdr spec))
              (start (if (>= (length rargs) 2) (%msl-emit-expr (car rargs)) "0"))
              (end   (if (>= (length rargs) 2) (%msl-emit-expr (cadr rargs)) (%msl-emit-expr (car rargs))))
              (step  (if (>= (length rargs) 3) (%msl-emit-expr (caddr rargs)) "1"))
              (inner-box (list (cons var (car decl-box)))))
         (append (list (format "~afor (int ~a = ~a; ~a < ~a; ~a += ~a) {"
                               ind var start var end var step))
                 (%msl-emit-stmts (cddr s) (+ depth 1) inner-box)
                 (list (string-append ind "}")))))

      ((eq? (car s) 'while)
       (let ((inner-box (list (car decl-box))))
         (append (list (string-append ind "while (" (%msl-emit-expr (cadr s)) ") {"))
                 (%msl-emit-stmts (cddr s) (+ depth 1) inner-box)
                 (list (string-append ind "}")))))

      (else
       (list (string-append ind (%msl-emit-expr s) ";"))))))

(define (%msl-str-contains? hay needle)
  (let ((hn (string-length hay))
        (nn (string-length needle)))
    (let lp ((i 0))
      (cond ((> (+ i nn) hn) #f)
            ((string=? (substring hay i (+ i nn)) needle) #t)
            (else (lp (+ i 1)))))))

(define (triton-dsl->metal kernel-name body-forms sig-alist ce-alist num-warps)
  "Compile a homoiconic S-expression Triton kernel specialized for `(sig-alist, ce-alist, num-warps)`
into `(list msl-source tg-size arg-kinds-json-list)`. Zero Python!"
  (let* ((kname   (%triton-ident kernel-name))
         (tg-size (%msl-choose-tg-size ce-alist num-warps))
         (ce-defs (map %msl-constexpr-cpp-line ce-alist))
         (buf-params
           (let loop ((xs sig-alist) (idx 0) (acc '()))
             (if (null? xs)
                 (reverse acc)
                 (let* ((nm (caar xs))
                        (ty (cdar xs))
                        (is-ptr (and (> (string-length ty) 0) (eq? (string-ref ty 0) #\*)))
                        (decl (if is-ptr
                                  (format "    device ~a* ~a [[buffer(~a)]]" (%msl-storage-type ty) nm idx)
                                  (format "    constant ~a& ~a [[buffer(~a)]]" (%msl-scalar-type ty) nm idx))))
                   (loop (cdr xs) (+ idx 1) (cons decl acc))))))
         (sys-params
           (list "    uint3 _lt_tgid [[threadgroup_position_in_grid]]"
                 "    uint _lt_tid [[thread_index_in_threadgroup]]"
                 "    uint _lt_simd_lane [[thread_index_in_simdgroup]]"
                 "    uint _lt_simd_id [[simdgroup_index_in_threadgroup]]"))
         (all-params (string-join (append buf-params sys-params) ",\n"))
         (init-decls (map car sig-alist))
         (body-lines (%msl-emit-stmts body-forms 1 (list init-decls)))
         (body-str   (string-join body-lines "\n"))
         (needs-red? (%msl-str-contains? body-str "_lt_red_buf"))
         (needs-sh?  (%msl-str-contains? body-str "_lt_sh_bytes"))
         (arg-kinds  (map (lambda (kv) (%msl-arg-kind-str (cdr kv))) sig-alist))
         (msl-src
           (string-append
             (%triton-msl-preamble tg-size)
             (string-join ce-defs "\n")
             (if (null? ce-defs) "" "\n\n")
             (format "kernel void ~a(\n~a) {\n" kname all-params)
             (if needs-red? "  threadgroup float _lt_red_buf[32];\n" "")
             (if needs-sh?  "  threadgroup char _lt_sh_bytes[2048];\n" "")
             "  (void)_lt_tgid; (void)_lt_tid; (void)_lt_simd_lane; (void)_lt_simd_id;\n"
             body-str
             "\n}\n")))
    (list msl-src tg-size arg-kinds)))

;; ==================== Direct SSA Fused Tape -> S-Expression AST ====================
;; Converts `(define-triton-fused ...)` / `triton-map` / `triton-fuse` SSA tapes directly
;; into `define-triton` S-expressions so `triton-dsl->metal` compiles them in pure Scheme!

(define (%triton-fuse-step->sexpr step)
  (let* ((id   (string->symbol (car step)))
         (op   (cadr step))
         (args (map (lambda (a)
                      (if (eq? op 'const)
                          (string->number a)
                          (let ((n (string->number a)))
                            (if n n (string->symbol a)))))
                    (cddr step)))
         (rhs
           (cond
             ((eq? op 'const)      (car args))
             ((eq? op '+)          (list '+ (car args) (cadr args)))
             ((eq? op '-)          (list '- (car args) (cadr args)))
             ((eq? op '*)          (list '* (car args) (cadr args)))
             ((eq? op '/)          (list '/ (car args) (cadr args)))
             ((eq? op 'neg)        (list '- (car args)))
             ((eq? op 'square)     (list '* (car args) (car args)))
             ((eq? op 'exp)        (list 'tl-exp (car args)))
             ((eq? op 'log)        (list 'tl-log (car args)))
             ((eq? op 'sqrt)       (list 'tl-sqrt (car args)))
             ((eq? op 'rsqrt)      (list 'tl-rsqrt (car args)))
             ((eq? op 'abs)        (list 'tl-abs (car args)))
             ((eq? op 'sin)        (list 'tl-sin (car args)))
             ((eq? op 'cos)        (list 'tl-cos (car args)))
             ((eq? op 'tanh)       (list 'tl-tanh (car args)))
             ((eq? op 'sigmoid)    (list 'tl-sigmoid (car args)))
             ((eq? op 'relu)       (list 'tl-relu (car args)))
             ((eq? op 'leaky-relu) (list 'tl-where (list '> (car args) 0.0) (car args) (list '* (car args) (cadr args))))
             ((eq? op 'silu)       (list 'tl-silu (car args)))
             ((eq? op 'gelu)       (list 'tl-gelu (car args)))
             ((eq? op 'softplus)   (list 'tl-softplus (car args)))
             ((eq? op 'pow-const)
              (let ((x (car args)) (p (cadr args)))
                (cond ((= p 2.0)  (list '* x x))
                      ((= p 3.0)  (list '* x (list '* x x)))
                      ((= p 0.5)  (list 'tl-sqrt x))
                      ((= p -0.5) (list 'tl-rsqrt x))
                      (else       (list 'tl-pow x p)))))
             ((eq? op 'pow)        (list 'tl-pow (car args) (cadr args)))
             ((eq? op 'maximum)    (list 'tl-maximum (car args) (cadr args)))
             ((eq? op 'minimum)    (list 'tl-minimum (car args) (cadr args)))
             ((eq? op 'clamp)      (list 'tl-minimum (list 'tl-maximum (car args) (cadr args)) (caddr args)))
             (else (error "triton(mps) fused: unknown SSA op" op)))))
    (list 'define id rhs)))

(define (%triton-fuse-bwd-step->sexprs step)
  (let* ((id-str (car step))
         (id     (string->symbol id-str))
         (op     (cadr step))
         (raw-a  (cddr step))
         (g      (string->symbol (string-append "_g" id-str))))
    (define (sym s) (string->symbol s))
    (define (acc var-str expr)
      (let ((gv (string->symbol (string-append "_g" var-str))))
        (list 'set! gv (list '+ gv expr))))
    (cond
      ((eq? op 'const) '())
      ((eq? op '+)
       (list (acc (car raw-a) g)
             (acc (cadr raw-a) g)))
      ((eq? op '-)
       (list (acc (car raw-a) g)
             (acc (cadr raw-a) (list '- g))))
      ((eq? op '*)
       (list (acc (car raw-a) (list '* g (sym (cadr raw-a))))
             (acc (cadr raw-a) (list '* g (sym (car raw-a))))))
      ((eq? op '/)
       (let ((a (sym (car raw-a))) (b (sym (cadr raw-a))))
         (list (acc (car raw-a) (list '/ g b))
               (acc (cadr raw-a) (list '- (list '/ (list '* g a) (list '* b b)))))))
      ((eq? op 'neg)
       (list (acc (car raw-a) (list '- g))))
      ((eq? op 'square)
       (list (acc (car raw-a) (list '* g (list '* 2.0 (sym (car raw-a)))))))
      ((eq? op 'exp)
       (list (acc (car raw-a) (list '* g id))))
      ((eq? op 'log)
       (list (acc (car raw-a) (list '/ g (sym (car raw-a))))))
      ((eq? op 'sqrt)
       (list (acc (car raw-a) (list '/ g (list '* 2.0 id)))))
      ((eq? op 'rsqrt)
       (list (acc (car raw-a) (list '* -0.5 (list '* g (list '* id (list '* id id)))))))
      ((eq? op 'abs)
       (list (acc (car raw-a) (list 'tl-where (list '>= (sym (car raw-a)) 0.0) g (list '- g)))))
      ((eq? op 'sin)
       (list (acc (car raw-a) (list '* g (list 'tl-cos (sym (car raw-a)))))))
      ((eq? op 'cos)
       (list (acc (car raw-a) (list '- (list '* g (list 'tl-sin (sym (car raw-a))))))))
      ((eq? op 'tanh)
       (list (acc (car raw-a) (list '* g (list '- 1.0 (list '* id id))))))
      ((eq? op 'sigmoid)
       (list (acc (car raw-a) (list '* g (list '* id (list '- 1.0 id))))))
      ((eq? op 'relu)
       (list (acc (car raw-a) (list 'tl-where (list '> (sym (car raw-a)) 0.0) g 0.0))))
      ((eq? op 'leaky-relu)
       (let ((x (sym (car raw-a))) (s (sym (cadr raw-a))))
         (list (acc (car raw-a)  (list 'tl-where (list '> x 0.0) g (list '* g s)))
               (acc (cadr raw-a) (list 'tl-where (list '> x 0.0) 0.0 (list '* g x))))))
      ((eq? op 'silu)
       (let ((x (sym (car raw-a)))
             (sg (sym (string-append "_sig_" id-str))))
         (list (list 'define sg (list 'tl-sigmoid x))
               (acc (car raw-a) (list '* g (list '* sg (list '+ 1.0 (list '* x (list '- 1.0 sg)))))))))
      ((eq? op 'gelu)
       (let ((x   (sym (car raw-a)))
             (cdf (sym (string-append "_cdf_" id-str)))
             (pdf (sym (string-append "_pdf_" id-str))))
         (list (list 'define cdf (list '* 0.5 (list '+ 1.0 (list 'tl-erf (list '* x 0.70710678)))))
               (list 'define pdf (list '* 0.39894228 (list 'tl-exp (list '* -0.5 (list '* x x)))))
               (acc (car raw-a) (list '* g (list '+ cdf (list '* x pdf)))))))
      ((eq? op 'softplus)
       (list (acc (car raw-a) (list '* g (list 'tl-sigmoid (sym (car raw-a)))))))
      ((eq? op 'pow-const)
       (let ((x (sym (car raw-a)))
             (p (string->number (cadr raw-a))))
         (cond ((= p 2.0)  (list (acc (car raw-a) (list '* g (list '* 2.0 x)))))
               ((= p 3.0)  (list (acc (car raw-a) (list '* g (list '* 3.0 (list '* x x))))))
               ((= p 0.5)  (list (acc (car raw-a) (list '/ g (list '* 2.0 id)))))
               ((= p -0.5) (list (acc (car raw-a) (list '* -0.5 (list '* g (list '* id (list '* id id)))))))
               (else       (list (acc (car raw-a) (list '/ (list '* g (list '* p id)) (list '+ x 1e-30))))))))
      ((eq? op 'pow)
       (let ((a (sym (car raw-a))) (b (sym (cadr raw-a))))
         (list (acc (car raw-a)  (list '/ (list '* g (list '* b id)) (list '+ a 1e-30)))
               (acc (cadr raw-a) (list '* g (list '* id (list 'tl-log (list '+ (list 'tl-abs a) 1e-30))))))))
      ((eq? op 'maximum)
       (let ((a (sym (car raw-a))) (b (sym (cadr raw-a))))
         (list (acc (car raw-a)  (list 'tl-where (list '>= a b) g 0.0))
               (acc (cadr raw-a) (list 'tl-where (list '> b a) g 0.0)))))
      ((eq? op 'minimum)
       (let ((a (sym (car raw-a))) (b (sym (cadr raw-a))))
         (list (acc (car raw-a)  (list 'tl-where (list '<= a b) g 0.0))
               (acc (cadr raw-a) (list 'tl-where (list '< b a) g 0.0)))))
      ((eq? op 'clamp)
       (let ((x (sym (car raw-a))) (lo (sym (cadr raw-a))) (hi (sym (caddr raw-a))))
         (list (acc (car raw-a)
                    (list 'tl-where (list '& (list '>= x lo) (list '<= x hi)) g 0.0)))))
      (else (error "triton(mps) fused: backward not implemented for op" op)))))

(define (triton-fused-sexpr-bodies params expr modes)
  "Build `(list fwd-body-forms bwd-body-forms)` S-expression ASTs for `triton-dsl->metal`."
  (let* ((has-row? (any (lambda (m) (eq? m 'row)) modes))
         (built    (%triton-fuse-build-tape expr params))
         (tape     (car built))
         (out-str  (cadr built))
         (out-sym  (string->symbol out-str))
         (in-arg-syms
           (map (lambda (p m)
                  (string->symbol
                    (if (eq? m 'scalar)
                        (string-append (%triton-ident p) "_val")
                        (string-append (%triton-ident p) "_ptr"))))
                params modes))
         (in-var-strs (map (lambda (p) (string-append "_in_" (%triton-ident p))) params))
         (tensor-param-pairs
           (let loop ((ps params) (ms modes) (vs in-var-strs) (acc '()))
             (if (null? ps)
                 (reverse acc)
                 (if (eq? (car ms) 'scalar)
                     (loop (cdr ps) (cdr ms) (cdr vs) acc)
                     (loop (cdr ps) (cdr ms) (cdr vs)
                           (cons (list (car ps) (car ms) (car vs)
                                       (string->symbol (string-append "grad_" (%triton-ident (car ps)) "_ptr")))
                                 acc))))))
         (hdr-stmts
           (append
             (list '(define pid (tl-program-id 0))
                   '(define offs (+ (* pid BLOCK) (tl-arange 0 BLOCK)))
                   '(define mask (< offs n_elements)))
             (if has-row? (list '(define col_offs (% offs n_cols))) '())))
         (load-stmts
           (map (lambda (v-str arg-sym m)
                  (let ((vs (string->symbol v-str)))
                    (cond
                      ((eq? m 'scalar)
                       `(define ,vs (+ ,arg-sym (tl-zeros (tuple BLOCK) 'dtype tl-float32))))
                      ((eq? m 'row)
                       `(define ,vs (tl-cast (tl-load (+ ,arg-sym col_offs) 'mask mask 'other 0.0) tl-float32)))
                      (else
                       `(define ,vs (tl-cast (tl-load (+ ,arg-sym offs) 'mask mask 'other 0.0) tl-float32))))))
                in-var-strs in-arg-syms modes))
         (fwd-steps (map %triton-fuse-step->sexpr tape))
         (fwd-body
           (append hdr-stmts load-stmts fwd-steps
                   (list `(tl-store (+ out_ptr offs)
                                    (tl-cast ,out-sym (attr (attr out_ptr dtype) element_ty))
                                    'mask mask))))
         (all-adj-strs (append in-var-strs (map car tape)))
         (adj-inits
           (map (lambda (v-str)
                  (let ((gv (string->symbol (string-append "_g" v-str))))
                    (if (string=? v-str out-str)
                        `(define ,gv _g_out)
                        `(define ,gv (tl-zeros (tuple BLOCK) 'dtype tl-float32)))))
                all-adj-strs))
         (bwd-steps
           (let loop ((rs (reverse tape)) (acc '()))
             (if (null? rs)
                 acc
                 (loop (cdr rs) (append acc (%triton-fuse-bwd-step->sexprs (car rs)))))))
         (store-grads
           (map (lambda (tp)
                  (let ((m  (list-ref tp 1))
                        (gv (string->symbol (string-append "_g" (list-ref tp 2))))
                        (gp (list-ref tp 3)))
                    (if (eq? m 'row)
                        `(tl-atomic-add (+ ,gp col_offs) ,gv 'mask mask)
                        `(tl-store (+ ,gp offs)
                                   (tl-cast ,gv (attr (attr ,gp dtype) element_ty))
                                   'mask mask))))
                tensor-param-pairs))
         (bwd-body
           (append hdr-stmts
                   (list '(define _g_out (tl-cast (tl-load (+ grad_out_ptr offs) 'mask mask 'other 0.0) tl-float32)))
                   load-stmts
                   fwd-steps
                   adj-inits
                   bwd-steps
                   store-grads)))
    (list fwd-body bwd-body)))
