;; ============================================================================
;; lib/nnlib/hub.scm — Native Safetensors Reader & Hugging Face Model Hub Loader
;; ============================================================================
;;
;; Loads pre-trained `.safetensors` checkpoints directly from Hugging Face Hub
;; (e.g. `timm/resnet18.a1_in1k`, `timm/convnext_tiny.fb_in22k_ft_in1k`,
;; `timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k`, ...) into LiTorch's built-in
;; `nnlib` vision architectures — using a zero-dependency C++17 `.safetensors`
;; reader!
;;
;; Quick start:
;;   (import "nnlib")
;;   (define net (hf-load-pretrained 'resnet18 'device 'xpu))
;;   (define cnx (hf-load-pretrained 'convnext-tiny 'device 'xpu))
;;   (define vit (hf-load-pretrained 'vit-tiny 'device 'xpu))
;;
;;   ;; Or load any .safetensors file directly into a Scheme dict of tensors:
;;   (define sd (safetensors-load "/path/to/model.safetensors"))

;; ==================== Native C++17 Safetensors Reader ====================

(define-native-module
  (c-include "<cmath>")
  (c-include "<filesystem>")
  (c-include "<limits>")
  ((%st-open-and-keys (path string) -> string)
   "Internal C++17 safetensors header parser: opens file, caches header metadata, returns handle + keys."
   (c-inline
     "[&]() -> std::string {
       // Pure C++17 safetensors loader (no external JSON or safetensors libs needed)
       struct STMeta {
           std::string dtype;
           std::vector<int64_t> shape;
           uint64_t start = 0;
           uint64_t end = 0;
       };
       struct STFile {
           std::string path;
           uint64_t data_base = 0;
           std::unordered_map<std::string, STMeta> entries;
           std::vector<std::string> keys;
       };
       // Shared handle table via pointer stored in hex at start of returned string is not needed;
       // instead we parse header fast (takes <1 ms) directly when loading, OR cache by path!
       // Here we return newline-separated keys.
       std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
       if (!f) throw litorch::LispError(\"safetensors: cannot open file: \" + v_path);
       uint64_t hlen = 0;
       if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (1ULL << 28)) {
           std::fclose(f);
           throw litorch::LispError(\"safetensors: invalid header length in \" + v_path);
       }
       std::string hdr(hlen, '\\0');
       if (std::fread(&hdr[0], 1, hlen, f) != hlen) {
           std::fclose(f);
           throw litorch::LispError(\"safetensors: truncated JSON header in \" + v_path);
       }
       std::fclose(f);

       // Minimal recursive-descent parser for safetensors header JSON
       size_t pos = 0;
       auto skip_ws = [&]() {
           while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\\t' || hdr[pos] == '\\n' || hdr[pos] == '\\r')) ++pos;
       };
       auto parse_str = [&]() -> std::string {
           skip_ws();
           if (pos >= hdr.size() || hdr[pos] != '\"') throw litorch::LispError(\"safetensors: expected JSON string\");
           ++pos;
           std::string out;
           while (pos < hdr.size() && hdr[pos] != '\"') {
               if (hdr[pos] == '\\\\' && pos + 1 < hdr.size()) {
                   ++pos;
                   char c = hdr[pos++];
                   if (c == 'n') out.push_back('\\n');
                   else if (c == 't') out.push_back('\\t');
                   else if (c == 'r') out.push_back('\\r');
                   else out.push_back(c);
               } else {
                   out.push_back(hdr[pos++]);
               }
           }
           if (pos >= hdr.size()) throw litorch::LispError(\"safetensors: unterminated string\");
           ++pos;
           return out;
       };
       std::function<void()> skip_val = [&]() {
           skip_ws();
           if (pos >= hdr.size()) return;
           char c = hdr[pos];
           if (c == '\"') { (void)parse_str(); }
           else if (c == '{') {
               ++pos; skip_ws();
               if (pos < hdr.size() && hdr[pos] == '}') { ++pos; return; }
               while (pos < hdr.size()) {
                   (void)parse_str();
                   skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
                   skip_val();
                   skip_ws();
                   if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
                   if (pos < hdr.size() && hdr[pos] == '}') { ++pos; break; }
                   break;
               }
           } else if (c == '[') {
               ++pos; skip_ws();
               if (pos < hdr.size() && hdr[pos] == ']') { ++pos; return; }
               while (pos < hdr.size()) {
                   skip_val();
                   skip_ws();
                   if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
                   if (pos < hdr.size() && hdr[pos] == ']') { ++pos; break; }
                   break;
               }
           } else {
               while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']' &&
                      hdr[pos] != ' ' && hdr[pos] != '\\n' && hdr[pos] != '\\r' && hdr[pos] != '\\t') ++pos;
           }
       };

       skip_ws();
       if (pos >= hdr.size() || hdr[pos] != '{') throw litorch::LispError(\"safetensors: header must be JSON object\");
       ++pos;
       std::string keys_out;
       skip_ws();
       while (pos < hdr.size() && hdr[pos] != '}') {
           std::string k = parse_str();
           skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
           skip_val();
           if (k != \"__metadata__\") {
               if (!keys_out.empty()) keys_out.push_back('\\n');
               keys_out += k;
           }
           skip_ws();
           if (pos < hdr.size() && hdr[pos] == ',') { ++pos; skip_ws(); }
       }
       return keys_out;
     }()"))

  ((%st-read-tensor (path string) (key string) -> tensor)
   "Internal C++17 safetensors tensor reader: caches parsed header per path and reads `key` directly into torch::Tensor."
   (c-inline
     "[&]() -> torch::Tensor {
       struct STMeta {
           std::string dtype;
           std::vector<int64_t> shape;
           uint64_t start = 0;
           uint64_t end = 0;
       };
       struct STHeaderCache {
           uint64_t data_base = 0;
           uint64_t file_size = 0;
           int64_t mtime_tick = 0;
           std::unordered_map<std::string, STMeta> entries;
       };
       static std::unordered_map<std::string, STHeaderCache> cache;

       uint64_t cur_sz = 0;
       int64_t cur_mt = 0;
       {
           std::error_code ec;
           cur_sz = uint64_t(std::filesystem::file_size(v_path, ec));
           auto wt = std::filesystem::last_write_time(v_path, ec);
           if (!ec) cur_mt = wt.time_since_epoch().count();
       }

       auto itc = cache.find(v_path);
       if (itc != cache.end() && (itc->second.file_size != cur_sz || itc->second.mtime_tick != cur_mt)) {
           cache.erase(itc);
           itc = cache.end();
       }
       if (itc == cache.end()) {
           std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
           if (!f) throw litorch::LispError(\"safetensors: cannot open file: \" + v_path);
           uint64_t hlen = 0;
           if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (1ULL << 28)) {
               std::fclose(f);
               throw litorch::LispError(\"safetensors: invalid header length in \" + v_path);
           }
           std::string hdr(hlen, '\\0');
           if (std::fread(&hdr[0], 1, hlen, f) != hlen) {
               std::fclose(f);
               throw litorch::LispError(\"safetensors: truncated JSON header in \" + v_path);
           }
           std::fclose(f);

           STHeaderCache hc;
           hc.data_base = 8ULL + hlen;
           hc.file_size = cur_sz;
           hc.mtime_tick = cur_mt;

           size_t pos = 0;
           auto skip_ws = [&]() {
               while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\\t' || hdr[pos] == '\\n' || hdr[pos] == '\\r')) ++pos;
           };
           auto parse_str = [&]() -> std::string {
               skip_ws();
               if (pos >= hdr.size() || hdr[pos] != '\"') throw litorch::LispError(\"safetensors: expected JSON string\");
               ++pos;
               std::string out;
               while (pos < hdr.size() && hdr[pos] != '\"') {
                   if (hdr[pos] == '\\\\' && pos + 1 < hdr.size()) {
                       ++pos;
                       char c = hdr[pos++];
                       if (c == 'n') out.push_back('\\n');
                       else if (c == 't') out.push_back('\\t');
                       else if (c == 'r') out.push_back('\\r');
                       else out.push_back(c);
                   } else {
                       out.push_back(hdr[pos++]);
                   }
               }
               ++pos;
               return out;
           };
           auto parse_u64 = [&]() -> uint64_t {
               skip_ws();
               uint64_t v = 0;
               while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
                   v = v * 10ULL + uint64_t(hdr[pos] - '0');
                   ++pos;
               }
               return v;
           };
           std::function<void()> skip_val = [&]() {
               skip_ws();
               if (pos >= hdr.size()) return;
               char c = hdr[pos];
               if (c == '\"') { (void)parse_str(); }
               else if (c == '{') {
                   ++pos; skip_ws();
                   while (pos < hdr.size() && hdr[pos] != '}') {
                       (void)parse_str(); skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
                       skip_val(); skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
                   }
                   if (pos < hdr.size()) ++pos;
               } else if (c == '[') {
                   ++pos; skip_ws();
                   while (pos < hdr.size() && hdr[pos] != ']') {
                       skip_val(); skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
                   }
                   if (pos < hdr.size()) ++pos;
               } else {
                   while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']' &&
                          hdr[pos] != ' ' && hdr[pos] != '\\n' && hdr[pos] != '\\r' && hdr[pos] != '\\t') ++pos;
               }
           };

           skip_ws(); ++pos; skip_ws();
           while (pos < hdr.size() && hdr[pos] != '}') {
               std::string k = parse_str();
               skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
               skip_ws();
               if (k == \"__metadata__\") {
                   skip_val();
               } else {
                   STMeta m;
                   if (pos >= hdr.size() || hdr[pos] != '{') throw litorch::LispError(\"safetensors: expected entry object\");
                   ++pos; skip_ws();
                   while (pos < hdr.size() && hdr[pos] != '}') {
                       std::string fk = parse_str();
                       skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
                       skip_ws();
                       if (fk == \"dtype\") {
                           m.dtype = parse_str();
                       } else if (fk == \"shape\") {
                           ++pos; skip_ws();
                           while (pos < hdr.size() && hdr[pos] != ']') {
                               m.shape.push_back(int64_t(parse_u64()));
                               skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
                           }
                           ++pos;
                       } else if (fk == \"data_offsets\") {
                           ++pos; skip_ws();
                           m.start = parse_u64();
                           skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
                           m.end = parse_u64();
                           skip_ws(); if (pos < hdr.size() && hdr[pos] == ']') ++pos;
                       } else {
                           skip_val();
                       }
                       skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
                   }
                   if (pos < hdr.size()) ++pos;
                   hc.entries[k] = std::move(m);
               }
               skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
           }
           itc = cache.emplace(v_path, std::move(hc)).first;
       }

       const STHeaderCache& hc = itc->second;
       auto ite = hc.entries.find(v_key);
       if (ite == hc.entries.end()) {
           throw litorch::LispError(\"safetensors: tensor key not found: \" + v_key);
       }
       const STMeta& m = ite->second;
       if (m.dtype == \"F8_E4M3\" || m.dtype == \"F8_E5M2\") {
           bool is_e4m3 = (m.dtype == \"F8_E4M3\");
           static float lut_e4m3[256];
           static float lut_e5m2[256];
           static bool lut_ready = false;
           if (!lut_ready) {
               for (int b = 0; b < 256; ++b) {
                   float sign = (b & 0x80) ? -1.0f : 1.0f;
                   // OCP FP8 E4M3FN (bias=7, 0x7F/0xFF=NaN, no inf)
                   int e4 = (b >> 3) & 0xF;
                   int m3 = b & 0x7;
                   if (e4 == 0) {
                       lut_e4m3[b] = (m3 == 0) ? (sign * 0.0f) : (sign * std::ldexp(float(m3), -9));
                   } else if (e4 == 15 && m3 == 7) {
                       lut_e4m3[b] = std::numeric_limits<float>::quiet_NaN();
                   } else {
                       lut_e4m3[b] = sign * std::ldexp(1.0f + float(m3) * 0.125f, e4 - 7);
                   }
                   // IEEE/OCP FP8 E5M2 (bias=15)
                   int e5 = (b >> 2) & 0x1F;
                   int m2 = b & 0x3;
                   if (e5 == 0) {
                       lut_e5m2[b] = (m2 == 0) ? (sign * 0.0f) : (sign * std::ldexp(float(m2), -16));
                   } else if (e5 == 31) {
                       lut_e5m2[b] = (m2 == 0) ? (sign * std::numeric_limits<float>::infinity())
                                               : std::numeric_limits<float>::quiet_NaN();
                   } else {
                       lut_e5m2[b] = sign * std::ldexp(1.0f + float(m2) * 0.25f, e5 - 15);
                   }
               }
               lut_ready = true;
           }
           uint64_t nbytes = m.end - m.start;
           auto t = torch::empty(m.shape, torch::TensorOptions().dtype(torch::kFloat32));
           uint64_t numel = uint64_t(t.numel());
           if (nbytes != numel) {
               throw litorch::LispError(\"safetensors: byte size mismatch for FP8 tensor \" + v_key);
           }
           if (nbytes > 0) {
               std::vector<uint8_t> raw(static_cast<size_t>(nbytes));
               std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
               if (!f) throw litorch::LispError(\"safetensors: cannot open file: \" + v_path);
               #if defined(_WIN32)
               if (::_fseeki64(f, static_cast<__int64>(hc.data_base + m.start), SEEK_SET) != 0 ||
#else
               if (::fseeko(f, off_t(hc.data_base + m.start), SEEK_SET) != 0 ||
#endif
                   std::fread(raw.data(), 1, size_t(nbytes), f) != size_t(nbytes)) {
                   std::fclose(f);
                   throw litorch::LispError(\"safetensors: read error for FP8 tensor \" + v_key);
               }
               std::fclose(f);
               const float* lut = is_e4m3 ? lut_e4m3 : lut_e5m2;
               float* dst = t.data_ptr<float>();
               for (uint64_t i = 0; i < numel; ++i) {
                   dst[i] = lut[raw[size_t(i)]];
               }
           }
           return t;
       }
       torch::ScalarType st = torch::kFloat32;
       if      (m.dtype == \"F32\")  st = torch::kFloat32;
       else if (m.dtype == \"F64\")  st = torch::kFloat64;
       else if (m.dtype == \"F16\")  st = torch::kFloat16;
       else if (m.dtype == \"BF16\") st = torch::kBFloat16;
       else if (m.dtype == \"I64\")  st = torch::kInt64;
       else if (m.dtype == \"I32\")  st = torch::kInt32;
       else if (m.dtype == \"I16\")  st = torch::kInt16;
       else if (m.dtype == \"I8\")   st = torch::kInt8;
       else if (m.dtype == \"U8\")   st = torch::kUInt8;
       else if (m.dtype == \"BOOL\") st = torch::kBool;
       else throw litorch::LispError(\"safetensors: unsupported dtype: \" + m.dtype);

       uint64_t nbytes = m.end - m.start;
       auto t = torch::empty(m.shape, torch::TensorOptions().dtype(st));
       uint64_t expected = uint64_t(t.numel()) * uint64_t(t.element_size());
       if (nbytes != expected) {
           throw litorch::LispError(\"safetensors: byte size mismatch for \" + v_key);
       }
       if (nbytes > 0) {
           std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
           if (!f) throw litorch::LispError(\"safetensors: cannot open file: \" + v_path);
           #if defined(_WIN32)
               if (::_fseeki64(f, static_cast<__int64>(hc.data_base + m.start), SEEK_SET) != 0 ||
#else
               if (::fseeko(f, off_t(hc.data_base + m.start), SEEK_SET) != 0 ||
#endif
               std::fread(t.data_ptr(), 1, size_t(nbytes), f) != size_t(nbytes)) {
               std::fclose(f);
               throw litorch::LispError(\"safetensors: read error for tensor \" + v_key);
           }
           std::fclose(f);
       }
       return t;
     }()"))

  ((%st-write-op (op int64) (path string) (key string) (t tensor) -> int64)
   "Internal C++17 safetensors writer: op=0 begin(path, meta_json), op=1 add(path, key, tensor), op=2 finish(path)."
   (c-inline
     "[&]() -> int64_t {
       struct STWriteBuf {
           std::string meta_json;
           std::vector<std::pair<std::string, torch::Tensor>> items;
       };
       static std::unordered_map<std::string, STWriteBuf> bufs;
       auto json_esc = [](const std::string& s) -> std::string {
           std::string out;
           out.reserve(s.size() + 2);
           out.push_back('\"');
           for (unsigned char c : s) {
               if (c == '\"') out += \"\\\\\\\"\";
               else if (c == '\\\\') out += \"\\\\\\\\\";
               else if (c == '\\n') out += \"\\\\n\";
               else if (c == '\\r') out += \"\\\\r\";
               else if (c == '\\t') out += \"\\\\t\";
               else out.push_back(char(c));
           }
           out.push_back('\"');
           return out;
       };
       auto st_dtype = [](torch::ScalarType st) -> const char* {
           switch (st) {
               case torch::kFloat32:  return \"F32\";
               case torch::kFloat64:  return \"F64\";
               case torch::kFloat16:  return \"F16\";
               case torch::kBFloat16: return \"BF16\";
               case torch::kInt64:    return \"I64\";
               case torch::kInt32:    return \"I32\";
               case torch::kInt16:    return \"I16\";
               case torch::kInt8:     return \"I8\";
               case torch::kUInt8:    return \"U8\";
               case torch::kBool:     return \"BOOL\";
               default:
                   throw litorch::LispError(\"safetensors-save: unsupported tensor dtype\");
           }
       };
       if (v_op == 0) {
           STWriteBuf wb;
           wb.meta_json = v_key;
           bufs[v_path] = std::move(wb);
           return 0;
       }
       auto it = bufs.find(v_path);
       if (it == bufs.end()) {
           throw litorch::LispError(\"safetensors-save: writer not initialized for \" + v_path);
       }
       if (v_op == 1) {
           it->second.items.emplace_back(v_key, v_t.detach().cpu().contiguous());
           return int64_t(it->second.items.size());
       }
       if (v_op == 2) {
           STWriteBuf wb = std::move(it->second);
           bufs.erase(it);
           std::sort(wb.items.begin(), wb.items.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
           std::string hdr = \"{\";
           bool first = true;
           if (!wb.meta_json.empty()) {
               hdr += \"\\\"__metadata__\\\":\" + wb.meta_json;
               first = false;
           }
           uint64_t off = 0;
           for (const auto& kv : wb.items) {
               const auto& ten = kv.second;
               uint64_t nbytes = uint64_t(ten.numel()) * uint64_t(ten.element_size());
               if (!first) hdr.push_back(',');
               first = false;
               hdr += json_esc(kv.first) + \":{\\\"dtype\\\":\\\"\" + st_dtype(ten.scalar_type()) + \"\\\",\\\"shape\\\":[\";
               for (int64_t d = 0; d < ten.dim(); ++d) {
                   if (d > 0) hdr.push_back(',');
                   hdr += std::to_string(ten.size(d));
               }
               hdr += \"],\\\"data_offsets\\\":[\" + std::to_string(off) + \",\" + std::to_string(off + nbytes) + \"]}\";
               off += nbytes;
           }
           hdr.push_back('}');
           std::string tmp_path = v_path + \".tmp\";
           std::FILE* f = std::fopen(tmp_path.c_str(), \"wb\");
           if (!f) throw litorch::LispError(\"safetensors-save: cannot open file for writing: \" + v_path);
           uint64_t hlen = uint64_t(hdr.size());
           bool ok = (std::fwrite(&hlen, 8, 1, f) == 1) &&
                     (std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size());
           for (const auto& kv : wb.items) {
               if (!ok) break;
               const auto& ten = kv.second;
               uint64_t nbytes = uint64_t(ten.numel()) * uint64_t(ten.element_size());
               if (nbytes > 0) {
                   ok = (std::fwrite(ten.data_ptr(), 1, size_t(nbytes), f) == size_t(nbytes));
               }
           }
           if (std::fclose(f) != 0) ok = false;
           if (!ok) {
               std::remove(tmp_path.c_str());
               throw litorch::LispError(\"safetensors-save: write error for \" + v_path);
           }
           std::error_code ec;
           std::filesystem::rename(tmp_path, v_path, ec);
           if (ec) {
               std::remove(tmp_path.c_str());
               throw litorch::LispError(\"safetensors-save: failed to rename temp file to \" + v_path);
           }
           return int64_t(wb.items.size());
       }
       throw litorch::LispError(\"safetensors-save: unknown op\");
     }()"))

  ((%st-read-metadata (path string) -> string)
   "Internal C++17 safetensors `__metadata__` reader returning newline-separated `key\\tvalue` pairs."
   (c-inline
     "[&]() -> std::string {
       std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
       if (!f) throw litorch::LispError(\"safetensors: cannot open file: \" + v_path);
       uint64_t hlen = 0;
       if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (1ULL << 28)) {
           std::fclose(f);
           throw litorch::LispError(\"safetensors: invalid header length in \" + v_path);
       }
       std::string hdr(hlen, '\\0');
       if (std::fread(&hdr[0], 1, hlen, f) != hlen) {
           std::fclose(f);
           throw litorch::LispError(\"safetensors: truncated JSON header in \" + v_path);
       }
       std::fclose(f);
       size_t pos = 0;
       auto skip_ws = [&]() {
           while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\\t' || hdr[pos] == '\\n' || hdr[pos] == '\\r')) ++pos;
       };
       auto parse_str = [&]() -> std::string {
           skip_ws();
           if (pos >= hdr.size() || hdr[pos] != '\"') throw litorch::LispError(\"safetensors: expected JSON string\");
           ++pos;
           std::string out;
           while (pos < hdr.size() && hdr[pos] != '\"') {
               if (hdr[pos] == '\\\\' && pos + 1 < hdr.size()) {
                   ++pos;
                   char c = hdr[pos++];
                   if (c == 'n') out.push_back('\\n');
                   else if (c == 't') out.push_back('\\t');
                   else if (c == 'r') out.push_back('\\r');
                   else out.push_back(c);
               } else {
                   out.push_back(hdr[pos++]);
               }
           }
           if (pos < hdr.size()) ++pos;
           return out;
       };
       std::function<void()> skip_val = [&]() {
           skip_ws();
           if (pos >= hdr.size()) return;
           char c = hdr[pos];
           if (c == '\"') { (void)parse_str(); }
           else if (c == '{') {
               ++pos; skip_ws();
               while (pos < hdr.size() && hdr[pos] != '}') {
                   (void)parse_str(); skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
                   skip_val(); skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
               }
               if (pos < hdr.size()) ++pos;
           } else if (c == '[') {
               ++pos; skip_ws();
               while (pos < hdr.size() && hdr[pos] != ']') {
                   skip_val(); skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
               }
               if (pos < hdr.size()) ++pos;
           } else {
               while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']' &&
                      hdr[pos] != ' ' && hdr[pos] != '\\n' && hdr[pos] != '\\r' && hdr[pos] != '\\t') ++pos;
           }
       };
       skip_ws();
       if (pos >= hdr.size() || hdr[pos] != '{') return \"\";
       ++pos; skip_ws();
       std::string out;
       while (pos < hdr.size() && hdr[pos] != '}') {
           std::string k = parse_str();
           skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
           skip_ws();
           if (k == \"__metadata__\" && pos < hdr.size() && hdr[pos] == '{') {
               ++pos; skip_ws();
               while (pos < hdr.size() && hdr[pos] != '}') {
                   std::string mk = parse_str();
                   skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
                   std::string mv = parse_str();
                   if (!out.empty()) out.push_back('\\n');
                   out += mk + \"\\t\" + mv;
                   skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
               }
               if (pos < hdr.size()) ++pos;
               return out;
           } else {
               skip_val();
           }
           skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos; skip_ws();
       }
       return out;
     }()")))

;; ==================== Public Safetensors API ====================

(define (%hub-split-lines s)
  (let ((n (string-length s)))
    (let loop ((i 0) (start 0) (acc '()))
      (cond
        ((>= i n)
         (let ((tail (if (< start n) (cons (substring s start n) acc) acc)))
           (reverse tail)))
        ((eq? (string-ref s i) #\newline)
         (loop (+ i 1) (+ i 1) (cons (substring s start i) acc)))
        (else (loop (+ i 1) start acc))))))

(define (safetensors-keys path)
  "Return list of all tensor key names stored in `.safetensors` file `path`."
  (let ((raw (%st-open-and-keys path)))
    (if (= (string-length raw) 0) '() (%hub-split-lines raw))))

(define (safetensors-load-tensor path key)
  "Load a single named tensor `key` directly from `.safetensors` file `path`."
  (%st-read-tensor path key))

(define (safetensors-load path . rest)
  "Load all (or optional list of) tensors from `.safetensors` file `path` into a Scheme dict."
  (let ((keys (if (null? rest) (safetensors-keys path) (car rest)))
        (d    (make-dict)))
    (for-each (lambda (k) (dict-set! d k (%st-read-tensor path k))) keys)
    d))

(define (%hub-json-escape-str s)
  (let ((n (string-length s)))
    (let loop ((i 0) (acc (list "\"")))
      (if (>= i n)
          (string-join (reverse (cons "\"" acc)) "")
          (let ((c (string-ref s i)))
            (loop (+ i 1)
                  (cons (cond ((eq? c #\") "\\\"")
                              ((eq? c #\\) "\\\\")
                              ((eq? c #\newline) "\\n")
                              ((eq? c #\return) "\\r")
                              ((eq? c #\tab) "\\t")
                              (else (substring s i (+ i 1))))
                        acc)))))))

(define (%hub-meta->json meta)
  (let ((pairs (cond
                 ((not meta) '())
                 ((dict? meta)
                  (map (lambda (k) (cons k (dict-ref meta k))) (dict-keys meta)))
                 ((list? meta) meta)
                 (else '()))))
    (if (null? pairs)
        ""
        (string-append
          "{"
          (string-join
            (map (lambda (kv)
                   (let ((k (if (symbol? (car kv)) (symbol->string (car kv)) (format "~a" (car kv))))
                         (v (format "~a" (cdr kv))))
                     (string-append (%hub-json-escape-str k) ":" (%hub-json-escape-str v))))
                 pairs)
            ",")
          "}"))))

(define (safetensors-save path tensors . rest)
  "Save a dict (or alist) of `name -> tensor` pairs to a standard Hugging Face `.safetensors` file.
Optional 3rd arg `metadata`: dict or alist of string/symbol keys to values stored in `__metadata__`.
Writes atomically via a temp file + rename. Returns number of tensors saved."
  (let* ((meta (if (pair? rest) (car rest) #f))
         (meta-json (%hub-meta->json meta))
         (dummy (tensor-zeros '(1)))
         (parent (%path-dirname path)))
    (when (and (> (string-length parent) 0) (not (string=? parent ".")))
      (mkdir-p parent))
    (%st-write-op 0 path meta-json dummy)
    (cond
      ((dict? tensors)
       (for-each (lambda (k)
                   (let ((ks (if (symbol? k) (symbol->string k) (format "~a" k)))
                         (v  (dict-ref tensors k)))
                     (when (tensor? v)
                       (%st-write-op 1 path ks v))))
                 (dict-keys tensors)))
      ((list? tensors)
       (for-each (lambda (kv)
                   (let ((ks (if (symbol? (car kv)) (symbol->string (car kv)) (format "~a" (car kv))))
                         (v  (cdr kv)))
                     (when (tensor? v)
                       (%st-write-op 1 path ks v))))
                 tensors))
      (else (error "safetensors-save: expected dict or alist of tensors")))
    (%st-write-op 2 path "" dummy)))

(define (safetensors-metadata path)
  "Read the `__metadata__` string-to-string dict from `.safetensors` file `path` (empty dict if absent)."
  (let ((raw (%st-read-metadata path))
        (d   (make-dict)))
    (when (> (string-length raw) 0)
      (for-each
        (lambda (line)
          (let ((n (string-length line)))
            (let loop ((i 0))
              (when (< i n)
                (if (eq? (string-ref line i) #\tab)
                    (dict-set! d (substring line 0 i) (substring line (+ i 1) n))
                    (loop (+ i 1)))))))
        (%hub-split-lines raw)))
    d))

;; ==================== Hugging Face Hub Downloader ====================

(define (%hub-expand-home path)
  (if (and (> (string-length path) 0) (eq? (string-ref path 0) #\~))
      (string-append (or (getenv "HOME") "") (substring path 1 (string-length path)))
      path))

(define (%hub-replace-slash s)
  (let ((n (string-length s)))
    (let loop ((i 0) (acc ""))
      (if (>= i n)
          acc
          (let ((ch (string-ref s i)))
            (loop (+ i 1)
                  (string-append acc (if (eq? ch #\/) "--" (format "~a" ch)))))))))

(define (%hub-safe-rel? s)
  (and (string? s)
       (> (string-length s) 0)
       (not (eq? (string-ref s 0) #\/))
       (not (eq? (string-ref s 0) #\\))
       (let ((n (string-length s)))
         (let loop ((i 0))
           (cond ((>= i n) #t)
                 ((and (< (+ i 1) n)
                       (eq? (string-ref s i) #\.)
                       (eq? (string-ref s (+ i 1)) #\.))
                  #f)
                 (else (loop (+ i 1))))))))

(define (%hub-find-cached repo-id filename)
  ;; 1. Check standard HF cache (~/.cache/huggingface/hub/models--org--name/snapshots/*/<filename>)
  (let* ((home   (or (getenv "HOME") (getenv "USERPROFILE") ""))
         (hf-dir (format "~a/.cache/huggingface/hub/models--~a/snapshots"
                         home (%hub-replace-slash repo-id)))
         (snaps  (if (directory? hf-dir) (list-subdirs hf-dir) '()))
         (hit    (let loop ((ds snaps))
                   (if (null? ds)
                       #f
                       (let ((cand (format "~a/~a" (car ds) filename)))
                         (if (file-exists? cand) cand (loop (cdr ds))))))))
    (if hit
        hit
        ;; 2. Check LiTorch fallback cache (~/.cache/litorch/hub/<repo-id>/<filename>)
        (let ((lt-path (format "~a/.cache/litorch/hub/~a/~a" home repo-id filename)))
          (if (file-exists? lt-path) lt-path #f)))))

(define (hf-download repo-id . rest)
  "Download (or reuse cached) file `filename` (default \"model.safetensors\") from Hugging Face `repo-id`.
Returns the local file path."
  (let* ((filename (if (null? rest) "model.safetensors" (car rest))))
    (unless (and (%hub-safe-rel? repo-id) (%hub-safe-rel? filename))
      (error (format "hf-download: invalid repo-id or filename (path traversal rejected): ~a / ~a" repo-id filename)))
    (let ((cached (%hub-find-cached repo-id filename)))
      (if cached
          cached
          (let* ((home     (or (getenv "HOME") (getenv "USERPROFILE") ""))
                 (dst-dir  (format "~a/.cache/litorch/hub/~a" home repo-id))
                 (dst-file (format "~a/~a" dst-dir filename))
                 (url      (format "https://huggingface.co/~a/resolve/main/~a" repo-id filename)))
            (println (format "[HF Hub] Downloading ~a / ~a ..." repo-id filename))
            ;; Try `hf download` first (uses HF token & cache), fall back to `curl` (all shell-free)
            (let* ((r1    (try (exec-argv (list "hf" "download" repo-id filename)) (catch _ (list 1 ""))))
                   (lines (if (= (car r1) 0) (%hub-split-lines (cadr r1)) '()))
                   (p1    (if (not (null? lines)) (car (reverse lines)) ""))
                   (found (cond ((and (> (string-length p1) 0) (file-exists? p1)) p1)
                                ((= (car r1) 0) (%hub-find-cached repo-id filename))
                                (else #f))))
              (if found
                  found
                  (begin
                    (mkdir-p dst-dir)
                    (let ((r2 (exec-argv (list "curl" "-fSL" "--retry" "3" url "-o" dst-file))))
                      (unless (= (car r2) 0)
                        (error (format "hf-download: failed to download ~a/~a: ~a" repo-id filename (cadr r2))))
                      dst-file)))))))))

;; ==================== Internal Tensor Copy Helpers ====================

(define (%hub-copy! dst src key)
  (let ((s-cpu (src 'to 'float32)))
    (when (not (equal? (dst 'shape) (s-cpu 'shape)))
      (error (format "hf-load: shape mismatch for ~a: model expects ~a, checkpoint has ~a"
                     key (dst 'shape) (s-cpu 'shape))))
    (dst 'copy! (s-cpu 'to (dst 'device)))))

(define (%hub-get sd key)
  (let ((t (dict-ref sd key #f)))
    (unless t (error (format "hf-load: missing checkpoint key: ~a" key)))
    t))

(define (%hub-load-conv! conv sd prefix)
  (%hub-copy! (field conv 'weight) (%hub-get sd (string-append prefix ".weight"))
              (string-append prefix ".weight"))
  (let ((b (field conv 'bias)))
    (when b
      (%hub-copy! b (%hub-get sd (string-append prefix ".bias"))
                  (string-append prefix ".bias")))))

(define (%hub-load-linear! lin sd prefix)
  (%hub-copy! (field lin 'weight) (%hub-get sd (string-append prefix ".weight"))
              (string-append prefix ".weight"))
  (let ((b (field lin 'bias)))
    (when b
      (%hub-copy! b (%hub-get sd (string-append prefix ".bias"))
                  (string-append prefix ".bias")))))

(define (%hub-load-bn! bn sd prefix)
  (%hub-copy! (field bn 'weight)       (%hub-get sd (string-append prefix ".weight"))       (string-append prefix ".weight"))
  (%hub-copy! (field bn 'bias)         (%hub-get sd (string-append prefix ".bias"))         (string-append prefix ".bias"))
  (%hub-copy! (field bn 'running-mean) (%hub-get sd (string-append prefix ".running_mean")) (string-append prefix ".running_mean"))
  (%hub-copy! (field bn 'running-var)  (%hub-get sd (string-append prefix ".running_var"))  (string-append prefix ".running_var")))

(define (%hub-load-ln! ln sd prefix)
  (%hub-copy! (field ln 'weight) (%hub-get sd (string-append prefix ".weight")) (string-append prefix ".weight"))
  (%hub-copy! (field ln 'bias)   (%hub-get sd (string-append prefix ".bias"))   (string-append prefix ".bias")))

;; ==================== Architecture Weight Mappers ====================

(define (hf-load-resnet! model sd . opts)
  "Load timm/torchvision ResNet or ResNeXt weights from state-dict `sd` into `model` in place.
Copies all Conv2d, BatchNorm2d (including running_mean & running_var), and Linear `fc` weights.
If `'strict #f` and `fc` output classes differ (e.g. transfer learning), skips `fc` cleanly."
  (let* ((cfg    (%nn-parse-opts opts '((strict . #t))))
         (strict (dict-ref cfg 'strict #t)))
    (no-grad
      ;; Stem: Sequential(Conv2d, BatchNorm2d, ReLU, MaxPool2d)
      (let ((stem (field model 'stem)))
        (%hub-load-conv! (stem 'ref 0) sd "conv1")
        (%hub-load-bn!   (stem 'ref 1) sd "bn1"))
      ;; Stages layer1..layer4
      (for-each
        (lambda (stage-pair)
          (let* ((st-name (car stage-pair))
                 (st-seq  (field model (cdr stage-pair)))
                 (n-blks  (st-seq 'length)))
            (for (j 0 (- n-blks 1))
              (let* ((blk (st-seq 'ref j))
                     (pfx (format "~a.~a" st-name j)))
                (%hub-load-conv! (field blk 'conv1) sd (string-append pfx ".conv1"))
                (%hub-load-bn!   (field blk 'bn1)   sd (string-append pfx ".bn1"))
                (%hub-load-conv! (field blk 'conv2) sd (string-append pfx ".conv2"))
                (%hub-load-bn!   (field blk 'bn2)   sd (string-append pfx ".bn2"))
                (when (is-a? blk Bottleneck2d)
                  (%hub-load-conv! (field blk 'conv3) sd (string-append pfx ".conv3"))
                  (%hub-load-bn!   (field blk 'bn3)   sd (string-append pfx ".bn3")))
                (let ((sc (field blk 'shortcut)))
                  (when (is-a? sc Sequential)
                    (%hub-load-conv! (sc 'ref 0) sd (string-append pfx ".downsample.0"))
                    (%hub-load-bn!   (sc 'ref 1) sd (string-append pfx ".downsample.1"))))))))
        '(("layer1" . layer1) ("layer2" . layer2) ("layer3" . layer3) ("layer4" . layer4)))
      ;; Classifier head `fc`
      (let* ((fc  (field model 'fc))
             (fcw (dict-ref sd "fc.weight" #f)))
        (cond
          ((and fcw (equal? ((field fc 'weight) 'shape) (fcw 'shape)))
           (%hub-load-linear! fc sd "fc"))
          (strict
           (error (format "hf-load-resnet!: fc shape mismatch (pass `'strict #f` for transfer learning)")))))))
  model)

(define (hf-load-convnext! model sd . opts)
  "Load timm ConvNeXt weights (`timm/convnext_{tiny,small,base}.*`) from state-dict `sd` into `model`."
  (let* ((cfg    (%nn-parse-opts opts '((strict . #t))))
         (strict (dict-ref cfg 'strict #t)))
    (no-grad
      (let* ((dss  (field model 'downsamples))
             (sts  (field model 'stages))
             (n-st (length (field sts 'modules))))
        ;; Stem (downsample 0): Conv2d + LayerNorm2d
        (let ((ds0 (dss 'ref 0)))
          (%hub-load-conv! (ds0 'ref 0) sd "stem.0")
          (%hub-load-ln!   (field (ds0 'ref 1) 'ln) sd "stem.1"))
        ;; Stages 0..3
        (for (s 0 (- n-st 1))
          ;; Spatial downsample before stages 1..3: LayerNorm2d + Conv2d
          (when (> s 0)
            (let ((ds (dss 'ref s)))
              (%hub-load-ln!   (field (ds 'ref 0) 'ln) sd (format "stages.~a.downsample.0" s))
              (%hub-load-conv! (ds 'ref 1)             sd (format "stages.~a.downsample.1" s))))
          ;; ConvNeXtBlocks in stage s
          (let* ((st-seq (sts 'ref s))
                 (n-blks (st-seq 'length)))
            (for (j 0 (- n-blks 1))
              (let* ((blk (st-seq 'ref j))
                     (pfx (format "stages.~a.blocks.~a" s j)))
                (%hub-load-conv!   (field blk 'dwconv)  sd (string-append pfx ".conv_dw"))
                (%hub-load-ln!     (field blk 'norm)    sd (string-append pfx ".norm"))
                (%hub-load-linear! (field blk 'pwconv1) sd (string-append pfx ".mlp.fc1"))
                (%hub-load-linear! (field blk 'pwconv2) sd (string-append pfx ".mlp.fc2"))
                (let ((g (field blk 'gamma)))
                  (when g
                    (%hub-copy! g (%hub-get sd (string-append pfx ".gamma"))
                                (string-append pfx ".gamma"))))))))
        ;; Final LayerNorm + Linear head (head is Sequential(Dropout, Linear))
        (%hub-load-ln! (field model 'norm) sd "head.norm")
        (let* ((fc  ((field model 'head) 'ref 1))
               (fcw (dict-ref sd "head.fc.weight" #f)))
          (cond
            ((and fcw (equal? ((field fc 'weight) 'shape) (fcw 'shape)))
             (%hub-load-linear! fc sd "head.fc"))
            (strict
             (error "hf-load-convnext!: head.fc shape mismatch (pass `'strict #f` for transfer learning)")))))))
  model)

(define (hf-load-vit! model sd . opts)
  "Load timm ViT weights (`timm/vit_{tiny,small,base}_patch16_224.*`) from state-dict `sd` into `model`.
Automatically splits fused `blocks.i.attn.qkv` into separate `q-proj`, `k-proj`, `v-proj` layers."
  (let* ((cfg    (%nn-parse-opts opts '((strict . #t))))
         (strict (dict-ref cfg 'strict #t))
         (D      (field model 'embed-dim)))
    (no-grad
      (%hub-copy! (field model 'cls-token) (%hub-get sd "cls_token") "cls_token")
      (%hub-copy! (field model 'pos-embed) (%hub-get sd "pos_embed") "pos_embed")
      (%hub-load-conv! (field model 'patch-embed) sd "patch_embed.proj")
      ;; Encoder blocks
      (let* ((blks (field (field model 'blocks) 'modules))
             (n    (length blks)))
        (for (j 0 (- n 1))
          (let* ((blk  (list-ref blks j))
                 (pfx  (format "blocks.~a" j))
                 (attn (field blk 'attn))
                 (mlp  (field blk 'mlp))
                 (qkv-w (%hub-get sd (string-append pfx ".attn.qkv.weight")))
                 (qkv-b (%hub-get sd (string-append pfx ".attn.qkv.bias")))
                 (ws    (qkv-w 'split D 0))
                 (bs    (qkv-b 'split D 0)))
            ;; Set timm's exact LayerNorm eps = 1e-6 on blocks
            (set-field! (field blk 'ln1) 'eps 1e-6)
            (set-field! (field blk 'ln2) 'eps 1e-6)
            (%hub-load-ln! (field blk 'ln1) sd (string-append pfx ".norm1"))
            (%hub-load-ln! (field blk 'ln2) sd (string-append pfx ".norm2"))
            (%hub-copy! (field (field attn 'q-proj) 'weight) (list-ref ws 0) (string-append pfx ".attn.qkv.w[q]"))
            (%hub-copy! (field (field attn 'k-proj) 'weight) (list-ref ws 1) (string-append pfx ".attn.qkv.w[k]"))
            (%hub-copy! (field (field attn 'v-proj) 'weight) (list-ref ws 2) (string-append pfx ".attn.qkv.w[v]"))
            (%hub-copy! (field (field attn 'q-proj) 'bias)   (list-ref bs 0) (string-append pfx ".attn.qkv.b[q]"))
            (%hub-copy! (field (field attn 'k-proj) 'bias)   (list-ref bs 1) (string-append pfx ".attn.qkv.b[k]"))
            (%hub-copy! (field (field attn 'v-proj) 'bias)   (list-ref bs 2) (string-append pfx ".attn.qkv.b[v]"))
            (%hub-load-linear! (field attn 'out-proj) sd (string-append pfx ".attn.proj"))
            (%hub-load-linear! (field mlp 'c-fc)      sd (string-append pfx ".mlp.fc1"))
            (%hub-load-linear! (field mlp 'c-proj)    sd (string-append pfx ".mlp.fc2")))))
      ;; Final LayerNorm (eps = 1e-6) + Head
      (set-field! (field model 'norm) 'eps 1e-6)
      (%hub-load-ln! (field model 'norm) sd "norm")
      (let* ((hd  (field model 'head))
             (hdw (dict-ref sd "head.weight" #f)))
        (cond
          ((and hdw (equal? ((field hd 'weight) 'shape) (hdw 'shape)))
           (%hub-load-linear! hd sd "head"))
          (strict
           (error "hf-load-vit!: head shape mismatch (pass `'strict #f` for transfer learning)"))))))
  model)

;; ==================== Model Registry & One-Line Loader ====================

;; Registry entries: (preset-sym repo-id family mean std)
(define *hf-vision-registry*
  '((resnet18       "timm/resnet18.a1_in1k"                          resnet   (0.485 0.456 0.406) (0.229 0.224 0.225))
    (resnet34       "timm/resnet34.a1_in1k"                          resnet   (0.485 0.456 0.406) (0.229 0.224 0.225))
    (resnet50       "timm/resnet50.a1_in1k"                          resnet   (0.485 0.456 0.406) (0.229 0.224 0.225))
    (resnet101      "timm/resnet101.a1h_in1k"                        resnet   (0.485 0.456 0.406) (0.229 0.224 0.225))
    (resnext50      "timm/resnext50_32x4d.a1h_in1k"                  resnet   (0.485 0.456 0.406) (0.229 0.224 0.225))
    (resnext101     "timm/resnext101_32x8d.fb_wsl_ig1b_ft_in1k"      resnet   (0.485 0.456 0.406) (0.229 0.224 0.225))
    (convnext-tiny  "timm/convnext_tiny.fb_in22k_ft_in1k"            convnext (0.485 0.456 0.406) (0.229 0.224 0.225))
    (convnext-small "timm/convnext_small.fb_in22k_ft_in1k"           convnext (0.485 0.456 0.406) (0.229 0.224 0.225))
    (convnext-base  "timm/convnext_base.fb_in22k_ft_in1k"            convnext (0.485 0.456 0.406) (0.229 0.224 0.225))
    (vit-tiny       "timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k" vit      (0.5   0.5   0.5)   (0.5   0.5   0.5))
    (vit-small      "timm/vit_small_patch16_224.augreg_in21k_ft_in1k" vit     (0.5   0.5   0.5)   (0.5   0.5   0.5))
    (vit-base       "timm/vit_base_patch16_224.augreg_in21k_ft_in1k" vit      (0.5   0.5   0.5)   (0.5   0.5   0.5)))
  "Built-in registry of pretrained Hugging Face timm vision models mapped to LiTorch `nnlib` classes.")

(define (hf-list-pretrained)
  "Return list of preset symbol names supported by `hf-load-pretrained`."
  (map car *hf-vision-registry*))

(define (%hub-lookup-entry name)
  (let* ((sym (if (string? name) (string->symbol name) name))
         (e   (assq sym *hf-vision-registry*)))
    (unless e
      (error (format "hf-load-pretrained: unknown preset ~a (available: ~a)" sym (hf-list-pretrained))))
    e))

(define (%hub-build-preset sym nc dev)
  (case sym
    ((resnet18)       (ResNet18      'num-classes nc 'device dev))
    ((resnet34)       (ResNet34      'num-classes nc 'device dev))
    ((resnet50)       (ResNet50      'num-classes nc 'device dev))
    ((resnet101)      (ResNet101     'num-classes nc 'device dev))
    ((resnext50)      (ResNeXt50     'num-classes nc 'device dev))
    ((resnext101)     (ResNeXt101    'num-classes nc 'device dev))
    ((convnext-tiny)  (ConvNeXtTiny  'num-classes nc 'device dev))
    ((convnext-small) (ConvNeXtSmall 'num-classes nc 'device dev))
    ((convnext-base)  (ConvNeXtBase  'num-classes nc 'device dev))
    ((vit-tiny)       (ViTTiny       'num-classes nc 'device dev))
    ((vit-small)      (ViTSmall      'num-classes nc 'device dev))
    ((vit-base)       (ViTBase       'num-classes nc 'device dev))
    (else (error "hf-load-pretrained: unsupported preset" sym))))

(define (hf-preproc-stats name)
  "Return `(list mean std)` RGB normalization constants for pretrained preset `name`."
  (let ((e (%hub-lookup-entry name)))
    (list (list-ref e 3) (list-ref e 4))))

(define (hf-renormalize-from-imagenet x name)
  "Re-normalize an ImageNet-normalized tensor `x` ([B,3,H,W] or [3,H,W]) to match preset `name`
(e.g. converts ImageNet mean/std to [-1, 1] for ViT augreg models; no-op for ResNet/ConvNeXt)."
  (let* ((st   (hf-preproc-stats name))
         (m-t  (car st))
         (s-t  (cadr st)))
    (if (and (equal? m-t '(0.485 0.456 0.406)) (equal? s-t '(0.229 0.224 0.225)))
        x
        (let* ((dev  (x 'device))
               (sh   (if (= (x 'ndim) 4) '(1 3 1 1) '(3 1 1)))
               (m0   ((tensor '(0.485 0.456 0.406) 'dtype 'float32 'device dev) 'reshape sh))
               (s0   ((tensor '(0.229 0.224 0.225) 'dtype 'float32 'device dev) 'reshape sh))
               (m1   ((tensor m-t 'dtype 'float32 'device dev) 'reshape sh))
               (s1   ((tensor s-t 'dtype 'float32 'device dev) 'reshape sh))
               (rgb  (+ (* x s0) m0)))
          (/ (- rgb m1) s1)))))

(define (hf-load-pretrained preset . opts)
  "Download and load a pretrained ImageNet-1k model from Hugging Face Hub into a LiTorch `Module`.
Usage:
  (hf-load-pretrained 'resnet18 ['device 'xpu] ['num-classes 1000] ['repo ...] ['eval? #t])
Presets:
  'resnet18, 'resnet34, 'resnet50, 'resnet101, 'resnext50, 'resnext101,
  'convnext-tiny, 'convnext-small, 'convnext-base,
  'vit-tiny, 'vit-small, 'vit-base"
  (let* ((e       (%hub-lookup-entry preset))
         (sym     (car e))
         (def-rep (cadr e))
         (family  (caddr e))
         (cfg     (%nn-parse-opts opts
                    (list (cons 'repo def-rep)
                          (cons 'filename "model.safetensors")
                          (cons 'num-classes 1000)
                          (cons 'device 'cpu)
                          (cons 'eval? #t)
                          (cons 'strict 'auto))))
         (repo    (dict-ref cfg 'repo def-rep))
         (fname   (dict-ref cfg 'filename "model.safetensors"))
         (nc      (dict-ref cfg 'num-classes 1000))
         (dev     (dict-ref cfg 'device 'cpu))
         (ev?     (dict-ref cfg 'eval? #t))
         (str-opt (dict-ref cfg 'strict 'auto))
         (strict? (if (eq? str-opt 'auto) (= nc 1000) str-opt))
         (path    (hf-download repo fname))
         (t0      (time-ms))
         (sd      (safetensors-load path))
         (model   (%hub-build-preset sym nc dev)))
    (case family
      ((resnet)   (hf-load-resnet!   model sd 'strict strict?))
      ((convnext) (hf-load-convnext! model sd 'strict strict?))
      ((vit)      (hf-load-vit!      model sd 'strict strict?)))
    (when ev? (model 'eval!))
    (println (format "[HF Hub] Loaded ~a (~a, ~a params) onto ~a in ~a ms"
                     sym repo (model 'num-parameters) dev (round (- (time-ms) t0))))
    model))
