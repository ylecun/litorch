;; ============================================================================
;; packages/llm/bpe.scm — Zero-Dependency C++17 JSON Parser, Safetensors Writer,
;;                        and Hugging Face Byte-Level BPE Tokenizer
;; ============================================================================
;;
;; Compiles once via `define-native` (content-hashed cache in build/native_cache)
;; and provides:
;;   - `llm-json-parse-file`   : parse any JSON file (config.json, index.json) into
;;                               native LiTorch dicts / lists / strings / numbers / bools
;;   - `llm-safetensors-save`  : write a Scheme dict of PyTorch tensors to `.safetensors`
;;   - `BPETokenizer`          : fast C++17 Hugging Face `tokenizer.json` BPE tokenizer
;;                               (supports ByteLevel GPT-2/Llama3/Qwen3/Tekken AND
;;                               Metaspace/SentencePiece `▁`, added/special tokens,
;;                               both string `"a b"` and pair `["a","b"]` merge formats)
;;   - `llm-format-chat`       : format ChatML (Qwen), Llama 3, or Mistral chat prompts

;; -------------------- 1. Native C++17 JSON Parser & Safetensors Writer --------------------
;; We expose a small native module returning raw JSON->Val parsing and safetensors writing.
;; Since `define-native` marshals scalar/string/tensor types, we use `c-inline` with
;; `litorch::Val` directly for JSON->Scheme conversion and BPE handle tables.

(define %llm-native-loaded? #f)

(define (%llm-ensure-native!)
  (unless %llm-native-loaded?
    (let* ((cpp-src "
#include \"litorch_ffi.hpp\"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lt_llm {

// ==================== Minimal Full-Spec JSON Parser ====================

struct JVal {
    enum Type { Null, Bool, Int, Double, Str, Arr, Obj } type = Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* find(const std::string& k) const {
        if (type != Obj) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }
};

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

struct JParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() &&
               (src[pos] == ' ' || src[pos] == '\\t' || src[pos] == '\\n' || src[pos] == '\\r')) {
            ++pos;
        }
    }

    uint32_t parse_hex4() {
        if (pos + 4 > src.size()) throw litorch::LispError(\"json: truncated \\\\u escape\");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else throw litorch::LispError(\"json: invalid hex digit in \\\\u escape\");
        }
        return v;
    }

    std::string parse_string() {
        skip_ws();
        if (pos >= src.size() || src[pos] != '\"') {
            throw litorch::LispError(\"json: expected string\");
        }
        ++pos;
        std::string out;
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '\"') return out;
            if (c == '\\\\') {
                if (pos >= src.size()) throw litorch::LispError(\"json: truncated escape\");
                char e = src[pos++];
                switch (e) {
                    case '\"': out.push_back('\"'); break;
                    case '\\\\': out.push_back('\\\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\\b'); break;
                    case 'f': out.push_back('\\f'); break;
                    case 'n': out.push_back('\\n'); break;
                    case 'r': out.push_back('\\r'); break;
                    case 't': out.push_back('\\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        // Handle UTF-16 surrogate pairs
                        if (cp >= 0xD800u && cp <= 0xDBFFu &&
                            pos + 2 <= src.size() && src[pos] == '\\\\' && src[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw litorch::LispError(\"json: unterminated string\");
    }

    JVal parse_val() {
        skip_ws();
        if (pos >= src.size()) throw litorch::LispError(\"json: unexpected EOF\");
        char c = src[pos];
        if (c == '\"') {
            JVal v; v.type = JVal::Str; v.s = parse_string(); return v;
        }
        if (c == '{') {
            ++pos;
            JVal v; v.type = JVal::Obj;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return v; }
            while (true) {
                std::string k = parse_string();
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') throw litorch::LispError(\"json: expected ':'\");
                ++pos;
                JVal val = parse_val();
                v.obj.emplace_back(std::move(k), std::move(val));
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; break; }
                throw litorch::LispError(\"json: expected ',' or '}'\");
            }
            return v;
        }
        if (c == '[') {
            ++pos;
            JVal v; v.type = JVal::Arr;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return v; }
            while (true) {
                v.arr.push_back(parse_val());
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; break; }
                throw litorch::LispError(\"json: expected ',' or ']'\");
            }
            return v;
        }
        if (src.compare(pos, 4, \"true\") == 0) {
            pos += 4; JVal v; v.type = JVal::Bool; v.b = true; return v;
        }
        if (src.compare(pos, 5, \"false\") == 0) {
            pos += 5; JVal v; v.type = JVal::Bool; v.b = false; return v;
        }
        if (src.compare(pos, 4, \"null\") == 0) {
            pos += 4; JVal v; v.type = JVal::Null; return v;
        }
        // Number
        size_t start = pos;
        bool is_float = false;
        if (src[pos] == '-') ++pos;
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) ++pos;
        if (pos < src.size() && src[pos] == '.') {
            is_float = true; ++pos;
            while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) ++pos;
        }
        if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
            is_float = true; ++pos;
            if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) ++pos;
            while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) ++pos;
        }
        if (pos == start) throw litorch::LispError(\"json: unexpected character\");
        std::string num = src.substr(start, pos - start);
        JVal v;
        if (is_float) {
            v.type = JVal::Double;
            v.d = std::stod(num);
        } else {
            v.type = JVal::Int;
            v.i = std::stoll(num);
        }
        return v;
    }
};

static litorch::Val jval_to_litorch(const JVal& j) {
    switch (j.type) {
        case JVal::Null:   return litorch::Val::nil();
        case JVal::Bool:   return litorch::Val::make_bool(j.b);
        case JVal::Int:    return litorch::Val::make_int(j.i);
        case JVal::Double: return litorch::Val::make_float(j.d);
        case JVal::Str:    return litorch::make_string(j.s);
        case JVal::Arr: {
            std::vector<litorch::Val> xs;
            xs.reserve(j.arr.size());
            for (const auto& el : j.arr) xs.push_back(jval_to_litorch(el));
            return litorch::vec_to_list(xs);
        }
        case JVal::Obj: {
            litorch::Val d = litorch::make_dict();
            auto& mp = d.as_dict()->map();
            for (const auto& kv : j.obj) {
                mp[kv.first] = jval_to_litorch(kv.second);
            }
            return d;
        }
    }
    return litorch::Val::nil();
}

static std::string read_whole_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw litorch::LispError(\"llm: cannot open file: \" + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ==================== Safetensors Writer ====================

static std::string json_escape_str(const std::string& s) {
    std::string out = \"\\\"\";
    for (unsigned char c : s) {
        if (c == '\"') out += \"\\\\\\\"\";
        else if (c == '\\\\') out += \"\\\\\\\\\";
        else if (c == '\\n') out += \"\\\\n\";
        else if (c == '\\r') out += \"\\\\r\";
        else if (c == '\\t') out += \"\\\\t\";
        else out.push_back(static_cast<char>(c));
    }
    out.push_back('\"');
    return out;
}

static const char* torch_dtype_to_st(torch::ScalarType st) {
    switch (st) {
        case torch::kFloat32: return \"F32\";
        case torch::kFloat64: return \"F64\";
        case torch::kFloat16: return \"F16\";
        case torch::kBFloat16: return \"BF16\";
        case torch::kInt64: return \"I64\";
        case torch::kInt32: return \"I32\";
        case torch::kInt16: return \"I16\";
        case torch::kInt8: return \"I8\";
        case torch::kUInt8: return \"U8\";
        case torch::kBool: return \"BOOL\";
        default: throw litorch::LispError(\"safetensors-save: unsupported tensor dtype\");
    }
}

static void save_safetensors_dict(const std::string& path, litorch::DictObj* dict) {
    std::vector<std::string> keys;
    keys.reserve(dict->map().size());
    for (const auto& kv : dict->map()) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());

    std::vector<torch::Tensor> tensors;
    tensors.reserve(keys.size());
    std::ostringstream hdr;
    hdr << \"{\";
    uint64_t offset = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto& k = keys[i];
        const litorch::Val& v = dict->map().at(k);
        if (!v.is_tensor()) {
            throw litorch::LispError(\"safetensors-save: value for key '\" + k + \"' is not a tensor\");
        }
        torch::Tensor t = v.as_tensor()->tensor().detach().to(torch::kCPU).contiguous();
        uint64_t nbytes = static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(t.element_size());
        if (i > 0) hdr << \",\";
        hdr << json_escape_str(k) << \":{\\\"dtype\\\":\\\"\" << torch_dtype_to_st(t.scalar_type())
            << \"\\\",\\\"shape\\\":[\";
        for (int64_t d = 0; d < t.dim(); ++d) {
            if (d > 0) hdr << \",\";
            hdr << t.size(d);
        }
        hdr << \"],\\\"data_offsets\\\":[\" << offset << \",\" << (offset + nbytes) << \"]}\";
        offset += nbytes;
        tensors.push_back(std::move(t));
    }
    hdr << \"}\";
    std::string hdr_s = hdr.str();
    // Pad header to 8-byte alignment with spaces (standard safetensors convention)
    while (hdr_s.size() % 8 != 0) hdr_s.push_back(' ');

    std::FILE* f = std::fopen(path.c_str(), \"wb\");
    if (!f) throw litorch::LispError(\"safetensors-save: cannot open for write: \" + path);
    uint64_t hdr_len = static_cast<uint64_t>(hdr_s.size());
    if (std::fwrite(&hdr_len, 8, 1, f) != 1 ||
        std::fwrite(hdr_s.data(), 1, hdr_s.size(), f) != hdr_s.size()) {
        std::fclose(f);
        throw litorch::LispError(\"safetensors-save: write error on header\");
    }
    for (const auto& t : tensors) {
        uint64_t nbytes = static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(t.element_size());
        if (nbytes > 0 && std::fwrite(t.data_ptr(), 1, static_cast<size_t>(nbytes), f) != static_cast<size_t>(nbytes)) {
            std::fclose(f);
            throw litorch::LispError(\"safetensors-save: write error on tensor data\");
        }
    }
    std::fclose(f);
}

// ==================== Fast C++17 Hugging Face BPE Tokenizer ====================

struct BPEEngine {
    bool byte_level = true;
    bool metaspace = false;
    bool add_prefix_space = false;
    std::unordered_map<std::string, int64_t> vocab;
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string, int64_t> merge_ranks;
    std::vector<std::pair<std::string, int64_t>> special_tokens; // sorted longest-first
    std::unordered_map<int64_t, bool> special_id_set;
    std::string byte_to_uni[256];
    std::unordered_map<std::string, uint8_t> uni_to_byte;
    int64_t unk_id = 0;

    void init_gpt2_byte_tables() {
        std::vector<int> bs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        bool in_bs[256] = {};
        for (int b : bs) in_bs[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!in_bs[b]) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            std::string u;
            append_utf8(u, static_cast<uint32_t>(cs[i]));
            byte_to_uni[bs[i]] = u;
            uni_to_byte[u] = static_cast<uint8_t>(bs[i]);
        }
    }

    static bool is_utf8_cont(unsigned char c) { return (c & 0xC0u) == 0x80u; }

    static std::vector<std::string> split_utf8_chars(const std::string& s) {
        std::vector<std::string> out;
        size_t i = 0;
        while (i < s.size()) {
            size_t start = i++;
            while (i < s.size() && is_utf8_cont(static_cast<unsigned char>(s[i]))) ++i;
            out.push_back(s.substr(start, i - start));
        }
        return out;
    }

    // Simple practical pre-tokenizer: splits words with leading space attached (GPT-2 / Qwen / Llama style)
    std::vector<std::string> pretokenize_chunks(const std::string& text) const {
        std::vector<std::string> chunks;
        if (text.empty()) return chunks;
        if (metaspace) {
            std::string s = add_prefix_space ? (\" \" + text) : text;
            std::string rep;
            for (unsigned char c : s) {
                if (c == ' ') rep += \"\\xE2\\x96\\x81\"; // U+2581
                else rep.push_back(static_cast<char>(c));
            }
            chunks.push_back(std::move(rep));
            return chunks;
        }
        // Byte-level pre-tokenization: keep leading space with following word/punctuation,
        // separate newlines and digit runs cleanly.
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            if (c == '\\n' || c == '\\r') {
                size_t j = i + 1;
                while (j < n && (text[j] == '\\n' || text[j] == '\\r')) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
            } else if (c == ' ') {
                size_t j = i + 1;
                if (j < n && std::isalpha(static_cast<unsigned char>(text[j]))) {
                    while (j < n && (std::isalpha(static_cast<unsigned char>(text[j])) ||
                                     static_cast<unsigned char>(text[j]) >= 0x80)) ++j;
                    chunks.push_back(text.substr(i, j - i));
                    i = j;
                } else if (j < n && std::isdigit(static_cast<unsigned char>(text[j]))) {
                    // Keep space separate before digits (Llama 3 / Qwen3 style)
                    chunks.push_back(\" \");
                    i = j;
                } else if (j < n && text[j] != ' ' && text[j] != '\\n' && text[j] != '\\r') {
                    // Space + single punctuation run
                    while (j < n && !std::isalnum(static_cast<unsigned char>(text[j])) &&
                           text[j] != ' ' && text[j] != '\\n' && text[j] != '\\r') ++j;
                    chunks.push_back(text.substr(i, j - i));
                    i = j;
                } else {
                    while (j < n && text[j] == ' ') ++j;
                    chunks.push_back(text.substr(i, j - i));
                    i = j;
                }
            } else if (std::isalpha(c) || c >= 0x80) {
                size_t j = i + 1;
                while (j < n && (std::isalpha(static_cast<unsigned char>(text[j])) ||
                                 static_cast<unsigned char>(text[j]) >= 0x80)) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
            } else if (std::isdigit(c)) {
                // Up to 3 digits per chunk (Llama 3 / Qwen style) or 1 if vocab prefers
                size_t j = i + 1;
                while (j < n && j - i < 3 && std::isdigit(static_cast<unsigned char>(text[j]))) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
            } else {
                size_t j = i + 1;
                while (j < n && !std::isalnum(static_cast<unsigned char>(text[j])) &&
                       text[j] != ' ' && text[j] != '\\n' && text[j] != '\\r' &&
                       static_cast<unsigned char>(text[j]) < 0x80) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
            }
        }
        return chunks;
    }

    void bpe_encode_chunk(const std::string& raw_chunk, std::vector<int64_t>& out_ids) const {
        std::vector<std::string> word;
        if (byte_level) {
            word.reserve(raw_chunk.size());
            for (unsigned char c : raw_chunk) {
                word.push_back(byte_to_uni[c]);
            }
        } else {
            word = split_utf8_chars(raw_chunk);
        }
        if (word.empty()) return;

        while (word.size() > 1) {
            int64_t best_rank = std::numeric_limits<int64_t>::max();
            size_t best_idx = word.size();
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                std::string key;
                key.reserve(word[i].size() + 1 + word[i + 1].size());
                key += word[i];
                key.push_back('\\0');
                key += word[i + 1];
                auto it = merge_ranks.find(key);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == word.size()) break;
            std::string merged = word[best_idx] + word[best_idx + 1];
            std::string a = word[best_idx];
            std::string b = word[best_idx + 1];
            std::vector<std::string> next_word;
            next_word.reserve(word.size());
            size_t i = 0;
            while (i < word.size()) {
                if (i + 1 < word.size() && word[i] == a && word[i + 1] == b) {
                    next_word.push_back(merged);
                    i += 2;
                } else {
                    next_word.push_back(std::move(word[i]));
                    ++i;
                }
            }
            word = std::move(next_word);
        }

        for (const auto& tok : word) {
            auto it = vocab.find(tok);
            if (it != vocab.end()) {
                out_ids.push_back(it->second);
            } else {
                // Byte-fallback `<0xXX>` for SentencePiece-style tokenizers
                bool fell_back = false;
                if (!byte_level) {
                    for (unsigned char c : tok) {
                        char buf[16];
                        std::snprintf(buf, sizeof(buf), \"<0x%02X>\", static_cast<unsigned>(c));
                        auto bit = vocab.find(buf);
                        if (bit != vocab.end()) {
                            out_ids.push_back(bit->second);
                            fell_back = true;
                        }
                    }
                }
                if (!fell_back) out_ids.push_back(unk_id);
            }
        }
    }

    std::vector<int64_t> encode(const std::string& text) const {
        std::vector<int64_t> out;
        size_t pos = 0;
        const size_t n = text.size();
        while (pos < n) {
            // Check special tokens first (longest match)
            bool matched_special = false;
            for (const auto& sp : special_tokens) {
                const std::string& s = sp.first;
                if (!s.empty() && pos + s.size() <= n && text.compare(pos, s.size(), s) == 0) {
                    out.push_back(sp.second);
                    pos += s.size();
                    matched_special = true;
                    break;
                }
            }
            if (matched_special) continue;

            // Find next special token occurrence
            size_t next_sp = n;
            for (const auto& sp : special_tokens) {
                if (sp.first.empty()) continue;
                size_t f = text.find(sp.first, pos);
                if (f != std::string::npos && f < next_sp) next_sp = f;
            }
            std::string seg = text.substr(pos, next_sp - pos);
            for (const auto& ch : pretokenize_chunks(seg)) {
                bpe_encode_chunk(ch, out);
            }
            pos = next_sp;
        }
        return out;
    }

    std::string decode(const std::vector<int64_t>& ids, bool skip_special) const {
        std::string raw;
        for (int64_t id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= id_to_tok.size()) continue;
            if (skip_special && special_id_set.count(id)) continue;
            const std::string& tok = id_to_tok[static_cast<size_t>(id)];
            if (special_id_set.count(id)) {
                raw += tok;
            } else if (byte_level) {
                for (const auto& ch : split_utf8_chars(tok)) {
                    auto it = uni_to_byte.find(ch);
                    if (it != uni_to_byte.end()) raw.push_back(static_cast<char>(it->second));
                    else raw += ch;
                }
            } else if (metaspace) {
                // Handle `<0xXX>` byte tokens and replace U+2581 with space
                if (tok.size() == 6 && tok.rfind(\"<0x\", 0) == 0 && tok[5] == '>') {
                    unsigned int bv = 0;
                    if (std::sscanf(tok.c_str() + 3, \"%02X\", &bv) == 1) {
                        raw.push_back(static_cast<char>(bv));
                        continue;
                    }
                }
                for (const auto& ch : split_utf8_chars(tok)) {
                    if (ch == \"\\xE2\\x96\\x81\") raw.push_back(' ');
                    else raw += ch;
                }
            } else {
                raw += tok;
            }
        }
        return raw;
    }
};

static std::vector<std::unique_ptr<BPEEngine>>& bpe_registry() {
    static std::vector<std::unique_ptr<BPEEngine>> reg;
    return reg;
}

static void detect_pretok_mode(const JVal* node, BPEEngine& eng) {
    if (!node) return;
    if (node->type == JVal::Obj) {
        if (const JVal* t = node->find(\"type\")) {
            if (t->type == JVal::Str) {
                if (t->s == \"ByteLevel\") { eng.byte_level = true; eng.metaspace = false; }
                else if (t->s == \"Metaspace\") { eng.byte_level = false; eng.metaspace = true; }
            }
        }
        if (const JVal* aps = node->find(\"add_prefix_space\")) {
            if (aps->type == JVal::Bool) eng.add_prefix_space = aps->b;
        }
        for (const auto& kv : node->obj) detect_pretok_mode(&kv.second, eng);
    } else if (node->type == JVal::Arr) {
        for (const auto& el : node->arr) detect_pretok_mode(&el, eng);
    }
}

static int64_t load_bpe_from_file(const std::string& path) {
    std::string raw = read_whole_file(path);
    JParser parser{raw, 0};
    JVal root = parser.parse_val();
    auto eng = std::make_unique<BPEEngine>();
    eng->init_gpt2_byte_tables();

    // Detect ByteLevel vs Metaspace from pre_tokenizer / decoder
    detect_pretok_mode(root.find(\"pre_tokenizer\"), *eng);
    detect_pretok_mode(root.find(\"decoder\"), *eng);

    const JVal* model = root.find(\"model\");
    if (!model || model->type != JVal::Obj) {
        throw litorch::LispError(\"bpe: tokenizer.json missing 'model' object\");
    }

    int64_t max_id = -1;
    if (const JVal* v = model->find(\"vocab\")) {
        if (v->type == JVal::Obj) {
            eng->vocab.reserve(v->obj.size() + 256);
            for (const auto& kv : v->obj) {
                if (kv.second.type == JVal::Int) {
                    eng->vocab[kv.first] = kv.second.i;
                    if (kv.second.i > max_id) max_id = kv.second.i;
                }
            }
        }
    }

    if (const JVal* added = root.find(\"added_tokens\")) {
        if (added->type == JVal::Arr) {
            for (const auto& item : added->arr) {
                const JVal* idv = item.find(\"id\");
                const JVal* contentv = item.find(\"content\");
                const JVal* specv = item.find(\"special\");
                if (idv && idv->type == JVal::Int && contentv && contentv->type == JVal::Str) {
                    eng->vocab[contentv->s] = idv->i;
                    if (idv->i > max_id) max_id = idv->i;
                    // Treat all added_tokens with content starting with `<` or special=true as atomic
                    bool is_sp = (specv && specv->type == JVal::Bool && specv->b) ||
                                 (!contentv->s.empty() && contentv->s[0] == '<');
                    if (is_sp) {
                        eng->special_tokens.emplace_back(contentv->s, idv->i);
                        eng->special_id_set[idv->i] = true;
                    }
                }
            }
        }
    }

    eng->id_to_tok.assign(static_cast<size_t>(std::max<int64_t>(0, max_id + 1)), \"\");
    for (const auto& kv : eng->vocab) {
        if (kv.second >= 0 && static_cast<size_t>(kv.second) < eng->id_to_tok.size()) {
            eng->id_to_tok[static_cast<size_t>(kv.second)] = kv.first;
        }
    }
    std::sort(eng->special_tokens.begin(), eng->special_tokens.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    if (const JVal* unk = model->find(\"unk_token\")) {
        if (unk->type == JVal::Str) {
            auto it = eng->vocab.find(unk->s);
            if (it != eng->vocab.end()) eng->unk_id = it->second;
        }
    }

    if (const JVal* merges = model->find(\"merges\")) {
        if (merges->type == JVal::Arr) {
            eng->merge_ranks.reserve(merges->arr.size() * 2 + 16);
            for (size_t idx = 0; idx < merges->arr.size(); ++idx) {
                const JVal& m = merges->arr[idx];
                std::string a, b;
                if (m.type == JVal::Str) {
                    size_t sp = m.s.find(' ');
                    if (sp == std::string::npos) continue;
                    a = m.s.substr(0, sp);
                    b = m.s.substr(sp + 1);
                } else if (m.type == JVal::Arr && m.arr.size() == 2 &&
                           m.arr[0].type == JVal::Str && m.arr[1].type == JVal::Str) {
                    a = m.arr[0].s;
                    b = m.arr[1].s;
                } else {
                    continue;
                }
                std::string key;
                key.reserve(a.size() + 1 + b.size());
                key += a;
                key.push_back('\\0');
                key += b;
                eng->merge_ranks[std::move(key)] = static_cast<int64_t>(idx);
            }
        }
    }

    auto& reg = bpe_registry();
    reg.push_back(std::move(eng));
    return static_cast<int64_t>(reg.size() - 1);
}

static BPEEngine& get_bpe(int64_t handle) {
    auto& reg = bpe_registry();
    if (handle < 0 || static_cast<size_t>(handle) >= reg.size() || !reg[static_cast<size_t>(handle)]) {
        throw litorch::LispError(\"bpe: invalid tokenizer handle\");
    }
    return *reg[static_cast<size_t>(handle)];
}

} // namespace lt_llm

extern \"C\" void litorch_init(litorch::EnvObj* env) {
    auto def = [&](const char* name, litorch::BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    def(\"llm-json-parse-file\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        if (args.size() != 1) throw litorch::LispError(\"llm-json-parse-file: expects 1 path string\");
        std::string raw = lt_llm::read_whole_file(args[0].as_string()->value());
        lt_llm::JParser p{raw, 0};
        return lt_llm::jval_to_litorch(p.parse_val());
    });

    def(\"llm-json-parse-string\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        if (args.size() != 1) throw litorch::LispError(\"llm-json-parse-string: expects 1 JSON string\");
        const std::string& raw = args[0].as_string()->value();
        lt_llm::JParser p{raw, 0};
        return lt_llm::jval_to_litorch(p.parse_val());
    });

    def(\"llm-safetensors-save\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        if (args.size() != 2) throw litorch::LispError(\"llm-safetensors-save: expects (path tensor-dict)\");
        lt_llm::save_safetensors_dict(args[0].as_string()->value(), args[1].as_dict());
        return litorch::Val::make_bool(true);
    });

    def(\"%llm-bpe-load\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        if (args.size() != 1) throw litorch::LispError(\"%llm-bpe-load: expects 1 path string\");
        return litorch::Val::make_int(lt_llm::load_bpe_from_file(args[0].as_string()->value()));
    });

    def(\"%llm-bpe-vocab-size\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        auto& eng = lt_llm::get_bpe(args.at(0).as_int());
        return litorch::Val::make_int(static_cast<int64_t>(eng.id_to_tok.size()));
    });

    def(\"%llm-bpe-token->id\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        auto& eng = lt_llm::get_bpe(args.at(0).as_int());
        const std::string& tok = args.at(1).as_string()->value();
        auto it = eng.vocab.find(tok);
        if (it == eng.vocab.end()) return litorch::Val::make_bool(false);
        return litorch::Val::make_int(it->second);
    });

    def(\"%llm-bpe-id->token\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        auto& eng = lt_llm::get_bpe(args.at(0).as_int());
        int64_t id = args.at(1).as_int();
        if (id < 0 || static_cast<size_t>(id) >= eng.id_to_tok.size()) return litorch::Val::make_bool(false);
        return litorch::make_string(eng.id_to_tok[static_cast<size_t>(id)]);
    });

    def(\"%llm-bpe-encode\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        auto& eng = lt_llm::get_bpe(args.at(0).as_int());
        auto ids = eng.encode(args.at(1).as_string()->value());
        std::vector<litorch::Val> out;
        out.reserve(ids.size());
        for (int64_t id : ids) out.push_back(litorch::Val::make_int(id));
        return litorch::vec_to_list(out);
    });

    def(\"%llm-bpe-decode\", [](const std::vector<litorch::Val>& args, litorch::EnvObj*) -> litorch::Val {
        auto& eng = lt_llm::get_bpe(args.at(0).as_int());
        auto id_vals = litorch::list_to_vec(args.at(1), \"bpe-decode\");
        bool skip_sp = (args.size() >= 3) ? args[2].is_truthy() : false;
        std::vector<int64_t> ids;
        ids.reserve(id_vals.size());
        for (const auto& v : id_vals) ids.push_back(v.as_int());
        return litorch::make_string(eng.decode(ids, skip_sp));
    });
}
")
           (h        (hash-string cpp-src))
           (cpp-path (format "~a/lt_llm_bpe_~a.cpp" *native-cache-dir* h))
           (so-path  (format "~a/lt_llm_bpe_~a.so"  *native-cache-dir* h)))
      (mkdir-p *native-cache-dir*)
      (unless (file-exists? so-path)
        (write-file cpp-path cpp-src)
        (let* ((tp (torch-prefix))
               (torch-flags (format "-isystem ~a/include -isystem ~a/include/torch/csrc/api/include" tp tp))
               (src-inc (%path-join *litorch-root* "src"))
               (hdr-inc (%path-join *litorch-root* "include"))
               (cmd (%native-compile-cmd src-inc hdr-inc cpp-path torch-flags so-path))
               (res (shell-exec cmd)))
          (unless (= (car res) 0)
            (error (format "packages/llm: failed compiling native JSON/BPE module:\n~a" (cadr res))))))
      (torch-load!)
      (ffi-load-extension so-path)
      (set! %llm-native-loaded? #t))))

(%llm-ensure-native!)

;; -------------------- 2. OOP BPETokenizer Wrapper --------------------

(define-class BPETokenizer ()
  "Fast native C++17 Hugging Face `tokenizer.json` Byte-Level / Metaspace BPE Tokenizer.
Usage:
  (define tok (BPETokenizer \"/path/to/tokenizer.json\"))
  (tok 'encode \"Hello, world!\")        ; => (9906 11 1917 0)
  (tok 'decode '(9906 11 1917 0) #t)    ; => \"Hello, world!\"
  (tok 'token->id \"<|im_end|>\")         ; => 151645"
  (fields handle path bos-id eos-id pad-id)
  (constructor (tok-path . opts)
    (%llm-ensure-native!)
    (let* ((cfg (%nn-parse-opts opts '((bos-id . #f) (eos-id . #f) (pad-id . #f))))
           (h   (%llm-bpe-load tok-path)))
      (setq handle h
            path   tok-path
            bos-id (or (dict-ref cfg 'bos-id #f)
                       (%llm-bpe-token->id h "<|begin_of_text|>")
                       (%llm-bpe-token->id h "<s>"))
            eos-id (or (dict-ref cfg 'eos-id #f)
                       (%llm-bpe-token->id h "<|im_end|>")
                       (%llm-bpe-token->id h "<|eot_id|>")
                       (%llm-bpe-token->id h "<|endoftext|>")
                       (%llm-bpe-token->id h "</s>"))
            pad-id (or (dict-ref cfg 'pad-id #f)
                       (%llm-bpe-token->id h "<|endoftext|>")
                       eos-id
                       0))))
  (method (vocab-size) "Return total tokenizer vocabulary size." (%llm-bpe-vocab-size handle))
  (method (token->id tok-str) "Look up integer ID for token string, or `#f`." (%llm-bpe-token->id handle tok-str))
  (method (id->token id) "Look up raw token string for integer ID, or `#f`." (%llm-bpe-id->token handle id))
  (method (encode text . rest)
    "Encode string `text` into a list of integer token IDs. Pass `'add-bos #t` to prepend BOS."
    (let* ((cfg (if (pair? rest) (%nn-parse-opts rest '((add-bos . #f))) (make-dict)))
           (ids (%llm-bpe-encode handle text)))
      (if (and (dict-ref cfg 'add-bos #f) bos-id)
          (cons bos-id ids)
          ids)))
  (method (decode ids . rest)
    "Decode a list or 1D Tensor of token IDs into a UTF-8 string. Optional 2nd arg: `skip-special?` (default `#t`)."
    (let* ((skip-sp (if (pair? rest) (car rest) #t))
           (id-list (if (tensor? ids) (ids '->list) ids)))
      (%llm-bpe-decode handle id-list skip-sp)))
  (method (eos-ids)
    "Return list of recognized stop/EOS token IDs for this tokenizer."
    (let ((cands (list eos-id
                       (%llm-bpe-token->id handle "<|im_end|>")
                       (%llm-bpe-token->id handle "<|eot_id|>")
                       (%llm-bpe-token->id handle "<|endoftext|>")
                       (%llm-bpe-token->id handle "</s>")))
          (acc '()))
      (for-each (lambda (x) (when (and x (integer? x) (not (member x acc)))
                              (set! acc (cons x acc))))
                cands)
      (reverse acc))))

;; -------------------- 3. Chat Template Formatter --------------------

(define (llm-format-chat messages . opts)
  "Format a list of `(role . content)` pairs (e.g. `'((system . \"...\") (user . \"Hi\"))`)
into a model chat prompt string.
Options: `'template 'chatml` (`'chatml` for Qwen/SmolLM, `'llama3` for Llama 3, `'mistral` for Mistral/Ministral)
         `'add-generation-prompt? #t`
         `'thinking? #f` (when `#f` on Qwen3 ChatML, appends empty `<think>\\n\\n</think>\\n` to disable long reasoning)."
  (let* ((cfg   (%nn-parse-opts opts '((template . chatml)
                                       (add-generation-prompt? . #t)
                                       (thinking? . #t))))
         (tmpl  (dict-ref cfg 'template 'chatml))
         (gen?  (dict-ref cfg 'add-generation-prompt? #t))
         (think? (dict-ref cfg 'thinking? #t)))
    (cond
      ((eq? tmpl 'llama3)
       (let ((parts (list "<|begin_of_text|>")))
         (for-each
           (lambda (m)
             (let ((r (if (symbol? (car m)) (symbol->string (car m)) (car m)))
                   (c (cdr m)))
               (set! parts (cons (format "<|start_header_id|>~a<|end_header_id|>\n\n~a<|eot_id|>" r c) parts))))
           messages)
         (when gen?
           (set! parts (cons "<|start_header_id|>assistant<|end_header_id|>\n\n" parts)))
         (string-join (reverse parts) "")))

      ((eq? tmpl 'mistral)
       (let ((sys-txt "")
             (parts   (list "<s>")))
         (for-each
           (lambda (m)
             (let ((r (if (symbol? (car m)) (symbol->string (car m)) (car m)))
                   (c (cdr m)))
               (cond
                 ((string=? r "system")
                  (set! sys-txt (string-append c "\n\n")))
                 ((string=? r "user")
                  (set! parts (cons (format "[INST] ~a~a [/INST]" sys-txt c) parts))
                  (set! sys-txt ""))
                 ((string=? r "assistant")
                  (set! parts (cons (format " ~a</s>" c) parts))))))
           messages)
         (string-join (reverse parts) "")))

      (else
       ;; Default: ChatML (Qwen2.5 / Qwen3 / SmolLM / Ministral ChatML)
       (let ((parts '()))
         (for-each
           (lambda (m)
             (let ((r (if (symbol? (car m)) (symbol->string (car m)) (car m)))
                   (c (cdr m)))
               (set! parts (cons (format "<|im_start|>~a\n~a<|im_end|>\n" r c) parts))))
           messages)
         (when gen?
           (set! parts (cons (if think?
                                 "<|im_start|>assistant\n"
                                 "<|im_start|>assistant\n<think>\n\n</think>\n\n")
                             parts)))
         (string-join (reverse parts) ""))))))
