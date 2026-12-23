#include "reader.hpp"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <sstream>

namespace litorch {

namespace {

constexpr size_t kMaxReadDepth = 512;

class Parser {
public:
    Parser(const std::string& src, const std::string& filename)
        : src_(src), filename_(filename) {}

    std::vector<Val> parse_all() {
        std::vector<Val> forms;
        skip_ws_and_comments();
        while (!eof()) {
            if (peek() == '#' && pos_ + 1 < src_.size() && src_[pos_ + 1] == ';') {
                pos_ += 2;
                skip_ws_and_comments();
                (void)parse_expr();  // datum comment
            } else {
                forms.push_back(parse_expr());
            }
            skip_ws_and_comments();
        }
        return forms;
    }

    Val parse_expr() {
        if (depth_ >= kMaxReadDepth) {
            error("maximum nesting depth (" + std::to_string(kMaxReadDepth) + ") exceeded");
        }
        struct DepthGuard {
            size_t& d;
            explicit DepthGuard(size_t& ref) : d(ref) { ++d; }
            ~DepthGuard() { --d; }
        } guard(depth_);

        skip_ws_and_comments();
        if (eof()) {
            error("unexpected end of input");
        }
        char c = peek();
        if (c == '(') {
            return parse_list(')');
        }
        if (c == '[') {
            return parse_bracket_slice();
        }
        if (c == '{') {
            return parse_curly_infix();
        }
        if (c == ')' || c == ']' || c == '}') {
            error(std::string("unexpected closing delimiter '") + c + "'");
        }
        if (c == '\'') {
            uint32_t sl = static_cast<uint32_t>(line_), sc = static_cast<uint32_t>(col_);
            advance();
            Val res = make_cons(make_symbol("quote"), make_cons(parse_expr(), Val::nil()));
            res.as_cons()->set_loc(sl, sc);
            return res;
        }
        if (c == '`') {
            uint32_t sl = static_cast<uint32_t>(line_), sc = static_cast<uint32_t>(col_);
            advance();
            Val res = make_cons(make_symbol("quasiquote"), make_cons(parse_expr(), Val::nil()));
            res.as_cons()->set_loc(sl, sc);
            return res;
        }
        if (c == ',') {
            uint32_t sl = static_cast<uint32_t>(line_), sc = static_cast<uint32_t>(col_);
            advance();
            if (!eof() && peek() == '@') {
                advance();
                Val res = make_cons(make_symbol("unquote-splicing"), make_cons(parse_expr(), Val::nil()));
                res.as_cons()->set_loc(sl, sc);
                return res;
            }
            Val res = make_cons(make_symbol("unquote"), make_cons(parse_expr(), Val::nil()));
            res.as_cons()->set_loc(sl, sc);
            return res;
        }
        if (c == '"') {
            return parse_string();
        }
        if (c == '#') {
            return parse_hash();
        }
        return parse_atom();
    }

private:
    bool eof() const { return pos_ >= src_.size(); }
    char peek() const { return src_[pos_]; }
    char advance() {
        char c = src_[pos_++];
        if (c == '\n') {
            ++line_;
            col_ = 1;
        } else {
            ++col_;
        }
        return c;
    }

    [[noreturn]] void error(const std::string& msg) const {
        std::ostringstream oss;
        oss << filename_ << ":" << line_ << ":" << col_ << ": read error: " << msg;
        throw LispError(oss.str());
    }

    static bool is_delimiter(char c) {
        return std::isspace(static_cast<unsigned char>(c)) ||
               c == '(' || c == ')' || c == '[' || c == ']' ||
               c == '{' || c == '}' ||
               c == '"' || c == ';' || c == '\'' || c == '`' || c == ',';
    }

    void skip_ws_and_comments() {
        while (!eof()) {
            char c = peek();
            if (std::isspace(static_cast<unsigned char>(c))) {
                advance();
            } else if (c == ';') {
                while (!eof() && peek() != '\n') advance();
            } else if (c == '#' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '|') {
                advance();
                advance();
                int depth = 1;
                while (!eof() && depth > 0) {
                    if (peek() == '#' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '|') {
                        advance();
                        advance();
                        ++depth;
                    } else if (peek() == '|' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '#') {
                        advance();
                        advance();
                        --depth;
                    } else {
                        advance();
                    }
                }
                if (depth > 0) error("unterminated block comment #| ... |#");
            } else {
                break;
            }
        }
    }

    Val parse_list(char close_delim) {
        uint32_t start_line = static_cast<uint32_t>(line_);
        uint32_t start_col = static_cast<uint32_t>(col_);
        advance();  // consume '(' or '['
        skip_ws_and_comments();
        if (!eof() && peek() == close_delim) {
            advance();
            return Val::nil();
        }
        std::vector<Val> elems;
        std::vector<std::pair<uint32_t, uint32_t>> elem_locs;
        Val tail = Val::nil();
        bool has_dot = false;
        while (!eof()) {
            skip_ws_and_comments();
            if (eof()) error("unterminated list");
            if (peek() == close_delim) {
                advance();
                break;
            }
            if (peek() == '#' && pos_ + 1 < src_.size() && src_[pos_ + 1] == ';') {
                advance();
                advance();
                (void)parse_expr();
                continue;
            }
            // Check for dotted pair '.'
            if (peek() == '.' && (pos_ + 1 >= src_.size() || is_delimiter(src_[pos_ + 1]))) {
                advance();
                if (elems.empty()) error("misplaced dot '.' in list");
                has_dot = true;
                tail = parse_expr();
                skip_ws_and_comments();
                if (eof() || peek() != close_delim) {
                    error("expected closing delimiter after dotted tail");
                }
                advance();
                break;
            }
            elem_locs.emplace_back(static_cast<uint32_t>(line_), static_cast<uint32_t>(col_));
            elems.push_back(parse_expr());
        }
        Val res = has_dot ? tail : Val::nil();
        for (size_t i = elems.size(); i > 0; --i) {
            res = make_cons(elems[i - 1], std::move(res));
            res.as_cons()->set_loc(elem_locs[i - 1].first, elem_locs[i - 1].second);
        }
        if (res.is_cons()) {
            res.as_cons()->set_loc(start_line, start_col);
        }
        return res;
    }

    Val parse_string() {
        advance();  // consume '"'
        std::string s;
        while (!eof()) {
            char c = advance();
            if (c == '"') {
                return make_string(std::move(s));
            }
            if (c == '\\') {
                if (eof()) error("unterminated escape sequence in string");
                char e = advance();
                switch (e) {
                    case 'n': s.push_back('\n'); break;
                    case 't': s.push_back('\t'); break;
                    case 'r': s.push_back('\r'); break;
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '0': s.push_back('\0'); break;
                    default: s.push_back(e); break;
                }
            } else {
                s.push_back(c);
            }
        }
        error("unterminated string literal");
    }

    Val parse_hash() {
        advance();  // consume '#'
        if (eof()) error("unexpected end of input after '#'");
        char c = peek();
        if (c == '(') {
            // Vector literal #(a b c)
            Val lst = parse_list(')');
            return make_vector(list_to_vec(lst, "vector literal"));
        }
        if (c == ';') {
            advance();
            (void)parse_expr();
            return parse_expr();
        }
        if (c == '\\') {
            advance();
            if (eof()) error("unexpected end of input in character literal");
            std::string tok;
            tok.push_back(advance());
            while (!eof() && !is_delimiter(peek())) {
                tok.push_back(advance());
            }
            if (tok.size() == 1) return Val::make_char(tok[0]);
            if (tok == "space") return Val::make_char(' ');
            if (tok == "newline") return Val::make_char('\n');
            if (tok == "tab") return Val::make_char('\t');
            if (tok == "return") return Val::make_char('\r');
            error("unknown character literal: #\\" + tok);
        }
        std::string tok;
        while (!eof() && !is_delimiter(peek())) {
            tok.push_back(advance());
        }
        if (tok == "t" || tok == "true") return Val::make_bool(true);
        if (tok == "f" || tok == "false") return Val::make_bool(false);
        if (tok.size() > 1 && (tok[0] == 'x' || tok[0] == 'X')) {
            char* end = nullptr;
            int64_t val = std::strtoll(tok.c_str() + 1, &end, 16);
            if (end && *end == '\0') return Val::make_int(val);
        }
        if (tok.size() > 1 && (tok[0] == 'b' || tok[0] == 'B')) {
            char* end = nullptr;
            int64_t val = std::strtoll(tok.c_str() + 1, &end, 2);
            if (end && *end == '\0') return Val::make_int(val);
        }
        error("unknown '#' syntax: #" + tok);
    }

    Val parse_atom_token(const std::string& tok) const {
        if (tok.empty()) error("empty token");

        // Try integer
        if (tok != "+" && tok != "-" && tok != ".") {
            if (tok.size() > 2 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
                char* end = nullptr;
                errno = 0;
                int64_t iv = std::strtoll(tok.c_str() + 2, &end, 16);
                if (end && *end == '\0' && errno != ERANGE) return Val::make_int(iv);
            }
            {
                char* end = nullptr;
                errno = 0;
                int64_t iv = std::strtoll(tok.c_str(), &end, 10);
                if (end && *end == '\0' && errno != ERANGE) {
                    return Val::make_int(iv);
                }
            }
            // Try float (must start with digit, '.', '+', or '-')
            char c0 = tok[0];
            if (std::isdigit(static_cast<unsigned char>(c0)) || c0 == '+' || c0 == '-' || c0 == '.') {
                if (tok == "+inf.0") return Val::make_float(std::numeric_limits<double>::infinity());
                if (tok == "-inf.0") return Val::make_float(-std::numeric_limits<double>::infinity());
                if (tok == "+nan.0" || tok == "-nan.0") return Val::make_float(std::numeric_limits<double>::quiet_NaN());
                char* end = nullptr;
                double dv = std::strtod(tok.c_str(), &end);
                if (end && *end == '\0') {
                    return Val::make_float(dv);
                }
            }
        }
        return make_symbol(tok);
    }

    Val parse_atom() {
        std::string tok;
        while (!eof() && !is_delimiter(peek())) {
            tok.push_back(advance());
        }
        return parse_atom_token(tok);
    }

    // Look ahead from current position (inside `[ ... ]`) to detect whether top-level `,`
    // separators are present (e.g., `[2:6, :]` or `[2 : 6, : : -1]`).
    bool has_top_level_comma_in_bracket() const {
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        for (size_t i = pos_; i < src_.size(); ++i) {
            char c = src_[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') {
                in_str = true;
            } else if (c == ';') {
                while (i < src_.size() && src_[i] != '\n') ++i;
            } else if (c == '(' || c == '[' || c == '{') {
                ++depth;
            } else if (c == ')' || c == ']' || c == '}') {
                if (depth == 0) return false;
                --depth;
            } else if (c == ',' && depth == 0) {
                return true;
            }
        }
        return false;
    }

    // Parse curly-brace infix expression:
    //   {(a+b)*c}  -> (infix "(a+b)*c")
    //   {W @ x + b} -> (infix "W @ x + b")
    Val parse_curly_infix() {
        uint32_t start_line = static_cast<uint32_t>(line_);
        uint32_t start_col = static_cast<uint32_t>(col_);
        advance();  // consume '{'
        std::string raw;
        int depth = 1;
        bool in_str = false;
        bool esc = false;
        while (!eof()) {
            char c = advance();
            if (in_str) {
                raw.push_back(c);
                if (esc) {
                    esc = false;
                } else if (c == '\\') {
                    esc = true;
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (c == '"') {
                in_str = true;
                raw.push_back(c);
            } else if (c == '{') {
                ++depth;
                raw.push_back(c);
            } else if (c == '}') {
                --depth;
                if (depth == 0) {
                    Val res = make_cons(make_symbol("infix"),
                                        make_cons(make_string(std::move(raw)), Val::nil()));
                    res.as_cons()->set_loc(start_line, start_col);
                    return res;
                }
                raw.push_back(c);
            } else {
                raw.push_back(c);
            }
        }
        error("unterminated '{...}' infix expression");
    }

    Val parse_slice_atom() {
        if (eof()) error("unexpected end of input inside '[...]'");
        char c = peek();
        if (c == '(') return parse_list(')');
        if (c == '[') return parse_bracket_slice();
        if (c == '{') return parse_curly_infix();
        if (c == '\'' || c == '`' || c == '"' || c == '#') return parse_expr();
        std::string tok;
        while (!eof() && !is_delimiter(peek()) && peek() != ':') {
            tok.push_back(advance());
        }
        if (tok.empty()) error(std::string("unexpected character inside '[...]': ") + c);
        return parse_atom_token(tok);
    }

    static Val make_quoted(Val inner) {
        return make_cons(make_symbol("quote"), make_cons(std::move(inner), Val::nil()));
    }

    // Parse PyTorch / NumPy bracket slice syntax:
    //   [2:6, :]       -> (list '%slice-spec (list 'slice 2 6 #f) (list 'slice #f #f #f))
    //   [0, 3]         -> (list '%slice-spec 0 3)
    //   [i:j:2, -1]    -> (list '%slice-spec (list 'slice i j 2) -1)
    //   [..., None, :] -> (list '%slice-spec '... 'None (list 'slice #f #f #f))
    Val parse_bracket_slice() {
        uint32_t start_line = static_cast<uint32_t>(line_);
        uint32_t start_col = static_cast<uint32_t>(col_);
        advance();  // consume '['
        const bool comma_sep = has_top_level_comma_in_bracket();
        auto skip_opt_ws = [&]() {
            if (comma_sep) skip_ws_and_comments();
        };

        std::vector<Val> items;
        while (!eof()) {
            skip_ws_and_comments();
            if (eof()) error("unterminated slice '[...]'");
            if (peek() == ']') {
                advance();
                break;
            }
            if (peek() == ',') {
                advance();
                continue;
            }

            Val p0 = Val::make_bool(false);
            bool has0 = false;
            if (peek() != ':' && peek() != ',' && peek() != ']') {
                p0 = parse_slice_atom();
                has0 = true;
            }
            skip_opt_ws();

            if (!eof() && peek() == ':') {
                advance();  // 1st ':'
                skip_opt_ws();
                Val p1 = Val::make_bool(false);
                if (!eof() && peek() != ':' && peek() != ',' && peek() != ']' &&
                    (comma_sep || !std::isspace(static_cast<unsigned char>(peek())))) {
                    p1 = parse_slice_atom();
                }
                skip_opt_ws();
                Val p2 = Val::make_bool(false);
                if (!eof() && peek() == ':') {
                    advance();  // 2nd ':'
                    skip_opt_ws();
                    if (!eof() && peek() != ',' && peek() != ']' &&
                        (comma_sep || !std::isspace(static_cast<unsigned char>(peek())))) {
                        p2 = parse_slice_atom();
                    }
                }
                // (list 'slice p0 p1 p2)
                Val slice_expr = make_cons(
                    make_symbol("list"),
                    make_cons(make_quoted(make_symbol("slice")),
                              make_cons(has0 ? std::move(p0) : Val::make_bool(false),
                                        make_cons(std::move(p1),
                                                  make_cons(std::move(p2), Val::nil())))));
                items.push_back(std::move(slice_expr));
            } else {
                if (!has0) error("empty slice item inside '[...]'");
                if (p0.is_symbol()) {
                    const std::string& nm = p0.as_symbol()->name();
                    if (nm == "..." || nm == "None" || nm == "none") {
                        p0 = make_quoted(std::move(p0));
                    }
                }
                items.push_back(std::move(p0));
            }

            skip_ws_and_comments();
            if (!eof() && peek() == ',') {
                advance();
            } else if (!eof() && peek() == ']') {
                advance();
                break;
            } else if (comma_sep && !eof()) {
                error("expected ',' or ']' in slice '[...]'");
            }
        }

        // (list '%slice-spec item1 item2 ...)
        Val res = Val::nil();
        for (auto it = items.rbegin(); it != items.rend(); ++it) {
            res = make_cons(std::move(*it), std::move(res));
        }
        Val out = make_cons(make_symbol("list"),
                            make_cons(make_quoted(make_symbol("%slice-spec")), std::move(res)));
        out.as_cons()->set_loc(start_line, start_col);
        return out;
    }

    const std::string& src_;
    std::string filename_;
    size_t pos_ = 0;
    size_t line_ = 1;
    size_t col_ = 1;
    size_t depth_ = 0;
};

}  // namespace

std::vector<Val> read_all(const std::string& source, const std::string& filename) {
    Parser p(source, filename);
    return p.parse_all();
}

Val read_one(const std::string& source) {
    auto forms = read_all(source, "<input>");
    if (forms.empty()) return Val::make_void();
    return forms.front();
}

int check_parens_balance(const std::string& source) {
    int depth = 0;
    bool in_str = false;
    bool escape = false;
    bool in_line_comment = false;
    int block_comment = 0;
    for (size_t i = 0; i < source.size(); ++i) {
        char c = source[i];
        if (in_line_comment) {
            if (c == '\n') in_line_comment = false;
            continue;
        }
        if (block_comment > 0) {
            if (c == '#' && i + 1 < source.size() && source[i + 1] == '|') {
                ++block_comment;
                ++i;
            } else if (c == '|' && i + 1 < source.size() && source[i + 1] == '#') {
                --block_comment;
                ++i;
            }
            continue;
        }
        if (in_str) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == ';') {
            in_line_comment = true;
        } else if (c == '#' && i + 1 < source.size() && source[i + 1] == '|') {
            ++block_comment;
            ++i;
        } else if (c == '"') {
            in_str = true;
        } else if (c == '(' || c == '[' || c == '{') {
            ++depth;
        } else if (c == ')' || c == ']' || c == '}') {
            --depth;
            if (depth < 0) return depth;
        }
    }
    if (in_str || block_comment > 0) return depth + 1;
    return depth;
}

}  // namespace litorch
