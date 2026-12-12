// report_json.h — a minimal JSON writer for the detectors' report.
//
// Not a general library: it appends to a std::string, tracks where a comma is
// needed, and escapes strings. The report is built once per dispatch, so
// simplicity beats speed here.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

namespace msl {
namespace det {
namespace json {

inline void escape_into(std::string& out, const char* s, size_t n) {
    out.push_back('"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof b, "\\u%04x", c);
                    out += b;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
}

// Builds one JSON object or array body. `first` says whether the next member
// needs a leading comma.
class Writer {
public:
    std::string out;

    Writer& begin_obj() { sep(); out.push_back('{'); stack_[depth_++] = true; return *this; }
    Writer& end_obj() { out.push_back('}'); depth_--; return *this; }
    Writer& begin_arr() { sep(); out.push_back('['); stack_[depth_++] = true; return *this; }
    Writer& end_arr() { out.push_back(']'); depth_--; return *this; }

    // Member name inside an object; the next value call supplies the value.
    Writer& key(const char* k) {
        sep();
        escape_into(out, k, __builtin_strlen(k));
        out.push_back(':');
        after_key_ = true;
        return *this;
    }
    Writer& str(const std::string& s) { sep(); escape_into(out, s.data(), s.size()); return *this; }
    Writer& str(const char* s) { sep(); escape_into(out, s, __builtin_strlen(s)); return *this; }
    Writer& i64(int64_t v) { sep(); out += std::to_string((long long)v); return *this; }
    Writer& u64(uint64_t v) { sep(); out += std::to_string((unsigned long long)v); return *this; }
    Writer& boolean(bool v) { sep(); out += v ? "true" : "false"; return *this; }
    Writer& null() { sep(); out += "null"; return *this; }
    Writer& hex(uint64_t v) {
        sep();
        char b[24];
        snprintf(b, sizeof b, "\"0x%llx\"", (unsigned long long)v);
        out += b;
        return *this;
    }
    // Splices a JSON fragment (already valid) as one value.
    Writer& raw(const std::string& frag) { sep(); out += frag; return *this; }
    // Splices the members of an object body (`"a":1,"b":2`, no braces).
    Writer& members(const std::string& body) {
        if (body.empty()) return *this;
        sep();
        out += body;
        return *this;
    }

private:
    void sep() {
        if (after_key_) { after_key_ = false; return; }
        if (depth_ > 0) {
            if (!stack_[depth_ - 1]) out.push_back(',');
            stack_[depth_ - 1] = false;
        }
    }
    bool stack_[64] = {};
    int depth_ = 0;
    bool after_key_ = false;
};

// Strips the outer braces of a JSON object text and returns the member list,
// or returns false when `obj` is not a braced object. Whitespace around the
// braces is tolerated. An empty object gives an empty body.
inline bool object_body(const std::string& obj, std::string* body) {
    size_t b = 0, e = obj.size();
    while (b < e && (obj[b] == ' ' || obj[b] == '\n' || obj[b] == '\t' || obj[b] == '\r')) b++;
    while (e > b && (obj[e - 1] == ' ' || obj[e - 1] == '\n' || obj[e - 1] == '\t' || obj[e - 1] == '\r')) e--;
    if (e - b < 2 || obj[b] != '{' || obj[e - 1] != '}') return false;
    size_t ib = b + 1, ie = e - 1;
    while (ib < ie && (obj[ib] == ' ' || obj[ib] == '\n' || obj[ib] == '\t' || obj[ib] == '\r')) ib++;
    while (ie > ib && (obj[ie - 1] == ' ' || obj[ie - 1] == '\n' || obj[ie - 1] == '\t' || obj[ie - 1] == '\r')) ie--;
    *body = obj.substr(ib, ie - ib);
    return true;
}

}  // namespace json
}  // namespace det
}  // namespace msl
