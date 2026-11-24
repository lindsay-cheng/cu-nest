#include "cunest/esicup.hpp"
#include "cunest/bitboard.hpp"
#include "cunest/geometry.hpp"
#include "cunest/kits.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace cunest {

namespace {

struct Json {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    const Json* get(const std::string& key) const {
        if (kind != Kind::Object) {
            return nullptr;
        }
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class Parser {
public:
    explicit Parser(const std::string& text) : s_(text) {}

    Json parse() {
        Json v = value();
        ws();
        if (i_ != s_.size()) {
            throw std::runtime_error("trailing json content");
        }
        return v;
    }

private:
    void ws() {
        while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) {
            ++i_;
        }
    }

    char peek() {
        ws();
        if (i_ >= s_.size()) {
            throw std::runtime_error("unexpected end of json");
        }
        return s_[i_];
    }

    void expect(char c) {
        if (peek() != c) {
            throw std::runtime_error(std::string("expected '") + c + "' in json");
        }
        ++i_;
    }

    std::string string_lit() {
        expect('"');
        std::string out;
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\' && i_ + 1 < s_.size()) {
                ++i_;
                const char e = s_[i_];
                out.push_back(e == 'n' ? '\n' : e == 't' ? '\t' : e);
                if (e == 'u') {
                    i_ += 4;
                }
            } else {
                out.push_back(s_[i_]);
            }
            ++i_;
        }
        ++i_;
        return out;
    }

    Json value() {
        const char c = peek();
        Json v;
        if (c == '{') {
            ++i_;
            v.kind = Json::Kind::Object;
            if (peek() == '}') {
                ++i_;
                return v;
            }
            for (;;) {
                std::string key = string_lit();
                expect(':');
                v.obj.emplace(std::move(key), value());
                if (peek() == ',') {
                    ++i_;
                    continue;
                }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            ++i_;
            v.kind = Json::Kind::Array;
            if (peek() == ']') {
                ++i_;
                return v;
            }
            for (;;) {
                v.arr.push_back(value());
                if (peek() == ',') {
                    ++i_;
                    continue;
                }
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            v.kind = Json::Kind::String;
            v.str = string_lit();
            return v;
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            v.kind = Json::Kind::Bool;
            v.b = true;
            return v;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            v.kind = Json::Kind::Bool;
            return v;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            return v;
        }
        size_t used = 0;
        v.num = std::stod(s_.substr(i_, 32), &used);
        if (used == 0) {
            throw std::runtime_error("bad json number");
        }
        i_ += used;
        v.kind = Json::Kind::Number;
        return v;
    }

    const std::string& s_;
    size_t i_ = 0;
};

Ring ring_from(const Json& pts) {
    Ring r;
    for (const auto& p : pts.arr) {
        if (p.arr.size() >= 2) {
            r.push_back({static_cast<float>(p.arr[0].num), static_cast<float>(p.arr[1].num)});
        }
    }
    return clean_ring(r, 1e-7f);
}

}

Instance load_esicup_json(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    const Json root = Parser(text).parse();

    Instance inst;
    if (const Json* n = root.get("name")) {
        inst.name = n->str;
    }
    if (const Json* h = root.get("strip_height")) {
        inst.strip_height = h->num;
    }
    const Json* items = root.get("items");
    if (items == nullptr || inst.strip_height <= 0.0) {
        throw std::runtime_error("not a strip packing instance: " + path);
    }
    for (const auto& item : items->arr) {
        const Json* shape = item.get("shape");
        if (shape == nullptr) {
            continue;
        }
        Polygon base;
        const Json* data = shape->get("data");
        if (data == nullptr) {
            continue;
        }
        if (data->kind == Json::Kind::Array) {
            base.vertices = ring_from(*data);
        } else if (const Json* outer = data->get("outer")) {
            base.vertices = ring_from(*outer);
            if (const Json* inner = data->get("inner")) {
                for (const auto& h : inner->arr) {
                    base.holes.push_back(ring_from(h));
                }
            }
        }
        if (base.vertices.size() < 3) {
            continue;
        }
        base.rotations_deg = {0.0f};
        if (const Json* orient = item.get("orientation")) {
            if (const Json* rot = orient->get("rotation")) {
                if (const Json* angles = rot->get("angles")) {
                    base.rotations_deg.clear();
                    for (const auto& a : angles->arr) {
                        base.rotations_deg.push_back(static_cast<float>(a.num));
                    }
                }
            }
        } else if (const Json* allowed = item.get("allowed_orientations")) {
            base.rotations_deg.clear();
            for (const auto& a : allowed->arr) {
                base.rotations_deg.push_back(static_cast<float>(a.num));
            }
        }
        if (base.rotations_deg.empty()) {
            base.rotations_deg = {0.0f};
        }
        const int demand = item.get("demand") ? static_cast<int>(item.get("demand")->num) : 1;
        const int type_id = inst.item_types++;
        base.color = palette_color(type_id);
        base.name = inst.name + "_" + std::to_string(type_id);
        const double area = polygon_area(base);
        for (int d = 0; d < demand; ++d) {
            Polygon p = base;
            p.id = static_cast<int>(inst.parts.size());
            inst.parts.push_back(std::move(p));
            inst.total_area += area;
        }
    }
    return inst;
}

StripPlan plan_strip(const Instance& inst, int target_h_cells, double width_factor, size_t sheet_byte_budget) {
    StripPlan plan;
    plan.sheet_h = std::max(8, target_h_cells);
    plan.scale = static_cast<float>(static_cast<double>(plan.sheet_h) / inst.strip_height);
    double max_extent = 0.0;
    for (const auto& p : inst.parts) {
        float x0 = std::numeric_limits<float>::max();
        float y0 = x0;
        float x1 = std::numeric_limits<float>::lowest();
        float y1 = x1;
        for (const auto& v : p.vertices) {
            x0 = std::min(x0, v.x);
            y0 = std::min(y0, v.y);
            x1 = std::max(x1, v.x);
            y1 = std::max(y1, v.y);
        }
        max_extent = std::max(max_extent, static_cast<double>(std::hypot(x1 - x0, y1 - y0)));
    }
    const double s = plan.scale;
    const double lower = inst.total_area * s * s / static_cast<double>(plan.sheet_h);
    int w = static_cast<int>(std::ceil(lower * width_factor + max_extent * s)) + 2;
    const int cap_words = static_cast<int>(sheet_byte_budget / (sizeof(uint64_t) * static_cast<size_t>(plan.sheet_h)));
    w = std::min(w, std::max(64, cap_words * 64));
    plan.sheet_w = std::min(w, 4095);
    return plan;
}

std::string default_data_dir() {
#ifdef CUNEST_DATA_DIR
    return CUNEST_DATA_DIR;
#else
    return "data";
#endif
}

std::vector<std::string> esicup_instance_names() {
    return {"albano", "blaz1", "dagli", "fu", "jakobs1", "jakobs2", "mao", "marques", "shapes0", "shapes1", "shirts", "swim", "trousers"};
}

std::string esicup_path(const std::string& name) {
    return default_data_dir() + "/esicup/" + name + ".json";
}

}
