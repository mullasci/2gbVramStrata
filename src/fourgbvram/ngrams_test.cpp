// src/fourgbvram/ngrams_test.cpp - Ngrams: a token's rows are those of the text before it, however the text was cut into calls, wherever the
// sequence went back to, and after a state was saved, pushed out and brought back; and a call that follows tokens nobody gave it is refused.
//
//   g++ -std=c++20 src/fourgbvram/ngrams_test.cpp -o ngrams_test && ./ngrams_test
#include "ngrams.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>

using strata::fourgbvram::Ngrams;
using Tokens = std::vector<int32_t>;
using Rows = std::vector<uint64_t>;

namespace {

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

// Two heads for each length up to n; the first two lengths' numbers are the ones the rows in main() were worked out with.
Ngrams layer(int n) {
    Ngrams g;
    g.n = n, g.per = 2, g.eos = 7;
    const uint64_t mult[] = {0x9E3779B97F4A7C15u, 0xC2B2AE3D27D4EB4Fu, 0x165667B19E3779F9u, 0x27D4EB2F165667C5u, 0x85EBCA77C2B2AE63u, 3u, 0xFFFFFFFFFFFFFFFFu, 11u};
    g.mult.assign(mult, mult + n);
    const uint32_t size[] = {1000003u, 999983u, 500009u, 65537u};
    uint32_t at = 0;
    for (int h = 0; h < g.heads(); ++h) g.size.push_back(size[h % 4]), g.off.push_back(at), at += size[h % 4];
    return g;
}

// The rule on the whole text at once: back from the token until the window is full, the text starts or an EOS is there.
Rows want(const Ngrams& g, const Tokens& text, size_t t) {
    std::vector<uint64_t> w = {(uint64_t) text[t]};
    for (size_t i = t; (int) w.size() < g.n && i > 0 && text[i - 1] != g.eos; --i) w.push_back((uint64_t) text[i - 1]);
    w.resize((size_t) g.n, (uint64_t) g.eos);
    Rows out;
    for (int len = 2; len <= g.n; ++len) {
        uint64_t hash = 0;
        for (int j = 0; j < len; ++j) hash ^= w[(size_t) j] * g.mult[(size_t) j];
        for (int k = 0; k < g.per; ++k) out.push_back(hash % g.size[out.size()] + g.off[out.size()]);
    }
    return out;
}

// One call: `count` tokens of the text from position pos, each checked, then taken.
void call(Ngrams& g, const Tokens& text, int64_t pos, int count, const char* what) {
    for (int t = 0; t < count; ++t) {
        Rows got((size_t) g.heads(), UINT64_MAX);
        g.rows(pos, text.data() + pos, t, [&](int h, uint64_t row) { got[(size_t) h] = row; });
        check(got == want(g, text, (size_t) pos + (size_t) t), what);
    }
    g.took(pos, text.data() + pos, count);
}

bool refused(const Ngrams& g, const Tokens& text, int64_t pos) {
    try {
        g.rows(pos, text.data() + pos, 0, [](int, uint64_t) {});
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

Tokens text_of(size_t n, std::mt19937& rng) {   // few different tokens, so n-grams come again; one in twelve ends a text
    Tokens t(n);
    for (int32_t& x : t) x = rng() % 12 == 0 ? 7 : (int32_t) (rng() % 60) * 4001;
    return t;
}

}  // namespace

int main() {
    {   // rows worked out apart from this code (whole numbers without bounds, cut to 64 bits)
        const Tokens text = {5, 248000, 7, 12, 12, 100000};
        const uint64_t rows[][4] = {{611592, 1288114, 2091063, 2547782}, {747805, 1281931, 2018203, 2564186}, {77425, 1468172, 2152924, 2551646},
                                    {177780, 1961287, 2171272, 2513961}, {133513, 1175053, 2372500, 2532403}, {214726, 1305222, 2206853, 2540226}};
        const Ngrams g = layer(3);
        for (int t = 0; t < 6; ++t) g.rows(0, text.data(), t, [&](int h, uint64_t row) { check(row == rows[t][h], "the rows of a known text"); });
    }
    std::mt19937 rng(3);
    for (const int n : {2, 3, 8}) {
        Ngrams g = layer(n);
        Tokens text = text_of(12000, rng);
        std::vector<int32_t> kept((size_t) Ngrams::kKeep), start(kept);
        g.save(0, start.data());
        check(std::count(start.begin(), start.end(), -1) == Ngrams::kKeep, "nothing comes before the start");
        int64_t pos = 0;
        while (pos < 9000) {   // a prompt in batches, then a token or a few at a time, as far as the ring goes and twice again
            const int m = (int) std::min<int64_t>(9000 - pos, pos < 3000 ? 1 + rng() % 300 : 1 + rng() % 3);
            call(g, text, pos, m, "calls one after the other");
            pos += m;
            if (pos >= 700 && kept[0] == 0 && kept[6] == 0) g.save(700, kept.data());   // a checkpoint inside the read
        }
        for (int back : {1, 2, 3, 900}) {   // guesses taken back, and an edited message: other tokens from there on
            pos -= back;
            const Tokens other = text_of(text.size() - (size_t) pos, rng);
            std::copy(other.begin(), other.end(), text.begin() + pos);
            call(g, text, pos, back + 5, "after going back");
            pos += back + 5;
        }
        check(refused(g, text, 700), "tokens pushed out are not made up");   // 8,000 tokens later the ring has others there
        g.load(700, kept.data());
        call(g, text, 700, 40, "from a saved state");
        g.load(0, start.data());
        const Tokens chat = text_of(3000, rng);   // another chat takes the places of the first
        call(g, chat, 0, 3000, "a new chat");
        g.load(700, kept.data());
        call(g, text, 700, 40, "back in the first chat");
        std::vector<int32_t> again((size_t) Ngrams::kKeep);
        g.save(700, again.data());
        check(again == kept, "a state saved again is the same");
        const Ngrams fresh = layer(n);
        check(refused(fresh, text, 1) && !refused(fresh, text, 0), "a layer that has seen nothing starts at the start only");
        fresh.save(5, again.data());
        check(again[0] == -1 && again[1] == -1 && again[2] == Ngrams::kLost && again[6] == Ngrams::kLost, "what is gone is saved as gone");
        Ngrams other = layer(n);
        other.load(5, again.data());
        check(refused(other, text, 5), "and stays gone");
    }
    std::printf("ngrams_test: %d checks passed\n", checks);
    return 0;
}
