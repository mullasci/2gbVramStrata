// src/fourgbvram/cold_feed_test.cpp - ColdFeed against a cache whose rows can be checked: every buffer that a layer reads has
// exactly its rows as they were last written, no copy lands in a buffer that is still to be read, and the queue does what it
// is for: in a plain run nothing is copied twice and nothing is waited for.
//
//   g++ -std=c++20 src/fourgbvram/cold_feed_test.cpp -o cold_feed_test && ./cold_feed_test
#include "cold_feed.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

using strata::fourgbvram::ColdFeed;

namespace {

constexpr int kLayers = 5, kChunk = 16;   // layers 1, 3 and 4 have attention; 4 is the draft block's
const std::vector<int> kAttn = {1, 3, 4}, kNext = {-1, 3, -1, 4, 1};

long long checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

struct Sim {
    ColdFeed feed;
    std::vector<std::vector<int>> cache = std::vector<std::vector<int>>(kLayers);   // a row's value: when it was written
    std::vector<std::vector<int>> buffers;
    int now = 0;
    long long copied = 0, waited = 0, read = 0;
    bool reading = false;     // a copy now is one the layer has to wait for

    explicit Sim(int n) : buffers((size_t) n) { feed.open(n, kChunk, kNext); }

    void copy(int b, const ColdFeed::Chunk& c, int from) {
        std::vector<int>& to = buffers[(size_t) b];
        to.resize((size_t) from);
        const std::vector<int>& rows = cache[(size_t) c.il];
        check(c.row + c.rows <= (int64_t) rows.size(), "only rows that are there are copied");
        for (int i = from; i < c.rows; ++i) to.push_back(rows[(size_t) (c.row + i)]);
        copied += c.rows - from;
        if (reading) waited += c.rows - from;
    }
    auto copier() {
        return [this](int b, const ColdFeed::Chunk& c, int from) { copy(b, c, from); };
    }
    // The rows a call of n tokens writes at pos; the ones from there on are gone.
    void write(int64_t pos, int n) {
        ++now;
        for (int il : kAttn) {
            cache[(size_t) il].resize((size_t) pos);
            cache[(size_t) il].insert(cache[(size_t) il].end(), (size_t) n, now);
        }
        if (pos < feed.reach()) feed.drop();
    }
    void attend(int il, int64_t cold, bool again) {
        feed.layer(il, cold, again);
        for (int64_t c0 = 0; c0 < cold; c0 += kChunk) {
            const int m = (int) std::min<int64_t>(cold - c0, kChunk);
            reading = true;
            const int b = feed.take(il, c0, m, copier());
            reading = false;
            const std::vector<int> had = buffers[(size_t) b];
            check((int) had.size() >= m, "the chunk's rows are in the buffer");
            for (int i = 0; i < m; ++i)
                check(had[(size_t) i] == cache[(size_t) il][(size_t) (c0 + i)], "each as it was last written");
            read += m;
            feed.done(cold, copier());
        }
    }
};

}   // namespace

int main() {
    for (const int n : {2, 3, 7, 9})   // a plain run: windows of a token or two, the rows growing
        for (const int64_t start : {40, 70, 200, 1000}) {
            Sim s(n);
            s.write(0, (int) start);
            int64_t pos = start;
            long long reads = 0;
            for (int step = 0; step < 300; ++step) {
                const int64_t cold = (pos - 20) / 4 * 4;
                for (int il : kAttn) {
                    s.feed.ahead(il, cold, s.copier());
                    s.attend(il, cold, false);
                    reads += cold;
                }
                s.write(pos, 1 + step % 2);
                pos += 1 + step % 2;
            }
            check(s.read == reads, "every row is read");
            check(s.copied < reads + 40 * (long long) n * kChunk, "and copied once");
            check(s.waited < reads / 20 + 3000, "ahead of its reading");
        }
    {   // a window in halves: rows that fit the buffers are copied once for both
        Sim s(9);
        s.write(0, 100);
        for (int step = 0; step < 50; ++step)
            for (int il : kAttn)
                for (const bool again : {true, false}) s.attend(il, 5 * kChunk, again);
        check(s.read == 50LL * 3 * 2 * 5 * kChunk && s.copied <= s.read / 2 + 9 * kChunk, "one copy for a window's two halves");
    }
    // Anything a server does: chats that grow, are cut and start again, windows whole, in halves and a token at a time, layers
    // left out (no guess), a prompt batch taking the buffers.
    std::mt19937 rng(3);
    for (int round = 0; round < 400; ++round) {
        Sim s(2 + (int) (rng() % 9));
        int64_t pos = 0;
        s.write(0, 1);
        for (int step = 0; step < 120; ++step) {
            const unsigned what = rng() % 20;
            if (what == 0) pos = (int64_t) (rng() % (unsigned) (pos + 1));        // back to an earlier point, and on
            if (what == 1) s.feed.drop();                                           // the buffers were lent
            if (what <= 3) {                                                        // a prompt
                const int n = 1 + (int) (rng() % 150);
                s.write(pos, n);
                pos += n;
                continue;
            }
            const int64_t cold = std::max<int64_t>(0, (pos - 20) / 4 * 4);
            const int times = 1 + (int) (rng() % 3);
            if (cold > 0)
                for (int il : kAttn) {
                    if (il == 4 && rng() % 4 == 0) continue;
                    if (rng() % 3 == 0) s.feed.ahead(il, cold, s.copier());
                    for (int t = 0; t < times; ++t) s.attend(il, cold, t + 1 < times);
                }
            const int n = 1 + (int) (rng() % 2);
            s.write(pos, n);
            pos += n;
        }
    }
    std::printf("cold feed: %lld checks passed\n", checks);
    return 0;
}
