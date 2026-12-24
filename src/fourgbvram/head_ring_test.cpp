// src/fourgbvram/head_ring_test.cpp - HeadRing: a request's rows are its own tokens', whatever came before it and
// whichever of them were guessed first, and a card that gets only the rows send() names always holds them.
//
//   g++ -std=c++20 src/fourgbvram/head_ring_test.cpp -o head_ring_test && ./head_ring_test
#include "head_ring.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

using strata::fourgbvram::HeadRing;

namespace {

constexpr int kCard = 64, kRing = 16, kVocab = 1000, kBase = kCard - kRing;

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

// The card's side: the ring's rows as they were sent, each by its token.
struct Card {
    std::vector<int32_t> rows;
    int sent = 0;
    Card() {
        for (int s = kBase; s < kCard; ++s) rows.push_back(s);
    }
    void get(HeadRing& r) {
        r.send([&](int first, int count) {
            for (int k = first; k < first + count; ++k, ++sent) rows[(size_t) k] = r.token((size_t) (kBase + k));
        });
    }
    bool has(const HeadRing& r) const {
        for (int k = 0; k < kRing; ++k)
            if (rows[(size_t) k] != r.token((size_t) (kBase + k))) return false;
        return true;
    }
};

HeadRing fresh() {
    HeadRing r;
    r.init(kCard, kRing, kVocab);
    return r;
}

bool same(const HeadRing& a, const HeadRing& b) {
    for (size_t s = 0; s < kCard; ++s)
        if (a.token(s) != b.token(s)) return false;
    for (size_t t = 0; t < kVocab; ++t)
        if (a.row(t) != b.row(t)) return false;
    return true;
}

// Every row has one token and every token on the card says which row it is.
bool whole(const HeadRing& r) {
    int on = 0;
    for (size_t t = 0; t < kVocab; ++t)
        if (r.row(t) >= 0) {
            ++on;
            if (r.token((size_t) r.row(t)) != (int32_t) t) return false;
        }
    for (size_t s = 0; s < (size_t) kBase; ++s)
        if (r.token(s) != (int32_t) s) return false;
    return on == kCard;
}

std::vector<int32_t> text(std::mt19937& rng, int n) {
    std::vector<int32_t> t((size_t) n);
    // a few ids that are no tokens among them: a picture's rows, and one past the vocabulary
    for (int32_t& x : t) x = rng() % 50 == 0 ? (rng() % 2 ? -1 : kVocab) : (int32_t) (rng() % kVocab);
    return t;
}

}   // namespace

int main() {
    std::mt19937 rng(11);

    {   // the oldest goes first, and a token that is there already moves nothing
        HeadRing r = fresh();
        check(r.on() && !HeadRing().on() && whole(r) && !r.stale(), "a new ring has the first rows");
        const std::vector<int32_t> t = {500, 3, 501, 500};
        r.take(t.data(), 4);
        check(r.row(500) == kBase && r.row(501) == kBase + 1 && r.row(3) == 3 && r.row(kBase) == -1, "rows taken in turn");
        std::vector<int32_t> more;
        for (int k = 0; k < kRing - 1; ++k) more.push_back(600 + k);
        r.take(more.data(), (int64_t) more.size());
        check(r.row(500) == -1 && r.row(501) == kBase + 1 && whole(r), "the oldest one's row is given away first");
    }

    // Requests one after the other, each going on from some of its tokens (none, for a new chat): with restart() the
    // ring at every point is the one a process that had only this request would have.
    HeadRing r = fresh();
    Card card;
    bool differed = false;   // without restart() it is not, or this shows nothing
    for (int round = 0; round < 2000; ++round) {
        const std::vector<int32_t> t = text(rng, 1 + (int) (rng() % 60));
        const int64_t n = (int64_t) t.size(), from = rng() % 2 ? 0 : (int64_t) (rng() % (unsigned) n);
        HeadRing kept = r, alone = fresh();
        kept.take(t.data() + from, n - from);
        r.restart(t.data(), from);
        card.get(r);
        alone.take(t.data(), from);
        check(same(r, alone), "a request starts from its own tokens");
        for (int64_t i = from; i < n;) {   // read and written a few tokens at a call
            const int64_t m = std::min<int64_t>(1 + (int64_t) (rng() % 5), n - i);
            r.take(t.data() + i, m);
            alone.take(t.data() + i, m);
            card.get(r);
            check(same(r, alone) && whole(r), "a request's rows are a function of its tokens");
            check(card.has(r) && !r.stale(), "the card has the rows as they are");
            i += m;
        }
        differed = differed || !same(kept, alone);
    }
    check(differed, "a ring that is not started again depends on what came before");

    // The same tokens written one by one, and in windows of guesses, right and wrong: each token's logits see the rows
    // they see when it goes by itself, and a wrong guess leaves nothing behind.  As Engine::window() and keep() do it.
    int wrong = 0, moved = 0;
    for (int round = 0; round < 2000; ++round) {
        const std::vector<int32_t> t = text(rng, 1 + (int) (rng() % 60));
        HeadRing alone = fresh();
        r.restart(nullptr, 0);
        card.get(r);
        for (size_t i = 0; i < t.size();) {
            const size_t most = std::min<size_t>(1 + rng() % 5, t.size() - i), right = 1 + rng() % most;   // right: with the first
            std::vector<HeadRing::Change> late;
            r.take(&t[i], 1);
            card.get(r);
            alone.take(&t[i], 1);
            check(same(r, alone) && card.has(r), "a window's first token has the rows it has by itself");
            for (size_t k = 1; k < most; ++k) {
                const int32_t guess = k < right ? t[i + k] : (int32_t) (rng() % kVocab);
                const HeadRing before = r;
                late.push_back(r.next(guess));
                card.get(r);
                check(whole(r) && card.has(r), "the card has a guess's rows");
                HeadRing undone = r;   // what head_logits() makes of the rows of the tokens before
                undone.back(late.back());
                check(same(undone, before), "back() undoes next()");
                moved += late.back().row >= 0;
                if (k >= right) continue;
                alone.take(&t[i + k], 1);
                check(same(r, alone), "a right guess has the rows it has by itself");
            }
            for (size_t k = most; k > right; --k, ++wrong) {
                r.back(late.back());
                late.pop_back();
            }
            card.get(r);
            check(same(r, alone) && card.has(r) && whole(r), "wrong guesses leave nothing behind");
            i += right;
        }
    }
    check(wrong > 1000 && moved > 1000, "the windows had wrong guesses, and guesses that took a row");

    {   // the same request again: the card gets nothing for the tokens it has
        const std::vector<int32_t> t = text(rng, 40);
        r.restart(t.data(), 40);
        card.get(r);
        const int before = card.sent;
        r.restart(t.data(), 40);
        check(!r.stale(), "nothing to send");
        card.get(r);
        check(card.sent == before && card.has(r), "only the rows that changed are sent");
    }

    std::printf("head ring: %d checks passed\n", checks);
    return 0;
}
