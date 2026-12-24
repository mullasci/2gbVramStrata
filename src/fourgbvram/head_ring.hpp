// src/fourgbvram/head_ring.hpp - the tokens whose rows of the output's matrix are on the card (--head-ring).
//
// With --head-rows the card holds some of the output's rows and the CPU computes the others, and a guess can only be a
// token the card has the row of.  The card's first rows are the vocabulary's first tokens and stay; its last ones, the
// ring, take the tokens of the context as it goes, the oldest one's row given away first.
//
// The card's product and the CPU's round differently, so which token is where reaches the last bits of the logits, and
// now and then an answer's next token.  An answer has to be a function of its request alone, so a request starts the
// ring again from the tokens it goes on from (restart()): kept from one request to the next, it made Qwen4's greedy
// answer to the same prompt depend on the chats before it (docs/BENCH-2GB.md, Appendix W).  And a guess joins it only
// for its own logits (next()), and leaves it when it was wrong (back()): a token's logits are those with the rows of
// the tokens up to it, whether it went through the model in a window or by itself, which follows the clock.
//
// Nothing here knows the card: the engine sends the rows that send() names.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace strata::fourgbvram {

class HeadRing {
public:
    /// The card has the rows of tokens 0 to card - 1, of a vocabulary of `vocab`; the last `ring` rows are the ring.
    void init(int card, int ring, int vocab) {
        base_ = card - ring;
        next_ = 0;
        token_.resize((size_t) card);
        std::iota(token_.begin(), token_.end(), 0);
        row_.assign((size_t) vocab, -1);
        std::iota(row_.begin(), row_.begin() + card, 0);
        sent_.assign(token_.begin() + base_, token_.end());
    }
    /// False: no ring, and row s is token s.
    bool on() const { return !token_.empty(); }
    int base() const { return base_; }                         ///< the ring's first row
    int rows() const { return (int) sent_.size(); }            ///< the ring's rows
    int32_t token(size_t row) const { return token_[row]; }    ///< the token of one of the card's rows
    int32_t row(size_t token) const { return row_[token]; }    ///< the card's row of a token, -1 without one

    /// What next() changed: the card's row that the token got, and the token that had it.  row -1: nothing.
    struct Change {
        int row = -1;
        int32_t was = 0;
    };
    /// The context's next token.  One the card has no row of gets the ring's oldest; an id that is no token (a
    /// picture's rows have ids below zero) gets none.
    Change next(int32_t t) {
        if (t < 0 || (size_t) t >= row_.size() || row_[(size_t) t] >= 0) return {};
        const Change c{base_ + next_, token_[(size_t) (base_ + next_)]};
        set(c.row, t);
        next_ = (next_ + 1) % rows();
        return c;
    }
    /// The ring as it was before the last next(), which returned c: its token was a wrong guess.
    void back(const Change& c) {
        if (c.row < 0) return;
        set(c.row, c.was);
        next_ = c.row - base_;
    }
    /// The context's next tokens, one after the other.
    void take(const int32_t* tokens, int64_t n) {
        for (int64_t i = 0; i < n; ++i) next(tokens[i]);
    }
    /// The ring as init() and take() of these tokens leave it, whatever it took since.
    void restart(const int32_t* tokens, int64_t n) {
        for (size_t s = (size_t) base_; s < token_.size(); ++s) row_[(size_t) token_[s]] = -1;
        for (size_t s = (size_t) base_; s < token_.size(); ++s) row_[s] = token_[s] = (int32_t) s;
        next_ = 0;
        take(tokens, n);
    }
    /// True: the card does not have all of the ring's rows as they are now.
    bool stale() const { return !std::equal(sent_.begin(), sent_.end(), token_.begin() + base_); }
    /// put(first, count) for each run of the ring's rows, counted from its first, whose token is not the one the card
    /// has there.  They are the card's then.
    template<class Put>
    void send(Put&& put) {
        const int32_t* now = token_.data() + base_;
        for (int k = 0, j; k < rows(); k = j) {
            for (j = k; j < rows() && now[j] != sent_[(size_t) j]; ++j) {}
            if (j > k) put(k, j - k);
            else ++j;
        }
        std::copy(now, now + rows(), sent_.begin());
    }

private:
    void set(int row, int32_t t) {
        row_[(size_t) token_[(size_t) row]] = -1;
        token_[(size_t) row] = t;
        row_[(size_t) t] = row;
    }

    int base_ = 0, next_ = 0;
    std::vector<int32_t> token_, row_;   // the card's rows' tokens, and each token's row
    std::vector<int32_t> sent_;          // the ring's rows' tokens as the card has them
};

}   // namespace strata::fourgbvram
