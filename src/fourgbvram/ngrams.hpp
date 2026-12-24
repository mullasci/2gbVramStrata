// src/fourgbvram/ngrams.hpp - which rows of its n-gram table Qwen4 reads for a token (llama.cpp's build_inp_ple).
//
// A token's n-grams are the token and the ones before it, 2 to n of them, and `per` heads hash each n-gram to a row of the table.
// An end-of-text token before it, or the sequence's start, ends the window: from there back every place holds the end-of-text
// token.
//
// The tokens before a call's own are the ones taken last.  They are kept by position, so a call that goes back (a guess taken
// back, a checkpoint) finds the right ones, and one that starts where none were taken is refused, not answered from wrong ones.
// A state of the sequence is saved with the tokens before it (save()): a long answer or another chat pushes them out.
//
// Nothing here knows the card or the model's file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::fourgbvram {

class Ngrams {
public:
    /// The tokens kept: more than a call's, so that a checkpoint inside a long read still finds the ones before it.
    static constexpr int kRing = 4096;
    /// The tokens saved with a state: an n-gram is at most 8 tokens.
    static constexpr int kKeep = 7;

    int n = 0, per = 0;                ///< the longest n-gram, and the heads of each length from 2 to n
    int32_t eos = 0;                   ///< the token that ends a window
    std::vector<uint64_t> mult;        ///< each place's multiplier in the hash
    std::vector<uint32_t> off, size;   ///< each head's first row in the table, and how many it has

    int heads() const { return (n - 1) * per; }

    /// The token at position p, for a call whose tokens `tok` start at position pos; -1 before the sequence's start.
    int32_t before(int64_t p, int64_t pos, const int32_t* tok) const {
        if (p < 0) return -1;
        if (p >= pos) return tok[p - pos];
        const size_t slot = (size_t) (p % kRing);
        if (at_[slot] != p)
            throw std::runtime_error("Qwen4's n-gram layer has not seen the token at position " + std::to_string(p) +
                                     ", which the call at " + std::to_string(pos) + " follows");
        return tok_[slot];
    }

    /// row(h, at) for each head h of the call's token t: its row of the table.
    template <class Row>
    void rows(int64_t pos, const int32_t* tok, int t, Row&& row) const {
        int64_t ctx[kKeep + 1];
        ctx[0] = tok[t];
        bool cut = false;
        for (int k = 1; k < n; ++k) {   // an EOS, or the sequence's start, ends the window
            const int32_t p = cut ? -1 : before(pos + t - k, pos, tok);
            cut = cut || p < 0 || p == eos;
            ctx[k] = cut ? eos : p;
        }
        for (int g = 2; g <= n; ++g) {
            uint64_t mixed = (uint64_t) ctx[0] * mult[0];
            for (int j = 1; j < g; ++j) mixed ^= (uint64_t) ctx[j] * mult[(size_t) j];
            for (int k = 0; k < per; ++k) {
                const int h = (g - 2) * per + k;
                row(h, mixed % size[(size_t) h] + off[(size_t) h]);
            }
        }
    }

    /// The call's `count` tokens are taken.
    void took(int64_t pos, const int32_t* tok, int count) {
        for (int t = 0; t < count; ++t) put(pos + t, tok[t]);
    }

    /// The kKeep tokens before position pos, for a state kept there: -1 before the sequence's start, kLost where it is gone.
    static constexpr int32_t kLost = INT32_MIN;
    void save(int64_t pos, int32_t* t) const {
        for (int k = 0; k < kKeep; ++k) {
            const int64_t p = pos - kKeep + k;
            t[k] = p < 0 ? -1 : at_[(size_t) (p % kRing)] == p ? tok_[(size_t) (p % kRing)] : kLost;
        }
    }
    void load(int64_t pos, const int32_t* t) {
        for (int k = 0; k < kKeep; ++k)
            if (pos - kKeep + k >= 0 && t[k] != kLost) put(pos - kKeep + k, t[k]);
    }

private:
    void put(int64_t p, int32_t token) {
        tok_[(size_t) (p % kRing)] = token;
        at_[(size_t) (p % kRing)] = p;
    }
    std::vector<int32_t> tok_ = std::vector<int32_t>(kRing);       ///< the tokens taken, by position modulo kRing
    std::vector<int64_t> at_ = std::vector<int64_t>(kRing, -1);    ///< the position of each
};

}  // namespace strata::fourgbvram
