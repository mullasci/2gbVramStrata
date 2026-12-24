// src/fourgbvram/cold_feed.hpp - the order in which an attention cache's rows in system RAM go to the card (--kv-resident).
//
// Past its ring a streamed cache's rows are in RAM, and every token reads all of them, a layer after the other, through a few
// buffers on the card.  This is a queue of chunks over those buffers, in the order the attention reads them: a layer's, then
// the next attention layer's, and after the last layer's the first one's again.  A chunk is copied as soon as a buffer has
// nothing left to be read, so the bus works while the card computes and while the CPU computes the experts between two
// attention layers; with a pair of buffers it stood still there (docs/BENCH-2GB.md, Appendix X).
//
// Nothing here knows the card: copy(buffer, chunk, from) starts the copy of a chunk's rows from its `from`th on.  The caller
// orders a buffer's copies and reads (Qwen35::attn_stream()).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::fourgbvram {

class ColdFeed {
public:
    /// Rows [row, row + rows) of attention layer il.
    struct Chunk {
        int il = -1;
        int64_t row = 0;
        int rows = 0;
    };

    /// Buffers of chunk_rows rows each; next[il] is the attention layer that is read after layer il.
    void open(int buffers, int chunk_rows, std::vector<int> next) {
        at_.assign((size_t) buffers, Chunk{});
        chunk_ = chunk_rows;
        next_ = std::move(next);
        hold_ = read_ = fed_ = 0;
        drop();
    }
    bool is_open() const { return !at_.empty(); }
    /// What the queue has is not to be read: another sequence's, or rows that were written since.
    void drop() {
        hold_ = read_ = fed_;
        tail_ = Chunk{};
        reach_ = 0;
    }
    /// No chunk since the last drop() has a row from this one on.
    int64_t reach() const { return reach_; }

    /// Layer il's first `cold` rows are read now, a take() a chunk.  again: right after, they are read once more (a window's
    /// other half, or its next token): they stay in their buffers if those can hold them all.
    void layer(int il, int64_t cold, bool again) {
        again_ = again;
        keep_ = again && cold <= (int64_t) at_.size() * chunk_;
        if (hold_ < read_) {   // the one before kept what it read: these, or a layer's that nothing read again
            const Chunk& first = entry(hold_);
            if (first.il == il && first.row == 0) read_ = hold_;
            else hold_ = read_;
        }
    }
    /// The buffer with rows [row, row + rows) of layer il.  Copied now if the queue does not have them; it then starts again
    /// from here.  The buffer is read until done().
    template<class Copy>
    int take(int il, int64_t row, int rows, Copy&& copy) {
        for (int64_t i = read_; i < fed_; ++i) {
            Chunk& c = entry(i);
            if (c.il != il || c.row != row) continue;
            if (c.rows < rows) {   // a layer's last chunk, copied for an earlier position: the rows it has not
                const int from = c.rows;
                c.rows = rows;
                reach_ = std::max(reach_, row + rows);
                if (i + 1 == fed_) tail_ = c;
                copy(buffer(i), c, from);
            }
            if (i > read_) hold_ = i;   // what comes before it is not wanted
            read_ = i + 1;
            return buffer(i);
        }
        drop();
        put(Chunk{il, row, rows}, copy);
        read_ = fed_;
        return buffer(fed_ - 1);
    }
    /// The read of the last take()'s buffer is on its way, so the buffer can have another chunk behind it: copies until every
    /// buffer has something to be read.
    template<class Copy>
    void done(int64_t cold, Copy&& copy) {
        if (!keep_) hold_ = read_;
        more(tail_.il, cold, again_ && !keep_, copy);
    }
    /// Before layer il is read: its rows on their way, or what comes after those that are.
    template<class Copy>
    void ahead(int il, int64_t cold, Copy&& copy) {
        more(il, cold, false, copy);
    }

private:
    Chunk& entry(int64_t i) { return at_[(size_t) (i % (int64_t) at_.size())]; }
    int buffer(int64_t i) const { return (int) (i % (int64_t) at_.size()); }

    template<class Copy>
    void put(const Chunk& c, Copy& copy) {
        entry(fed_) = tail_ = c;
        reach_ = std::max(reach_, c.row + c.rows);
        copy(buffer(fed_++), c, 0);
    }
    // Goes on after the last chunk copied; an empty queue starts with layer il.  After a layer's last chunk comes the next
    // layer's first, or (again) that layer's own once more.
    template<class Copy>
    void more(int il, int64_t cold, bool again, Copy& copy) {
        while (fed_ - hold_ < (int64_t) at_.size()) {
            int to = il;
            int64_t row = 0;
            if (tail_.il >= 0) {
                to = tail_.il;
                row = tail_.row + tail_.rows;
                if (tail_.rows < chunk_ || row >= cold) {   // (a last chunk that has grown since is take()'s to complete)
                    if (!again) to = next_[(size_t) to];
                    row = 0;
                }
            }
            put(Chunk{to, row, (int) std::min<int64_t>(chunk_, cold - row)}, copy);
        }
    }

    std::vector<Chunk> at_;     // entry i of the queue is in buffer i % buffers
    std::vector<int> next_;
    int chunk_ = 0;
    int64_t hold_ = 0, read_ = 0, fed_ = 0;   // the first entry still wanted, the next to read, the next to copy
    Chunk tail_;                // the last one copied
    int64_t reach_ = 0;
    bool again_ = false, keep_ = false;
};

}   // namespace strata::fourgbvram
