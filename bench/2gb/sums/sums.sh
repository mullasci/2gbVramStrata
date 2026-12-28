#!/bin/bash
# sums.sh - prompt batches with the block sums of the rounded inputs (src/fourgbvram/mmq.cu) against llama.cpp's (the same build with
# STRATA_FOURGBVRAM_MMQ_SUMS=float).  In ~/2gbvram/sums, src: this repository at the commit measured; lsrc: a copy for ll/stages.patch.py.
#   build  both builds, the tests' too     unit   qbits.cu, and fourgbvram_mmq_paths_test both ways
#   bits   the old sums give the build before the change (ck) to the bit; an answer from a checkpoint is the one from the first token
#   speed  reading 2,541, 3,900 and 32,000 tokens, both models, three runs each, old and new in turn (suite sums-read)
#   exact  ll.sh's passes b and bx with the new sums: each part's error, and the distance from the exact reading (one run)
#   gate   the quality gate, both models (suite sums-gate)
# It stops where one of the first three fails.  About three hours.  PARTS chooses, TESTS the prompts of speed.  Log sums.txt.
set -u
W=~/2gbvram; H=$W/sums; D=/mnt/AI-models/2gbvram/ll; cd $H || exit 1; export PYTHONPATH=$W/pylib; say() { echo "$(date "+%F %T") $*"; }
exec 9<>$W/bench.lock
Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
conf() { nice -n 19 cmake -G Ninja -S $1 -B $2 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61-real \
  -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_FOURGBVRAM_MMQ=ON -DSTRATA_GGML_DIR=$W/llama.cpp -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_LINKER_TYPE=MOLD "${@:3}"; }
for p in ${PARTS:-build unit bits speed exact gate}; do case $p in
build) flock 9; grep -q STRATA_STAGES lsrc/src/fourgbvram/qwen35.cpp || python3 lsrc/bench/2gb/ll/stages.patch.py lsrc || exit 1
    { conf src build -DSTRATA_BUILD_TESTS=ON && nice -n 19 cmake --build build -j 16 --target strata-fourgbvram fourgbvram_mmq_paths_test fourgbvram_mmq_tiles_test; } > build.log 2>&1 || { say "build failed"; exit 1; }
    { conf lsrc lbuild && nice -n 19 cmake --build lbuild -j 16 --target fourgbvram_logits_dump; } > lbuild.log 2>&1 || { say "lbuild failed"; exit 1; }
    nvcc -std=c++17 -O2 -ccbin g++-13 --generate-code arch=compute_61,code=sm_61 -I src/src/fourgbvram src/bench/2gb/sums/qbits.cu $(find build -name 'libstrata_fourgbvram_mmq.a') \
        $(find build -name 'libggml-base*' | head -1) -Xlinker -rpath -Xlinker $(dirname $(find $H/build -name 'libggml-base*' | head -1)) -lcublas -o qbits > qbits.log 2>&1 || { say "qbits failed"; tail -5 qbits.log; exit 1; }
    say "built"; flock -u 9 ;;
unit) flock 9; ./qbits new.bin && STRATA_FOURGBVRAM_MMQ_SUMS=float ./qbits old.bin && python3 src/bench/2gb/sums/qbits.py new.bin old.bin > qbits.txt; rc=$?; say "qbits: exit $rc, $(tail -1 qbits.txt)"
    ./$(cd $H; find build -name fourgbvram_mmq_paths_test -type f) > paths-new.txt 2>&1; r2=$?; STRATA_FOURGBVRAM_MMQ_SUMS=float ./$(find build -name fourgbvram_mmq_paths_test -type f) > paths-old.txt 2>&1; say "mmq_paths_test: exit $r2, with the old sums $?"
    ./$(find build -name fourgbvram_mmq_tiles_test -type f) > tiles.txt 2>&1; r3=$?; say "mmq_tiles_test: exit $r3"
    flock -u 9; [ $rc = 0 ] && [ $r2 = 0 ] && { [ $r3 = 0 ] || [ $r3 = 77 ]; } || { say "stopped"; exit 1; } ;;
bits) flock 9; STRATA_FOURGBVRAM_MMQ_SUMS=float python3 src/bench/2gb/rows/bits.py ck sums > bits.txt 2>&1; say "bits: $(tail -1 bits.txt)"; flock -u 9
    grep -q "the same tokens and the same prob" bits.txt || { say "stopped"; exit 1; }
    for m in q36 q4; do python3 src/bench/2gb/ck/same_from_start.py $m sums > same-$m.txt 2>&1; rc=$?; say "$m same from the start: exit $rc"; [ $rc = 0 ] || exit 1; done ;;
speed) sed -e '/flock 9/d' -e 's/"$(cat "$ids")"/"@$ids"/' $W/bench/ebench.sh > ebench-locked.sh; grep -q '"@$ids"' ebench-locked.sh || { say "ebench.sh has changed"; exit 1; }   # 32,000 ids do not fit in one argument
    chmod +x ebench-locked.sh; flock 9
    for m in q36 q4; do M=$Q36 a="--dense-type q5_k"; [ $m = q4 ] && M=$Q4 a=""
        build/strata-fourgbvram --model $M $a --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1; say "$m warm: exit $?"
        for r in 1 2 3; do for t in ${TESTS:-$W/prompts/plong $W/m7/c3 $W/m7/a32000}; do [ $r = 2 ] && o="new float" || o="float new"
            for s in $o; do STRATA_FOURGBVRAM_MMQ_SUMS=$s ENGINE=$H/build/strata-fourgbvram MODEL=$M ./ebench-locked.sh sums-read $m/$(basename $t)/$s $r $t.ids --max-new 16 --max-context 40960 $a | tail -1; done; done; done; say "$m speed done"
    done; flock -u 9 ;;
exact) mkdir -p ll/b; cd ll; for f in kl.ids all.ids all.lst; do cp $W/ll/out/$f .; done; Q=/dev/shm/ll-q36q5k.gguf; NV=248320
    flock 9; t0=$SECONDS; STRATA_STAGES=$D/b-new.bin ../lbuild/fourgbvram_logits_dump $Q36 --dense-type q5_k --no-graphs --tokens @all.ids --out b --max-context 16640 > b.out 2> b.err; say "b: exit $?, $((SECONDS - t0)) s"
    rm -f pipe; mkfifo pipe; t0=$SECONDS; $W/ll/klstream kl.ids $NV $W/i5/keep/q36.f32 q36--bx.tsv $D/x.f32 x--bx.tsv < pipe 2> bx.cmp & c=$!
    CUDA_VISIBLE_DEVICES="" $W/ll/llayers $Q all.lst --from 1023 --logits pipe --exact --states $D/b-new.bin --stats statsb 2> bx.err; rc=$?; [ $rc = 0 ] || : > pipe; wait $c; say "bx: exit $rc, compared: $?, $((SECONDS - t0)) s"; rm -f pipe; flock -u 9; cd $H ;;
gate) for g in q4km-q5k q4-iq2xs; do TREE=$H/src bash src/bench/2gb/bench/gate_build.sh sums $g; done; tail -2 gate/log.txt ;;
esac; done
say "done"
