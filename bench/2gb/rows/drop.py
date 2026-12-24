"""drop.py FILE... - takes files out of the page cache, without root: with both models' files and all of the sessions in it the RAM is full, and
the kernel makes room for every engine that starts while the timed runs go on."""
import os, sys
for p in sys.argv[1:]:
    f = os.open(p, os.O_RDONLY); os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED); os.close(f)
