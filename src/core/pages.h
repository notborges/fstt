#pragma once
/* Working buffers that grow with the audio come straight from the kernel. A freed malloc block this large stays dirty
 * in the allocator's cache, so a stream whose buffers grow on every call would keep each old size resident; unmapped
 * pages leave at once, and pages never touched cost nothing. */
#include <stddef.h>
#include <sys/mman.h>

static inline void *pages_map(size_t bytes) {
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

static inline void pages_unmap(void *p, size_t bytes) {
    if (p && bytes) munmap(p, bytes);
}
