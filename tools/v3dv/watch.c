/*
 * watch.c: shows what the graphics driver of a Raspberry Pi 5 tells the kernel about blocks of memory.
 *
 *   gcc -O2 -shared -fPIC -o watch.so watch.c -ldl
 *   LD_PRELOAD=./watch.so PROGRAM
 *   WATCH_MEND=1 LD_PRELOAD=./watch.so PROGRAM
 *   WATCH_BLOCKS=1 LD_PRELOAD=./watch.so PROGRAM
 *
 * Every request of a driver to the kernel goes through ioctl(). This stands in front of it and only looks. It knows which
 * blocks exist, and which blocks each job for the GPU named when it ran before. When a job names one that does not exist,
 * it says which block that was.
 *
 * With WATCH_MEND=1 it takes the blocks that do not exist out of the list before the kernel sees it, and changes nothing
 * else. If they are the cause of the crash, the crash is gone then, and the results are right.
 *
 * With WATCH_BLOCKS=1 it also says when a block is made and when it is freed.
 *
 * The layouts are those of the kernel's include/uapi/drm/v3d_drm.h and drm.h.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NR(request) ((request) & 0xff)
#define OF_DRM(request) ((((request) >> 8) & 0xff) == 'd')
#define GEM_CLOSE 0x09
#define V3D_CREATE_BO (0x40 + 0x02)
#define V3D_SUBMIT_CSD (0x40 + 0x07)

struct gem_close { uint32_t handle, pad; };
struct create_bo { uint32_t size, flags, handle, offset; };
/* The beginning of struct drm_v3d_submit_csd. The driver keeps one for each recorded job, always at the same address. */
struct submit_csd { uint32_t cfg[7], coef[4]; uint64_t bo_handles; uint32_t bo_handle_count; };

enum { MOST_BLOCKS = 1 << 16, MOST_JOBS = 1 << 14, TOLD = 3 };
struct named { const void *job; uint32_t count, *blocks; };
static uint32_t size_of[MOST_BLOCKS];   /* of each block that exists, by its number, else 0 */
static uint32_t was_size[MOST_BLOCKS];  /* of a block that was given back */
static struct named before[MOST_JOBS];  /* what each job named the last time */
static unsigned kept, runs, freed, bad, mended;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static int exists(uint32_t block)
{
    return (block < MOST_BLOCKS) && (size_of[block] != 0u);
}

/* What `job` named the last time it ran. */
static struct named *last_of(const void *job)
{
    unsigned i;
    for (i = 0; i < kept; i++) {
        if (before[i].job == job) {
            return &before[i];
        }
    }
    if (kept == MOST_JOBS) {
        return NULL;
    }
    before[kept].job = job;
    return &before[kept++];
}

/* The list of `job` without the blocks that do not exist, and how long it is. NULL if all of them exist. */
static uint32_t *without_missing(const struct submit_csd *job, uint32_t *left)
{
    const uint32_t *blocks = (const uint32_t *)(uintptr_t)job->bo_handles;
    uint32_t *good = malloc((job->bo_handle_count + 1u) * sizeof(uint32_t)), i;
    *left = 0;
    for (i = 0; (good != NULL) && (i < job->bo_handle_count); i++) {
        if (exists(blocks[i])) {
            good[(*left)++] = blocks[i];
        }
    }
    if (*left == job->bo_handle_count) {
        free(good);
        return NULL;
    }
    return good;
}

static void look_at(const struct submit_csd *job, int result, int error, int changed)
{
    const uint32_t *blocks = (const uint32_t *)(uintptr_t)job->bo_handles;
    uint32_t count = job->bo_handle_count, missing = 0, i;
    struct named *last = last_of(job);
    runs++;
    for (i = 0; i < count; i++) {
        missing += exists(blocks[i]) ? 0u : 1u;
    }
    if (missing > 0u) {
        bad++;
        if (bad <= TOLD) {
            fprintf(stderr, "[watch] GPU job number %u names %u blocks of memory. %u of them %s not exist.\n", runs, count, missing,
                    (missing == 1u) ? "does" : "do");
            for (i = 0; (last != NULL) && (i < last->count); i++) {
                if (!exists(last->blocks[i]) && (last->blocks[i] < MOST_BLOCKS)) {
                    fprintf(stderr, "[watch]   When this same job ran before, it named block %u (%u KB). That one was freed since.\n",
                            last->blocks[i], was_size[last->blocks[i]] / 1024u);
                }
            }
            if (changed) {
                fprintf(stderr, "[watch]   What does not exist is taken out of the list, nothing else is changed.\n");
            }
            fprintf(stderr, "[watch]   The kernel answers: %s\n", (result == 0) ? "all right" : strerror(error));
        }
    }
    if (last != NULL) {
        free(last->blocks);
        last->blocks = malloc((count + 1u) * sizeof(uint32_t));
        last->count = (last->blocks != NULL) ? count : 0u;
        if (last->blocks != NULL) {
            memcpy(last->blocks, blocks, count * sizeof(uint32_t));
        }
    }
}

int ioctl(int file, unsigned long request, ...)
{
    static int (*real)(int, unsigned long, void *);
    static int mend, each;
    va_list rest;
    void *what;
    uint32_t *good = NULL;
    int result, error;
    va_start(rest, request);
    what = va_arg(rest, void *);
    va_end(rest);
    if (real == NULL) {
        real = (int (*)(int, unsigned long, void *))dlsym(RTLD_NEXT, "ioctl");
        mend = (getenv("WATCH_MEND") != NULL);
        each = (getenv("WATCH_BLOCKS") != NULL);
    }
    if (mend && OF_DRM(request) && (NR(request) == V3D_SUBMIT_CSD)) {
        /* The driver's own list stays as it is. Only the kernel gets another one. */
        struct submit_csd *job = what;
        const uint64_t blocks = job->bo_handles;
        const uint32_t count = job->bo_handle_count;
        uint32_t left;
        pthread_mutex_lock(&lock);
        good = without_missing(job, &left);
        pthread_mutex_unlock(&lock);
        if (good != NULL) {
            job->bo_handles = (uint64_t)(uintptr_t)good;
            job->bo_handle_count = left;
        }
        result = real(file, request, what);
        error = errno;
        job->bo_handles = blocks;
        job->bo_handle_count = count;
        mended += (good != NULL) ? 1u : 0u;
    } else {
        result = real(file, request, what);
        error = errno;
    }
    if (OF_DRM(request)) {
        pthread_mutex_lock(&lock);
        if ((NR(request) == V3D_CREATE_BO) && (result == 0)) {
            const struct create_bo *block = what;
            if (block->handle < MOST_BLOCKS) {
                size_of[block->handle] = block->size;
                if (each) {
                    fprintf(stderr, "[watch] block %u is made (%u KB)\n", block->handle, block->size / 1024u);
                }
            }
        } else if ((NR(request) == GEM_CLOSE) && (result == 0)) {
            const struct gem_close *block = what;
            if (exists(block->handle)) {
                was_size[block->handle] = size_of[block->handle];
                size_of[block->handle] = 0u;
                freed++;
                if (each) {
                    fprintf(stderr, "[watch] block %u is freed\n", block->handle);
                }
            }
        } else if (NR(request) == V3D_SUBMIT_CSD) {
            look_at(what, result, error, good != NULL);
        }
        pthread_mutex_unlock(&lock);
    }
    free(good);
    errno = error;
    return result;
}

__attribute__((destructor)) static void sum(void)
{
    if (runs > 0u) {
        fprintf(stderr, "[watch] GPU jobs: %u. Blocks that were freed: %u. Jobs that named a block that does not exist: %u.\n", runs, freed, bad);
        if (mended > 0u) {
            fprintf(stderr, "[watch] Jobs whose list was mended before the kernel saw it: %u.\n", mended);
        }
    }
}
