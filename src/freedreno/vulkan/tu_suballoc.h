/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * SPDX-License-Identifier: MIT
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 */

#ifndef TU_SUBALLOC_H
#define TU_SUBALLOC_H

#include "tu_common.h"

#include "tu_knl.h"

/* externally-synchronized BO suballocator. */
struct tu_suballocator
{
   struct tu_device *dev;

   uint32_t default_size;
   enum tu_bo_alloc_flags flags;

   /** Current BO we're suballocating out of. */
   struct tu_bo *bo;
   uint32_t next_offset;

   /** Optional BO cached for recycling as the next suballoc->bo, instead of having to allocate one. */
   struct tu_bo *cached_bo;

   const char *name;
};

struct tu_suballoc_bo
{
   struct tu_bo *bo;
   uint64_t iova;
   uint32_t size; /* bytes */
};

void
tu_bo_suballocator_init(struct tu_suballocator *suballoc,
                        struct tu_device *dev,
                        uint32_t default_size,
                        enum tu_bo_alloc_flags flags,
                        const char *name);
void
tu_bo_suballocator_finish(struct tu_suballocator *suballoc);

VkResult
tu_suballoc_bo_alloc(struct tu_suballoc_bo *suballoc_bo, struct tu_suballocator *suballoc,
                     uint32_t size, uint32_t alignment);

void *
tu_suballoc_bo_map(struct tu_suballoc_bo *bo);

void
tu_suballoc_bo_trim(struct tu_suballocator *suballoc, struct tu_suballoc_bo *suballoc_bo, uint32_t size);

void
tu_suballoc_bo_free(struct tu_suballocator *suballoc, struct tu_suballoc_bo *bo);

/* Separate locks let several threads emit pipeline state in parallel. */
static constexpr unsigned TU_SUBALLOC_POOL_SIZE = 4;

struct tu_suballoc_pool_entry {
   struct tu_suballocator suballoc;
   mtx_t lock;
};

struct tu_suballoc_pool {
   struct tu_suballoc_pool_entry entries[TU_SUBALLOC_POOL_SIZE];
   uint32_t next;
};

void
tu_suballoc_pool_init(struct tu_suballoc_pool *pool,
                      struct tu_device *dev,
                      uint32_t default_size,
                      enum tu_bo_alloc_flags flags,
                      const char *name);
void
tu_suballoc_pool_finish(struct tu_suballoc_pool *pool);

struct tu_suballoc_pool_entry *
tu_suballoc_pool_lock(struct tu_suballoc_pool *pool);

static inline void
tu_suballoc_pool_unlock(struct tu_suballoc_pool_entry *entry)
{
   mtx_unlock(&entry->lock);
}

void
tu_suballoc_pool_free(struct tu_suballoc_pool *pool, struct tu_suballoc_bo *bo);

#endif /* TU_SUBALLOC_H */
