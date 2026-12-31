/*
 * Copyright © 2026 The412Banner (Banners-Turnip)
 * SPDX-License-Identifier: MIT
 *
 * Cooperative matrices on the Adreno 850 matrix unit (MALU).
 *
 * The lane layout is the one the Qualcomm driver uses, read from DriverLab
 * recordings of its cooperative matrix shaders on a REDMAGIC 12 Pro. A
 * subgroup is 64 lanes and the unit works on one tile of M = 64 rows,
 * N = 16 columns and K = 16 (f16) or K = 32 (int8):
 *
 *  - A (M x K) and the accumulator C / D (M x N): lane l holds row l, element
 *    e of the lane is column e.
 *  - B (K x N): each row of B is spread over 64 / K lanes. Lane l holds row
 *    l / (64 / K); its 32-bit words are the words j, j + 64 / K, ... of that
 *    row, with j = l % (64 / K).
 *
 * Every matrix becomes a vector of 32-bit words per lane (f16 two to a word,
 * int8 four to a word, low element first), which is how the unit reads and
 * writes its registers. Larger matrices are first split into 64 x 16 tiles by
 * nir_lower_cooperative_matrix_flexible_dimensions(). The pass structure
 * follows the panvk and radv lowerings.
 *
 * The Adreno 840 has no matrix unit. There B goes through local memory
 * (ir3_lower_lmma()) and only its layout differs, by the number of rows K:
 *
 *  - K = 16 and 8: lane l holds the l'th run of elements of B in row order.
 *  - K = 32: four rows make one word, so that dp4acc can take it. Lane l holds
 *    columns 2 * (l % 8) and the next one of rows 4 * (l / 8) to + 3.
 */

#include "ir3_nir.h"
#include "nir_builder.h"
#include "util/hash_table.h"

#define IR3_CMAT_LANES 64
#define IR3_CMAT_N     16

struct lower_cmat_ctx {
   bool local; /* B goes through local memory */
   struct hash_table *type_mapping;
};

static unsigned
cmat_bits(struct glsl_cmat_description desc)
{
   return glsl_base_type_bit_size(desc.element_type);
}

/* Matrix elements each lane holds (the SPIR-V cooperative matrix length). */
static unsigned
cmat_length(struct glsl_cmat_description desc)
{
   return MAX2(desc.rows * desc.cols / IR3_CMAT_LANES, 1);
}

static unsigned
cmat_per_word(struct glsl_cmat_description desc)
{
   return 32 / cmat_bits(desc);
}

static unsigned
cmat_words(struct glsl_cmat_description desc)
{
   return DIV_ROUND_UP(cmat_length(desc), cmat_per_word(desc));
}

static const struct glsl_type *
remap_matrix_type(struct lower_cmat_ctx *ctx, const struct glsl_type *orig)
{
   struct hash_entry *entry = _mesa_hash_table_search(ctx->type_mapping, orig);
   if (entry)
      return entry->data;

   const struct glsl_type *new_type = orig;
   const struct glsl_type *leaf = glsl_without_array(orig);

   if (glsl_type_is_cmat(leaf)) {
      struct glsl_cmat_description desc = *glsl_get_cmat_description(leaf);
      new_type = glsl_type_wrap_in_arrays(
         glsl_vector_type(GLSL_TYPE_UINT, cmat_words(desc)), orig);
   }

   _mesa_hash_table_insert(ctx->type_mapping, orig, (void *)new_type);
   return new_type;
}

static bool
remap_type_in_place(struct lower_cmat_ctx *ctx, const struct glsl_type **type)
{
   const struct glsl_type *new_type = remap_matrix_type(ctx, *type);
   if (new_type == *type)
      return false;
   *type = new_type;
   return true;
}

static struct glsl_cmat_description
cmat_src_desc(nir_src src)
{
   return *glsl_get_cmat_description(nir_src_as_deref(src)->type);
}

static nir_def *
load_cmat(nir_builder *b, nir_src src)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(deref->type);
   return nir_build_load_deref(b, cmat_words(desc), 32, &deref->def, 0);
}

static void
store_cmat(nir_builder *b, nir_src dst, nir_def *val)
{
   nir_store_deref(b, nir_src_as_deref(dst), val, ~0);
}

/* The elements packed in one 32-bit word, as a vector of N-bit values. */
static nir_def *
word_elems(nir_builder *b, nir_def *word, unsigned bits)
{
   return bits == 32 ? word : nir_unpack_bits(b, word, bits);
}

static nir_def *
elems_word(nir_builder *b, nir_def *elems)
{
   return elems->bit_size == 32 ? elems : nir_pack_bits(b, elems, 32);
}

static nir_def *
cmat_elem(nir_builder *b, nir_def *words, struct glsl_cmat_description desc,
          unsigned e)
{
   unsigned per = cmat_per_word(desc);
   nir_def *w = nir_channel(b, words, e / per);
   return nir_channel(b, word_elems(b, w, cmat_bits(desc)), e % per);
}

/* Builds the word vector from cmat_length() elements of N bits. */
static nir_def *
cmat_from_elems(nir_builder *b, nir_def **elems,
                struct glsl_cmat_description desc)
{
   unsigned per = cmat_per_word(desc), n = cmat_words(desc);
   nir_def *words[NIR_MAX_VEC_COMPONENTS];
   for (unsigned w = 0; w < n; w++)
      words[w] = elems_word(b, nir_vec(b, &elems[w * per], per));
   return nir_vec(b, words, n);
}

/* Row and column of element e of this lane (see the layout at the top). */
static void
cmat_elem_pos(nir_builder *b, const struct lower_cmat_ctx *ctx,
              struct glsl_cmat_description desc, nir_def *lane, unsigned e,
              nir_def **row, nir_def **col)
{
   if (desc.use == GLSL_CMAT_USE_B && ctx->local && desc.rows == 32) {
      *row = nir_iadd_imm(b, nir_imul_imm(b, nir_udiv_imm(b, lane, 8), 4), e % 4);
      *col = nir_iadd_imm(b, nir_imul_imm(b, nir_umod_imm(b, lane, 8), 2), e / 4);
   } else if (desc.use == GLSL_CMAT_USE_B && ctx->local) {
      unsigned lanes_per_row = IR3_CMAT_LANES / desc.rows;
      *row = nir_udiv_imm(b, lane, lanes_per_row);
      *col = nir_iadd_imm(b, nir_imul_imm(b, nir_umod_imm(b, lane, lanes_per_row),
                                          cmat_length(desc)), e);
   } else if (desc.use == GLSL_CMAT_USE_B) {
      unsigned per = cmat_per_word(desc);
      unsigned lanes_per_row = IR3_CMAT_LANES / desc.rows;
      unsigned w = e / per, sub = e % per;
      nir_def *j = nir_umod_imm(b, lane, lanes_per_row);
      *row = nir_udiv_imm(b, lane, lanes_per_row);
      *col = nir_iadd_imm(b, nir_imul_imm(b, j, per),
                          w * lanes_per_row * per + sub);
   } else {
      *row = lane;
      *col = nir_imm_int(b, e);
   }
}

static bool
lower_cmat_load_store(nir_builder *b, nir_intrinsic_instr *intr,
                      const struct lower_cmat_ctx *ctx)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   const struct glsl_cmat_description desc = cmat_src_desc(intr->src[!is_load]);
   const bool row_major =
      nir_intrinsic_matrix_layout(intr) == GLSL_MATRIX_LAYOUT_ROW_MAJOR;
   const unsigned length = cmat_length(desc);
   const unsigned bits = cmat_bits(desc);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[is_load]);

   /* The stride counts elements of the pointer's type, which may be a vector
    * or a different scalar size than the matrix element.
    */
   const unsigned ptr_bits = glsl_get_bit_size(deref->type) *
                             MAX2(glsl_get_vector_elements(deref->type), 1);
   const struct glsl_type *elem_type = glsl_scalar_type(desc.element_type);
   deref = nir_build_deref_cast(b, &deref->def, deref->modes, elem_type,
                                bits / 8);
   const unsigned idx_bits = deref->def.bit_size;
   nir_def *stride = nir_u2uN(b, intr->src[2].ssa, idx_bits);
   if (ptr_bits != bits) {
      assert(ptr_bits % bits == 0);
      stride = nir_imul_imm(b, stride, ptr_bits / bits);
   }

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *words = is_load ? NULL : load_cmat(b, intr->src[1]);
   nir_def *elems[64];

   /* Row-major: every 32-bit word of a lane is consecutive elements of one
    * row, and VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986 makes the
    * pointer and the stride aligned to min(16 bytes, one row), so whole words
    * can be loaded and stored (the Qualcomm driver does the same).
    */
   const unsigned per = cmat_per_word(desc);
   const unsigned row_bytes = desc.cols * bits / 8;
   const bool rows_packed =
      ctx->local && desc.use == GLSL_CMAT_USE_B && desc.rows == 32 && per > 1;
   if (row_major && row_bytes >= 4 && length % per == 0 && !rows_packed) {
      const unsigned align = MIN2(16, row_bytes);
      nir_deref_instr *wd = nir_build_deref_cast(b, &deref->def, deref->modes,
                                                 glsl_uint_type(), 4);
      nir_def *wstride = per > 1 ? nir_udiv_imm(b, stride, per) : stride;
      nir_def *out[NIR_MAX_VEC_COMPONENTS];
      for (unsigned w = 0; w < length / per; w++) {
         nir_def *row, *col;
         cmat_elem_pos(b, ctx, desc, lane, w * per, &row, &col);
         nir_def *idx = nir_iadd(b, nir_imul(b, nir_u2uN(b, row, idx_bits), wstride),
                                 nir_u2uN(b, per > 1 ? nir_udiv_imm(b, col, per) : col,
                                          idx_bits));
         nir_deref_instr *el = nir_build_deref_ptr_as_array(b, wd, idx);
         unsigned off = (desc.use == GLSL_CMAT_USE_B) ? 0 : (w * 4) % align;
         el = nir_build_deref_cast_with_alignment(b, &el->def, deref->modes,
                                                  glsl_uint_type(), 4,
                                                  desc.use == GLSL_CMAT_USE_B ? 4 : align,
                                                  off);
         if (is_load)
            out[w] = nir_load_deref(b, el);
         else
            nir_store_deref(b, el, nir_channel(b, words, w), 1);
      }
      if (is_load)
         store_cmat(b, intr->src[0], nir_vec(b, out, length / per));
      nir_instr_remove(&intr->instr);
      return true;
   }

   for (unsigned e = 0; e < length; e++) {
      nir_def *row, *col;
      cmat_elem_pos(b, ctx, desc, lane, e, &row, &col);
      nir_def *outer = nir_u2uN(b, row_major ? row : col, idx_bits);
      nir_def *inner = nir_u2uN(b, row_major ? col : row, idx_bits);
      nir_def *idx = nir_iadd(b, nir_imul(b, outer, stride), inner);
      nir_deref_instr *el = nir_build_deref_ptr_as_array(b, deref, idx);

      if (is_load)
         elems[e] = nir_load_deref(b, el);
      else
         nir_store_deref(b, el, cmat_elem(b, words, desc, e), 1);
   }

   if (is_load)
      store_cmat(b, intr->src[0], cmat_from_elems(b, elems, desc));

   nir_instr_remove(&intr->instr);
   return true;
}

/* nir_intrinsic_cmat_muladd_ir3 FLAGS for this multiply-add. */
static unsigned
malu_flags(nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description a = cmat_src_desc(intr->src[1]);
   struct glsl_cmat_description c = cmat_src_desc(intr->src[3]);
   unsigned type;

   if (cmat_bits(a) == 8)
      type = (nir_intrinsic_cmat_signed_mask(intr) & NIR_CMAT_A_SIGNED) ? 3 : 2;
   else if (cmat_bits(a) == 32)
      type = 4;
   else
      type = cmat_bits(c) == 16 ? 0 : 1;

   return type | (nir_intrinsic_saturate(intr) ? 0x100 : 0);
}

static nir_def *
elementwise(nir_builder *b, nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description desc = cmat_src_desc(intr->src[1]);
   unsigned bits = cmat_bits(desc), per = cmat_per_word(desc);
   nir_def *x = load_cmat(b, intr->src[1]);
   nir_def *y = NULL, *s = NULL;

   if (intr->intrinsic == nir_intrinsic_cmat_binary_op)
      y = load_cmat(b, intr->src[2]);
   else if (intr->intrinsic == nir_intrinsic_cmat_scalar_op)
      s = nir_replicate(b, intr->src[2].ssa, per);

   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   nir_def *out[NIR_MAX_VEC_COMPONENTS];
   for (unsigned w = 0; w < x->num_components; w++) {
      nir_def *xe = word_elems(b, nir_channel(b, x, w), bits);
      nir_def *r;
      if (intr->intrinsic == nir_intrinsic_cmat_unary_op)
         r = nir_build_alu1(b, nir_intrinsic_alu_op(intr), xe);
      else
         r = nir_build_alu2(b, nir_intrinsic_alu_op(intr), xe,
                            y ? word_elems(b, nir_channel(b, y, w), bits) : s);
      out[w] = elems_word(b, r);
   }
   b->fp_math_ctrl = nir_fp_fast_math;
   return nir_vec(b, out, x->num_components);
}

static nir_alu_type
cmat_nir_type(struct glsl_cmat_description desc, bool is_signed)
{
   nir_alu_type t = nir_get_nir_type_for_glsl_base_type(desc.element_type);
   if (nir_alu_type_get_base_type(t) == nir_type_float)
      return t;
   return (is_signed ? nir_type_int : nir_type_uint) | cmat_bits(desc);
}

static nir_def *
convert(nir_builder *b, nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description dst = cmat_src_desc(intr->src[0]);
   struct glsl_cmat_description src = cmat_src_desc(intr->src[1]);
   unsigned mask = nir_intrinsic_cmat_signed_mask(intr);
   nir_def *x = load_cmat(b, intr->src[1]);

   if (dst.element_type == src.element_type &&
       cmat_length(dst) == cmat_length(src))
      return x;

   nir_op op = nir_type_conversion_op(cmat_nir_type(src, mask & NIR_CMAT_A_SIGNED),
                                      cmat_nir_type(dst, mask & NIR_CMAT_RESULT_SIGNED),
                                      nir_rounding_mode_undef);
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   nir_def *elems[64];
   for (unsigned e = 0; e < cmat_length(dst); e++)
      elems[e] = nir_build_alu1(b, op, cmat_elem(b, x, src, e));
   b->fp_math_ctrl = nir_fp_fast_math;
   return cmat_from_elems(b, elems, dst);
}

static bool
lower_cmat_instr(nir_builder *b, nir_instr *instr, struct lower_cmat_ctx *ctx)
{
   /* Processed in reverse, so the intrinsics below still see the original
    * cmat-typed derefs when reading the description.
    */
   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      return remap_type_in_place(ctx, &deref->type);
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_construct: {
      struct glsl_cmat_description desc = cmat_src_desc(intr->src[0]);
      nir_def *word = elems_word(b, nir_replicate(b, intr->src[1].ssa,
                                                  cmat_per_word(desc)));
      store_cmat(b, intr->src[0], nir_replicate(b, word, cmat_words(desc)));
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_length:
      nir_def_replace(&intr->def,
                      nir_imm_int(b, cmat_length(nir_intrinsic_cmat_desc(intr))));
      return true;

   case nir_intrinsic_cmat_extract: {
      struct glsl_cmat_description desc = cmat_src_desc(intr->src[0]);
      unsigned bits = cmat_bits(desc), per = cmat_per_word(desc);
      nir_def *words = load_cmat(b, intr->src[0]);
      nir_def *idx = intr->src[1].ssa;
      nir_def *w = nir_vector_extract(b, words, nir_udiv_imm(b, idx, per));
      nir_def *elem = w;
      if (bits < 32) {
         nir_def *shift = nir_imul_imm(b, nir_umod_imm(b, idx, per), bits);
         elem = nir_u2uN(b, nir_ushr(b, w, shift), bits);
      }
      nir_def_replace(&intr->def, elem);
      return true;
   }

   case nir_intrinsic_cmat_insert: {
      struct glsl_cmat_description desc = cmat_src_desc(intr->src[2]);
      unsigned bits = cmat_bits(desc), per = cmat_per_word(desc);
      nir_def *words = load_cmat(b, intr->src[2]);
      nir_def *idx = intr->src[3].ssa;
      nir_def *wi = nir_udiv_imm(b, idx, per);
      nir_def *val = nir_u2u32(b, intr->src[1].ssa);
      nir_def *w = val;
      if (bits < 32) {
         nir_def *shift = nir_imul_imm(b, nir_umod_imm(b, idx, per), bits);
         nir_def *mask = nir_ishl(b, nir_imm_int(b, (1u << bits) - 1), shift);
         w = nir_ior(b, nir_iand(b, nir_vector_extract(b, words, wi), nir_inot(b, mask)),
                     nir_iand(b, nir_ishl(b, val, shift), mask));
      }
      store_cmat(b, intr->src[0], nir_vector_insert(b, words, w, wi));
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_copy:
      nir_build_copy_deref(b, intr->src[0].ssa, intr->src[1].ssa);
      nir_instr_remove(instr);
      return true;

   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store:
      return lower_cmat_load_store(b, intr, ctx);

   case nir_intrinsic_cmat_muladd: {
      nir_def *a = load_cmat(b, intr->src[1]);
      nir_def *bm = load_cmat(b, intr->src[2]);
      nir_def *c = load_cmat(b, intr->src[3]);
      nir_def *d;
      if (ctx->local) {
         const unsigned flags = malu_flags(intr);
         if ((flags & 0xf) == 0) {
            nir_def *elems[16];
            for (unsigned e = 0; e < 16; e++)
               elems[e] = cmat_elem(b, a, cmat_src_desc(intr->src[1]), e);
            a = nir_vec(b, elems, 16);
         }
         /* Two words to a lane. The waves of a pair take alternate 64 byte
          * pieces, so bit 6 is left for the wave.
          */
         nir_def *lane = nir_load_subgroup_invocation(b);
         nir_def *addr =
            nir_ior(b, nir_iand_imm(b, nir_ishl_imm(b, lane, 3), 0x38),
                    nir_iand_imm(b, nir_ishl_imm(b, lane, 4), 0x380));
         d = nir_cmat_muladd_local_ir3(b, a, bm, c, lane, addr, .flags = flags);
      } else {
         d = nir_cmat_muladd_ir3(b, a, bm, c, .flags = malu_flags(intr));
      }
      store_cmat(b, intr->src[0], d);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_binary_op:
   case nir_intrinsic_cmat_scalar_op:
      store_cmat(b, intr->src[0], elementwise(b, intr));
      nir_instr_remove(instr);
      return true;

   case nir_intrinsic_cmat_bitcast:
      store_cmat(b, intr->src[0], load_cmat(b, intr->src[1]));
      nir_instr_remove(instr);
      return true;

   case nir_intrinsic_cmat_convert:
      store_cmat(b, intr->src[0], convert(b, intr));
      nir_instr_remove(instr);
      return true;

   default:
      return false;
   }
}

static bool
lower_cmat_impl(nir_function_impl *impl, struct lower_cmat_ctx *ctx)
{
   bool progress = false;

   nir_foreach_function_temp_variable(var, impl) {
      if (remap_type_in_place(ctx, &var->type))
         progress = true;
   }

   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_reverse_safe(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         if (lower_cmat_instr(&b, instr, ctx))
            progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
ir3_nir_lower_cooperative_matrix(nir_shader *nir, bool local)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE ||
       !nir->info.cs.has_cooperative_matrix)
      return false;

   /* N = 32 and 64 become 16-column tiles; M is always 64 and K is always the
    * one for the type, which can differ within a shader.
    */
   struct nir_lower_coopmat_args args = {
      .m_gran = IR3_CMAT_LANES,
      .n_gran = IR3_CMAT_N,
      .k_gran = 0,
   };
   bool progress = nir_lower_cooperative_matrix_flexible_dimensions(nir, &args);
   if (progress) {
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp, NULL);
   }

   struct lower_cmat_ctx ctx = {
      .local = local,
      .type_mapping = _mesa_pointer_hash_table_create(NULL),
   };

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_temp) {
      if (remap_type_in_place(&ctx, &var->type))
         progress = true;
   }

   nir_foreach_function_impl(impl, nir) {
      if (lower_cmat_impl(impl, &ctx))
         progress = true;
   }

   _mesa_hash_table_destroy(ctx.type_mapping, NULL);
   return progress;
}

static bool
move_shared(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      nir_intrinsic_set_base(intr, nir_intrinsic_base(intr) + IR3_CMAT_LOCAL_SIZE);
      return true;
   default:
      return false;
   }
}

static bool
find_local_muladd(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_cmat_muladd_local_ir3)
      *(bool *)data = true;
   return false;
}

/* Moves the shader's shared variables behind the local memory the matrix
 * multiplies use, which is always at the start.
 */
bool
ir3_nir_reserve_cmat_local(nir_shader *nir)
{
   bool multiplies = false;
   nir_shader_intrinsics_pass(nir, find_local_muladd, nir_metadata_all,
                              &multiplies);
   if (!multiplies)
      return false;

   nir->info.shared_size += IR3_CMAT_LOCAL_SIZE;
   nir_shader_intrinsics_pass(nir, move_shared, nir_metadata_all, NULL);
   return true;
}
