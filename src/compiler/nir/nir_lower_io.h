/*
 * Copyright © 2026 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *
 */

#include "nir.h"
#include "nir_deref.h"

#ifndef NIR_LOWER_IO_H
#define NIR_LOWER_IO_H

#ifdef __cplusplus
extern "C" {
#endif

bool nir_is_shared_access(nir_intrinsic_instr *intr);
bool nir_is_output_load(nir_intrinsic_instr *intr);
bool nir_is_input_load(nir_intrinsic_instr *intr);
bool nir_is_per_element_io(const nir_variable *var, mesa_shader_stage stage);

const struct glsl_type *nir_io_get_unarrayed_type(const nir_variable *var,
                                                  mesa_shader_stage stage);

const struct glsl_type *nir_io_get_arrayed_type(const struct glsl_type *element_type,
                                                nir_variable *arrayed_var,
                                                mesa_shader_stage stage);

/* Represents a vertex and view index for arrayed I/O. */
typedef struct {
   nir_def *view_index;
   nir_def *elem_index;
} nir_io_array_index;

nir_deref_instr **nir_io_split_array_index(nir_deref_path *path,
                                           nir_io_array_index *index_out,
                                           mesa_shader_stage stage);

nir_deref_instr *nir_io_deref_array(nir_builder *b,
                                    nir_variable *var,
                                    const nir_io_array_index *index);

bool nir_is_deref_io_array(nir_deref_instr *deref, mesa_shader_stage stage);

/* Represents an offset used by intrinsics that support the offset_shift
 * index. The final offset in bytes is (def << shift).
 */
typedef struct {
   nir_def *def;
   unsigned shift;
} nir_io_offset;

nir_io_offset nir_io_offset_iadd(nir_builder *b, nir_intrinsic_instr *intr,
                                 int offset_diff_bytes);
void nir_set_io_offset(nir_intrinsic_instr *intr, nir_io_offset offset);
void nir_add_io_offset(nir_builder *b, nir_intrinsic_instr *intr,
                       int offset_diff_bytes);

typedef enum {
   /* If set, this causes all 64-bit IO loads and stores to be lowered to 32
    * bits + pack/unpack. This is only valid for nir_var_shader_in/out.
    *
    * Only VS inputs:
    *
    * This option should be used when VS input locations (nir_intrinsic_base
    * values) are final. With this option, dual-slot VS inputs must always
    * occupy 2 VS input locations. For example, VS inputs only consisting
    * of dual-slot inputs should have VS input locations set to 0,2,4,6 and
    * loading .xy from (base) and .zw from (base + 1). nir_lower_io will lower
    * 64 bits into 32 bits like this:
    *
    *   0(previously 0.xy), 1(previously 0.zw), ...
    *
    * After that's done, the information about whether load_input loads
    * the low or high portion of dual-slot inputs is not saved
    * in the intrinsics. This is why the location must be final or the driver
    * must keep the original VS input semantics info in a separate structure
    * since it can't be gathered from NIR anymore.
    *
    * TODO: This option should be removed because it offers no benefit over
    * the next one.
    */
   nir_lower_io_lower_64bit_to_32 = (1 << 0),

   /* If set, this causes all 64-bit IO loads and stores to be lowered to 32
    * bits + pack/unpack. This is only valid for nir_var_shader_in/out.
    *
    * Only VS inputs:
    *
    * This option allows eliminating VS inputs and thus bound vertex buffers
    * after nir_opt_varyings makes them dead. The information whether
    * load_input loads from the low or high portion of dual-slot inputs is
    * saved in nir_io_semantics::high_dvec2. shader_info::dual_slot_inputs is
    * set by nir_shader_gather_info for all inputs that have high_dvec2 == 1.
    * Since all information about dual-slot VS inputs is preserved in NIR, it
    * allows linking optimizations to run after nir_lower_io, eliminate dead VS
    * outputs, which then eliminates dead VS inputs, and the driver can gather
    * shader_info and stop binding eliminated vertex buffers. The GLSL linker
    * and st/mesa use this to reduce the number of bound vertex buffers for
    * gallium when nir_opt_varyings makes them dead. It also naturally demotes
    * dual-slot VS inputs to single-slot VS inputs when the high half of
    * dual-slot VS inputs is DCE'd.
    *
    * nir_recompute_io_bases assigns the following VS input locations for dual
    * slot VS inputs:
    *   0(low), 0(high_dvec2=1), 1(low), 1(high_dvec2=1)
    *
    * Alternatively, a prefix bitmask of shader_info::inputs_read can be used
    * to get the input locations instead of calling nir_recompute_io_bases.
    * That numbering is for OpenGL where a dual-slot VS input occupies exactly
    * 1 input location.
    *
    * However, any other numbering is possible. For example, Vulkan drivers may
    * assign these VS input locations after DCE, which can be done by computing
    * a prefix bitmask from shader_info::inputs_read + a prefix bitmask of
    * shader_info::dual_slot_inputs + high_dvec2 (the Intel driver does this),
    * resulting in:
    *   0(low), 1(high_dvec2=1), 2(low), 3(high_dvec2=1)
    */
   nir_lower_io_lower_64bit_to_32_new = (1 << 1),

   /* Should nir_lower_io() create load_interpolated_input intrinsics?
    *
    * If not, it generates regular load_input intrinsics and interpolation
    * information must be inferred from the list of input nir_variables.
    */
   nir_lower_io_use_interpolated_input_intrinsics = (1 << 2),
} nir_lower_io_options;
bool nir_lower_io(nir_shader *shader,
                  nir_variable_mode modes,
                  unsigned (*type_size)(const struct glsl_type *, bool),
                  nir_lower_io_options);

void nir_lower_io_passes(nir_shader *nir, bool renumber_vs_inputs);

int nir_get_io_offset_src_number(const nir_intrinsic_instr *instr);
int nir_get_io_uniform_offset_src_number(const nir_intrinsic_instr *instr);
int nir_get_io_index_src_number(const nir_intrinsic_instr *instr);
int nir_get_io_data_src_number(const nir_intrinsic_instr *instr);
int nir_get_io_element_index_src_number(const nir_intrinsic_instr *instr);
int nir_get_io_view_index_src_number(const nir_intrinsic_instr *instr);

nir_src *nir_get_io_offset_src(nir_intrinsic_instr *instr);
nir_src *nir_get_io_uniform_offset_src(nir_intrinsic_instr *instr);
nir_src *nir_get_io_index_src(nir_intrinsic_instr *instr);
nir_src *nir_get_io_view_src(nir_intrinsic_instr *instr);
nir_src *nir_get_io_data_src(nir_intrinsic_instr *instr);
nir_src *nir_get_io_element_index_src(nir_intrinsic_instr *instr);
nir_src *nir_get_io_view_index_src(nir_intrinsic_instr *instr);

/* With per_view_unique_driver_locations, the base offset must be
 * multiplied by the view count.
 */
static inline unsigned
nir_io_get_driver_location_multiplier(nir_shader *shader,
                                      nir_io_semantics sem)
{
   if (shader->options->per_view_unique_driver_locations &&
       sem.per_view) {
         return
            shader->options->compact_view_index ?
            util_bitcount(shader->info.view_mask) : util_last_bit(shader->info.view_mask);
   }
   return 1;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* NIR_LOWER_IO_H */
