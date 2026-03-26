"""Metal Shading Language code generator.

Translates the IR into valid Metal compute shader source code.
This is the core of the compiler — it maps IR operations to MSL constructs,
handling memory access patterns, thread indexing, and Metal-specific idioms.
"""

from __future__ import annotations

from mac_gpu_compiler.ir.nodes import IRNode, KernelIR, KernelParam, OpKind
from mac_gpu_compiler.ir.types import PointerType, ScalarType, TensorType


class MetalCodegen:
    """Generates Metal Shading Language from kernel IR."""

    def __init__(self):
        self._indent = 0
        self._lines: list[str] = []
        self._var_map: dict[str, str] = {}  # IR name -> MSL variable name
        self._var_counter = 0
        self._needs_simd_include = False
        self._needs_atomic = False
        self._shared_mem_declarations: list[str] = []

    def generate(self, kernel: KernelIR) -> str:
        """Generate complete MSL source for a kernel."""
        self._lines = []
        self._var_map = {}
        self._var_counter = 0
        self._needs_simd_include = False
        self._needs_atomic = False
        self._shared_mem_declarations = []

        # Analyze kernel for features needed
        self._analyze_kernel(kernel)

        # Header
        self._emit("#include <metal_stdlib>")
        self._emit("using namespace metal;")
        if self._needs_simd_include:
            self._emit("#include <metal_simdgroup>")
        self._emit("")

        # Helper functions
        self._emit_helpers(kernel)

        # Kernel function signature
        self._emit_kernel_signature(kernel)
        self._emit("{")
        self._indent += 1

        # Thread indexing
        self._emit(f"const uint tid = thread_position_in_grid;")
        self._emit(f"const uint lid = thread_position_in_threadgroup;")
        self._emit(f"const uint gid = threadgroup_position_in_grid;")
        self._emit(f"const uint simd_lane = thread_index_in_simdgroup;")
        self._emit(f"const uint simd_group = simdgroup_index_in_threadgroup;")
        self._emit("")

        # Shared memory declarations
        for decl in self._shared_mem_declarations:
            self._emit(decl)
        if self._shared_mem_declarations:
            self._emit("")

        # Generate body
        for node in kernel.body:
            self._emit_node(node, kernel)

        self._indent -= 1
        self._emit("}")

        return "\n".join(self._lines)

    def _analyze_kernel(self, kernel: KernelIR) -> None:
        """Pre-scan the kernel to determine what features are needed."""
        for node in kernel.body:
            if node.op in (OpKind.REDUCE_SUM, OpKind.REDUCE_MAX, OpKind.REDUCE_MIN):
                self._needs_simd_include = True
            if node.op in (OpKind.ATOMIC_ADD, OpKind.ATOMIC_MAX, OpKind.ATOMIC_MIN, OpKind.ATOMIC_CAS):
                self._needs_atomic = True

    def _emit(self, line: str) -> None:
        prefix = "    " * self._indent
        self._lines.append(f"{prefix}{line}")

    def _fresh_var(self, hint: str = "v") -> str:
        name = f"{hint}_{self._var_counter}"
        self._var_counter += 1
        return name

    def _get_var(self, node: IRNode) -> str:
        """Get the MSL variable name for an IR node."""
        if node.name in self._var_map:
            return self._var_map[node.name]
        # For param nodes, use the param name directly
        if node.attrs.get("is_param"):
            return node.attrs["param_name"]
        return node.name

    def _metal_type(self, typ) -> str:
        """Convert IR type to MSL type string."""
        if isinstance(typ, ScalarType):
            return typ.metal_name
        if isinstance(typ, TensorType):
            return typ.element_type.metal_name
        if isinstance(typ, PointerType):
            return typ.metal_name
        return "float"

    def _emit_helpers(self, kernel: KernelIR) -> None:
        """Emit helper functions needed by the kernel."""
        has_reduce = any(
            n.op in (OpKind.REDUCE_SUM, OpKind.REDUCE_MAX, OpKind.REDUCE_MIN)
            for n in kernel.body
        )
        if has_reduce:
            self._emit("// Threadgroup reduction helpers")
            self._emit("template<typename T>")
            self._emit("inline T simd_reduce_add(T val) {")
            self._emit("    for (uint offset = 16; offset > 0; offset >>= 1)")
            self._emit("        val += simd_shuffle_down(val, offset);")
            self._emit("    return val;")
            self._emit("}")
            self._emit("")
            self._emit("template<typename T>")
            self._emit("inline T simd_reduce_max(T val) {")
            self._emit("    for (uint offset = 16; offset > 0; offset >>= 1)")
            self._emit("        val = max(val, simd_shuffle_down(val, offset));")
            self._emit("    return val;")
            self._emit("}")
            self._emit("")
            self._emit("template<typename T>")
            self._emit("inline T threadgroup_reduce_add(T val, threadgroup T* shared, uint lid, uint block_size) {")
            self._emit("    val = simd_reduce_add(val);")
            self._emit("    if (lid % 32 == 0) shared[lid / 32] = val;")
            self._emit("    threadgroup_barrier(mem_flags::mem_threadgroup);")
            self._emit("    if (lid < 32) {")
            self._emit("        val = (lid < (block_size + 31) / 32) ? shared[lid] : T(0);")
            self._emit("        val = simd_reduce_add(val);")
            self._emit("    }")
            self._emit("    threadgroup_barrier(mem_flags::mem_threadgroup);")
            self._emit("    return val;")
            self._emit("}")
            self._emit("")

    def _emit_kernel_signature(self, kernel: KernelIR) -> None:
        """Generate the kernel function signature."""
        params = []
        buffer_idx = 0

        for param in kernel.params:
            if param.is_constexpr:
                continue
            if isinstance(param.param_type, PointerType):
                element_type = param.param_type.element_type.metal_name
                params.append(f"device {element_type}* {param.name} [[buffer({buffer_idx})]]")
            else:
                metal_type = self._metal_type(param.param_type)
                params.append(f"device {metal_type}* {param.name} [[buffer({buffer_idx})]]")
            buffer_idx += 1

        # Add thread position built-ins
        params.append("uint thread_position_in_grid [[thread_position_in_grid]]")
        params.append("uint thread_position_in_threadgroup [[thread_position_in_threadgroup]]")
        params.append("uint threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
        params.append("uint threads_per_threadgroup [[threads_per_threadgroup]]")
        params.append("uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]")
        params.append("uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]")

        params_str = ",\n    ".join(params)
        self._emit(f"kernel void {kernel.name}(")
        self._emit(f"    {params_str})")

    def _emit_node(self, node: IRNode, kernel: KernelIR) -> None:
        """Generate MSL code for a single IR node."""
        handler = getattr(self, f"_emit_{node.op.name.lower()}", None)
        if handler:
            handler(node, kernel)
        else:
            self._emit(f"// TODO: {node.op.name} not yet implemented")

    # --- Node emitters ---

    def _emit_constant(self, node: IRNode, kernel: KernelIR) -> None:
        if node.attrs.get("is_param"):
            self._var_map[node.name] = node.attrs["param_name"]
            return
        val = node.attrs.get("value", 0)
        var = self._fresh_var("c")
        dtype = self._metal_type(node.result_type) if node.result_type else "int"
        if isinstance(val, float) and not val.is_integer():
            self._emit(f"const {dtype} {var} = {val}f;")
        else:
            self._emit(f"const {dtype} {var} = {int(val)};")
        self._var_map[node.name] = var

    def _emit_program_id(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("pid")
        axis = node.attrs.get("axis", 0)
        # program_id maps to threadgroup_position_in_grid
        self._emit(f"const uint {var} = gid;  // program_id({axis})")
        self._var_map[node.name] = var

    def _emit_arange(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("idx")
        start = node.attrs.get("start", 0)
        # arange maps to lid (thread position within threadgroup) + start
        if start == 0:
            self._emit(f"const uint {var} = lid;  // arange({start}, {node.attrs.get('end', 0)})")
        else:
            self._emit(f"const uint {var} = lid + {start};  // arange({start}, {node.attrs.get('end', 0)})")
        self._var_map[node.name] = var

    def _emit_load(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("val")
        ptr = self._get_var(node.operands[0])
        offsets = self._get_var(node.operands[1])
        dtype = self._metal_type(node.result_type) if node.result_type else "float"

        if node.attrs.get("has_mask") and len(node.operands) > 2:
            mask = self._get_var(node.operands[2])
            self._emit(f"const {dtype} {var} = {mask} ? {ptr}[{offsets}] : {dtype}(0);")
        else:
            self._emit(f"const {dtype} {var} = {ptr}[{offsets}];")
        self._var_map[node.name] = var

    def _emit_store(self, node: IRNode, kernel: KernelIR) -> None:
        ptr = self._get_var(node.operands[0])
        offsets = self._get_var(node.operands[1])
        value = self._get_var(node.operands[2])

        if node.attrs.get("has_mask") and len(node.operands) > 3:
            mask = self._get_var(node.operands[3])
            self._emit(f"if ({mask}) {{ {ptr}[{offsets}] = {value}; }}")
        else:
            self._emit(f"{ptr}[{offsets}] = {value};")

    def _emit_binop(self, node: IRNode, op_symbol: str) -> None:
        var = self._fresh_var("r")
        lhs = self._get_var(node.operands[0])
        rhs = self._get_var(node.operands[1])
        dtype = self._metal_type(node.result_type) if node.result_type else "float"
        self._emit(f"const {dtype} {var} = {lhs} {op_symbol} {rhs};")
        self._var_map[node.name] = var

    def _emit_add(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "+")

    def _emit_sub(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "-")

    def _emit_mul(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "*")

    def _emit_div(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "/")

    def _emit_mod(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "%")

    def _emit_cmp(self, node: IRNode, op_symbol: str) -> None:
        var = self._fresh_var("cmp")
        lhs = self._get_var(node.operands[0])
        rhs = self._get_var(node.operands[1])
        self._emit(f"const bool {var} = {lhs} {op_symbol} {rhs};")
        self._var_map[node.name] = var

    def _emit_lt(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_cmp(node, "<")

    def _emit_le(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_cmp(node, "<=")

    def _emit_gt(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_cmp(node, ">")

    def _emit_ge(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_cmp(node, ">=")

    def _emit_eq(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_cmp(node, "==")

    def _emit_ne(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_cmp(node, "!=")

    def _emit_mathfn(self, node: IRNode, fn_name: str) -> None:
        var = self._fresh_var(fn_name)
        x = self._get_var(node.operands[0])
        dtype = self._metal_type(node.result_type) if node.result_type else "float"
        self._emit(f"const {dtype} {var} = {fn_name}({x});")
        self._var_map[node.name] = var

    def _emit_exp(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "exp")

    def _emit_log(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "log")

    def _emit_sqrt(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "sqrt")

    def _emit_rsqrt(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "rsqrt")

    def _emit_abs(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "abs")

    def _emit_tanh(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "tanh")

    def _emit_sin(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "sin")

    def _emit_cos(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "cos")

    def _emit_floor(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "floor")

    def _emit_ceil(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_mathfn(node, "ceil")

    def _emit_where(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("sel")
        cond = self._get_var(node.operands[0])
        true_val = self._get_var(node.operands[1])
        false_val = self._get_var(node.operands[2])
        dtype = self._metal_type(node.result_type) if node.result_type else "float"
        self._emit(f"const {dtype} {var} = {cond} ? {true_val} : {false_val};")
        self._var_map[node.name] = var

    def _emit_cast(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("cast")
        x = self._get_var(node.operands[0])
        dtype = node.attrs.get("dtype", ScalarType.FLOAT32)
        metal_type = dtype.metal_name if isinstance(dtype, ScalarType) else "float"
        self._emit(f"const {metal_type} {var} = static_cast<{metal_type}>({x});")
        self._var_map[node.name] = var

    def _emit_zeros(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("z")
        dtype = self._metal_type(node.result_type) if node.result_type else "float"
        self._emit(f"const {dtype} {var} = {dtype}(0);")
        self._var_map[node.name] = var

    def _emit_full(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("f")
        val = node.attrs.get("value", 0)
        dtype = self._metal_type(node.result_type) if node.result_type else "float"
        self._emit(f"const {dtype} {var} = {dtype}({val});")
        self._var_map[node.name] = var

    def _emit_reduce_sum(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("rsum")
        x = self._get_var(node.operands[0])
        block = kernel.block_size
        self._shared_mem_declarations.append(
            f"threadgroup float shared_reduce[{(block + 31) // 32}];"
        )
        self._emit(f"float {var} = threadgroup_reduce_add({x}, shared_reduce, lid, {block});")
        self._var_map[node.name] = var

    def _emit_reduce_max(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("rmax")
        x = self._get_var(node.operands[0])
        self._emit(f"float {var} = simd_reduce_max({x});")
        self._var_map[node.name] = var

    def _emit_dot(self, node: IRNode, kernel: KernelIR) -> None:
        # For now, emit a simple multiply-accumulate pattern
        # Full matrix multiply will be added in optimizer pass
        var = self._fresh_var("dot")
        a = self._get_var(node.operands[0])
        b = self._get_var(node.operands[1])
        self._emit(f"float {var} = {a} * {b};  // simplified dot — use simdgroup_matrix for full matmul")
        self._var_map[node.name] = var

    def _emit_atomic_add(self, node: IRNode, kernel: KernelIR) -> None:
        ptr = self._get_var(node.operands[0])
        offsets = self._get_var(node.operands[1])
        value = self._get_var(node.operands[2])
        self._emit(f"atomic_fetch_add_explicit((device atomic_float*)&{ptr}[{offsets}], {value}, memory_order_relaxed);")

    def _emit_barrier(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit("threadgroup_barrier(mem_flags::mem_threadgroup);")

    def _emit_and(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "&")

    def _emit_or(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "|")

    def _emit_xor(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "^")

    def _emit_shl(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, "<<")

    def _emit_shr(self, node: IRNode, kernel: KernelIR) -> None:
        self._emit_binop(node, ">>")

    def _emit_neg(self, node: IRNode, kernel: KernelIR) -> None:
        var = self._fresh_var("neg")
        x = self._get_var(node.operands[0])
        dtype = self._metal_type(node.result_type) if node.result_type else "float"
        self._emit(f"const {dtype} {var} = -{x};")
        self._var_map[node.name] = var
