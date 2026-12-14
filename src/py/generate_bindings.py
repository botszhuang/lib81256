import os
import re
import shutil
import sys
from pygccxml import parser
from pygccxml import declarations

castxml_path = shutil.which("castxml") or "../usr/bin/castxml"
if not os.path.exists(castxml_path) and shutil.which("castxml") is None:
    print("錯誤：系統中找不到 'castxml'。請安裝 (例如：'sudo apt install castxml')。")
    sys.exit(1)

os.environ["CASTXML_RESOURCES"] = os.path.join(os.path.dirname(castxml_path), "../share/castxml")

py_dir = os.path.abspath(os.path.dirname(__file__))
root_src = os.path.abspath(os.path.join(py_dir, ".."))
if not os.path.exists(os.path.join(root_src, "pic")):
    root_src = os.path.abspath("src")

include_dirs = [root_src, py_dir]

config = parser.xml_generator_configuration_t(
    xml_generator_path=castxml_path,
    xml_generator='castxml',
    cflags='-std=c++20 -D_GNU_SOURCE -DCASTXML_BYPASS',
    include_paths=include_dirs
)

header_files = [
    os.path.join(root_src, 'hello/hello.h'),
    os.path.join(root_src, 'pic/globalClass.h'),
    os.path.join(root_src, 'pic/class.h')
]
existing_headers = [h for h in header_files if os.path.exists(h)]

print(f"正在解析標頭檔: {existing_headers}")
parsed_decls = parser.parse(existing_headers, config)
global_ns = declarations.get_global_namespace(parsed_decls)

try:
    py_entry_ns = global_ns.namespace('py_entry')
    funcs = py_entry_ns.free_functions(allow_empty=True)
    py_entry_classes = py_entry_ns.classes(allow_empty=True)
except Exception:
    funcs = []
    py_entry_classes = []

global_classes = global_ns.classes(allow_empty=True)
all_classes = list(py_entry_classes) + list(global_classes)

output_inc = os.path.join(py_dir, 'bindings.inc')
tmp_inc = output_inc + '.tmp'

with open(tmp_inc, 'w') as f:
    for func in funcs:
        namespace_name = func.parent.name
        qualified_name = f"{namespace_name}::{func.name}"
        f.write(f'm.def("{func.name}", &{qualified_name});\n')
    f.write("\n")

    unique_classes = {}
    for cls in all_classes:
        if not cls.name:
            continue
        if cls.location and "/usr/" in cls.location.file_name:
            continue
        qualified_cls = cls.name if cls.parent.name == "::" else f"{cls.parent.name}::{cls.name}"
        if qualified_cls not in unique_classes:
            unique_classes[qualified_cls] = cls

    # 預先掃描哪些模板類別同時擁有 <float> 與 <double>
    tpl_counts = {}
    for cls in unique_classes.values():
        m_tpl = re.match(r'^(\w+)<(float|double)>$', cls.name.replace(" ", ""))
        if m_tpl:
            tpl_counts.setdefault(m_tpl.group(1), set()).add(m_tpl.group(2))

    dual_precision_bases = {k for k, v in tpl_counts.items() if v == {'float', 'double'}}
    template_variants = {}
    non_void_methods = {}

    for qualified_cls, cls in unique_classes.items():
        m_tpl = re.match(r'^(\w+)<(float|double)>$', cls.name.replace(" ", ""))
        if m_tpl and m_tpl.group(1) in dual_precision_bases:
            base_tpl_name, tpl_type = m_tpl.group(1), m_tpl.group(2)
            # 先綁定到內部暫存名稱，稍後由 Proxy 接管並從 module 移除，不產生 Doggo_pipiDouble / Float
            py_cls_name = f"__impl_{base_tpl_name}_{tpl_type}"
            template_variants.setdefault(base_tpl_name, {})[tpl_type] = py_cls_name
        else:
            safe_name = re.sub(r'<([^>]+)>', lambda m: m.group(1).title().replace(" ", ""), cls.name)
            py_cls_name = safe_name[0].upper() + safe_name[1:]

        f.write(f'py::class_<{qualified_cls}>(m, "{py_cls_name}")\n')
        f.write('    .def(py::init<>())\n')

        for var in cls.variables(allow_empty=True):
            if var.access_type == 'public':
                if declarations.is_const(var.decl_type):
                    f.write(f'    .def_readonly("{var.name}", &{qualified_cls}::{var.name})\n')
                else:
                    f.write(f'    .def_readwrite("{var.name}", &{qualified_cls}::{var.name})\n')

        for mem_func in cls.member_functions(allow_empty=True):
            if mem_func.access_type == 'public':
                f.write(f'    .def("{mem_func.name}", &{qualified_cls}::{mem_func.name})\n')
                if m_tpl and m_tpl.group(1) in dual_precision_bases:
                    if mem_func.return_type is not None and not declarations.is_void(mem_func.return_type):
                        non_void_methods.setdefault(m_tpl.group(1), set()).add(mem_func.name)

        f.write("    ;\n\n")

    # 注入單一名稱 (如 doggo_pipi) 的自動 dtype 偵測類別，並刪除暫存的底層類別屬性
    for base_name, variants in template_variants.items():
        cls_f32 = variants['float']
        cls_f64 = variants['double']
        getters_repr = repr(sorted(non_void_methods.get(base_name, set())))
        f.write(f'''{{
    py::dict ns;
    ns["m"] = m;
    py::exec(R"PYBIND_PROXY(
def _make_auto_proxy(m, base_name, cls_f32_name, cls_f64_name, non_void_names):
    cls_f32 = getattr(m, cls_f32_name)
    cls_f64 = getattr(m, cls_f64_name)
    delattr(m, cls_f32_name)
    delattr(m, cls_f64_name)
    non_void_set = set(non_void_names)

    def _parse_explicit_dtype(dtype):
        if dtype in (float, "float64", "double", "f8"):
            return "float64"
        if dtype in ("float32", "single", "f4"):
            return "float32"
        import numpy as np
        dt_name = np.dtype(dtype).name
        if dt_name in ("float32", "float64"):
            return dt_name
        raise TypeError(f"Unsupported dtype for {{base_name}}: {{dtype!r}} (expected float32 or float64)")

    def _detect_dtype(objs):
        for obj in objs:
            dt = getattr(obj, "dtype", None)
            if dt is not None:
                dt_name = getattr(dt, "name", str(dt))
                if dt_name in ("float32", "float64"):
                    return dt_name
            elif isinstance(obj, (list, tuple)):
                res = _detect_dtype(obj)
                if res:
                    return res
        return None

    class AutoPrecisionProxy:
        def __init__(self, *args, dtype=None, **kwargs):
            object.__setattr__(self, "_impl", None)
            object.__setattr__(self, "_ops", [])
            if dtype is not None:
                dt = _parse_explicit_dtype(dtype)
            else:
                dt = _detect_dtype(args) or _detect_dtype(kwargs.values())
            if dt is not None:
                self._materialize(dt, *args, **kwargs)

        def _materialize(self, dt, *init_args, **init_kwargs):
            cls = cls_f32 if dt == "float32" else cls_f64
            impl = cls(*init_args, **init_kwargs)
            for op, name, val in object.__getattribute__(self, "_ops"):
                if op == "setattr":
                    setattr(impl, name, val)
                elif op == "call":
                    a, kw = val
                    getattr(impl, name)(*a, **kw)
            object.__getattribute__(self, "_ops").clear()
            object.__setattr__(self, "_impl", impl)
            return impl

        def __setattr__(self, name, value):
            impl = object.__getattribute__(self, "_impl")
            if impl is not None:
                setattr(impl, name, value)
                return
            if not hasattr(cls_f64, name):
                raise AttributeError(f"'{{base_name}}' object has no attribute '{{name}}'")
            dt = _detect_dtype((value,))
            if dt is not None:
                impl = self._materialize(dt)
                setattr(impl, name, value)
            else:
                object.__getattribute__(self, "_ops").append(("setattr", name, value))

        def __getattr__(self, name):
            impl = object.__getattribute__(self, "_impl")
            if impl is not None:
                return getattr(impl, name)

            if (name.startswith("__") and name.endswith("__")) or not hasattr(cls_f64, name):
                raise AttributeError(f"'{{base_name}}' object has no attribute '{{name}}'")

            for op, k, val in reversed(object.__getattribute__(self, "_ops")):
                if op == "setattr" and k == name:
                    return val

            cls_attr = getattr(cls_f64, name)
            if isinstance(cls_attr, property) or not callable(cls_attr):
                impl = self._materialize("float64")
                return getattr(impl, name)

            def _deferred_method(*args, **kwargs):
                cur_impl = object.__getattribute__(self, "_impl")
                if cur_impl is not None:
                    return getattr(cur_impl, name)(*args, **kwargs)
                dt = _detect_dtype(args) or _detect_dtype(kwargs.values())
                if dt is not None:
                    cur_impl = self._materialize(dt)
                    return getattr(cur_impl, name)(*args, **kwargs)
                if name in non_void_set:
                    cur_impl = self._materialize("float64")
                    return getattr(cur_impl, name)(*args, **kwargs)
                object.__getattribute__(self, "_ops").append(("call", name, (args, kwargs)))
                return None

            return _deferred_method

        def __repr__(self):
            impl = object.__getattribute__(self, "_impl")
            return repr(impl) if impl is not None else f"<{{base_name}} proxy (precision pending)>"

    AutoPrecisionProxy.__name__ = base_name
    AutoPrecisionProxy.__qualname__ = base_name
    AutoPrecisionProxy.__module__ = m.__name__
    setattr(m, base_name, AutoPrecisionProxy)

_make_auto_proxy(m, "{base_name}", "{cls_f32}", "{cls_f64}", {getters_repr})
)PYBIND_PROXY", ns);
}}
''')

os.replace(tmp_inc, output_inc)
print("成功生成 bindings.inc！")