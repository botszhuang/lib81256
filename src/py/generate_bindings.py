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

    for qualified_cls, cls in unique_classes.items():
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

        f.write("    ;\n\n")

os.replace(tmp_inc, output_inc)
print("成功生成 bindings.inc！")
