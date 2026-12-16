"""Blender-only builder. All input and output stay inside a sandbox job."""
import ast
import atexit
import builtins
import math
from pathlib import Path
import struct
import sys
import zipfile
from types import SimpleNamespace
from xml.sax.saxutils import quoteattr

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
# Sand3D 1.7's frame cleanup needs live RNA, already gone at Blender 5.3 exit.
hooks = []
register = atexit.register


def defer(fn, *args, **kwargs):
    if fn.__module__ == "sand3d.frames":
        hooks.append(fn)
        return fn
    return register(fn, *args, **kwargs)


atexit.register = defer
try:
    import sand3d as s3d
finally:
    atexit.register = register


def program(source):
    """Accept parts programs and top-level builds. No general module imports."""
    tree = ast.parse(source, "source.py")
    allowed = "abs all any bool dict enumerate float int len list map max min range reversed round set sorted str sum tuple zip isinstance ValueError".split()
    names = {"__builtins__": {k: getattr(builtins, k) for k in allowed}}
    api = SimpleNamespace(**{k: getattr(s3d, k) for k in s3d.__all__
                             if k not in {"export", "empty_scene", "fingerprint"}})
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name not in ("math", "sand3d"):
                    raise ValueError(f"Only math and sand3d imports are supported (line {stmt.lineno})")
                names[alias.asname or alias.name] = api if alias.name == "sand3d" else math
    tree.body = [n for n in tree.body if not isinstance(n, ast.Import)]
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.With, ast.AsyncWith,
                              ast.Global, ast.Nonlocal, ast.While, ast.Try, ast.Delete))
            or isinstance(node, ast.Attribute) and (
                not isinstance(node.ctx, ast.Load) or node.attr.startswith("_")
                or node.attr in {"format", "format_map", "export", "load", "save", "execute"})
            or isinstance(node, ast.Name) and node.id.startswith("__")):
            raise ValueError(f"Unsupported expression at source.py line {node.lineno}")
    s3d.empty_scene()
    exec(compile(tree, "source.py", "exec"), names)
    parts = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if parts and not any(o.type == "MESH" for o in bpy.context.scene.objects):
        names[parts[0]]()
    bpy.context.view_layer.update()


def geometry(mm):
    """Evaluated world coordinates, right-handed Z-up, millimetres."""
    deps = bpy.context.evaluated_depsgraph_get()
    total = 0
    for original in bpy.context.scene.objects:
        if original.type != "MESH" or original.hide_render:
            continue
        obj = original.evaluated_get(deps)
        mesh = obj.to_mesh()
        try:
            mesh.calc_loop_triangles()
            total += len(mesh.loop_triangles)
            if total > 2_000_000:
                raise ValueError("Simplify the model to under two million triangles.")
            if not mesh.loop_triangles:
                continue
            matrix = obj.matrix_world
            verts = [(matrix @ v.co) * mm for v in mesh.vertices]
            if not all(math.isfinite(x) for p in verts for x in p):
                raise ValueError("Non-finite vertex coordinate")
            reverse = matrix.to_3x3().determinant() < 0
            faces = [tuple(t.vertices)[::-1] if reverse else tuple(t.vertices)
                     for t in mesh.loop_triangles]
            yield original.name, verts, faces
        finally:
            obj.to_mesh_clear()


def write_print_files(job, mm):
    types = ('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    relationships = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                     '<Relationship Id="rel0" Target="/3D/3dmodel.model" '
                     'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    record = struct.Struct("<12fH")
    count = 0
    ids = []
    with (job / "model.stl").open("wb") as stl, zipfile.ZipFile(
            job / "model.3mf", "w", compression=zipfile.ZIP_DEFLATED) as package:
        stl.write(bytes(84))
        package.writestr("[Content_Types].xml", types)
        package.writestr("_rels/.rels", relationships)
        with package.open("3D/3dmodel.model", "w") as xml:
            xml.write(b'<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>')
            for i, (name, verts, faces) in enumerate(geometry(mm), 1):
                ids.append(i)
                xml.write(f'<object id="{i}" type="model" name={quoteattr(name)}><mesh><vertices>'.encode())
                for x, y, z in verts:
                    xml.write(f'<vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>'.encode())
                xml.write(b"</vertices><triangles>")
                for a, b, c in faces:
                    p, q, r = verts[a], verts[b], verts[c]
                    normal = (q - p).cross(r - p).normalized()
                    stl.write(record.pack(*normal, *p, *q, *r, 0))
                    xml.write(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>'.encode())
                count += len(faces)
                xml.write(b"</triangles></mesh></object>")
            xml.write(b"</resources><build>")
            for i in ids:
                xml.write(f'<item objectid="{i}"/>'.encode())
            xml.write(b"</build></model>")
        if not count:
            raise ValueError("The program produced no mesh. Check the first function and return value.")
        stl.seek(80)
        stl.write(struct.pack("<I", count))


def build(job):
    if bpy.app.version < (5, 3, 1):
        raise RuntimeError("Install Blender 5.3.1 or newer.")
    program((job / "source.py").read_text(encoding="utf-8"))
    mm = {"mm": 1, "cm": 10, "m": 1000}[s3d.units()]
    write_print_files(job, mm)
    # Blender's glTF exporter expects metre coordinates. Scale all roots,
    # including assemblies with parented parts, exactly once.
    for obj in bpy.context.scene.objects:
        if obj.parent is None:
            obj.location *= mm / 1000
            obj.scale *= mm / 1000
    bpy.context.view_layer.update()
    result = bpy.ops.export_scene.gltf(filepath=str(job / "model.glb"),
                                       export_format="GLB", use_renderable=True)
    if "FINISHED" not in result:
        raise RuntimeError("Blender could not export GLB")


try:
    build(Path(sys.argv[sys.argv.index("--") + 1]))
finally:
    for cleanup in hooks:
        cleanup()
