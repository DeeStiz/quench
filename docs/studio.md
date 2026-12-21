# Quench 3D

Use **Quench 3D** on an Apple silicon Mac to turn a description or up to four photos into editable Sand3D source and a mesh. The app talks only to the [local Dust server](server-api.md#sandflow-dust-9b) on port 8090. Generation temporarily selects Dust and attempts to restore the previous LLM afterward. A model switch can evict cached chat state. You can open and rebuild existing source offline.

## Build and open

Install Blender 5.3.1 or newer at `/Applications/Blender.app` and use Xcode with Swift 6. The app targets macOS 15 or newer. Download the [Sand3D](https://github.com/Sandflow-ai/sand3d) archive once if it is missing.

```sh
export SAND3D_ARCHIVE="$HOME/.local/share/dust-build/sandflow.tar.gz"
mkdir -p "$(dirname "$SAND3D_ARCHIVE")"
curl -fL https://codeload.github.com/Sandflow-ai/sand3d/tar.gz/9b1e7c579788c2c41445a830764e47549ee5115f -o "$SAND3D_ARCHIVE"
make studio
open "build/Quench 3D.app"
```

The build verifies the archive SHA-256, bundles the pinned Sand3D source and Apache license and signs the app locally. Blender supplies its own Python. The app needs no pip environment. The Dust weights are separate and the publisher lists them under [CC BY-NC 4.0](https://huggingface.co/Sandflow/dust-research-v1-9b).

## Make a model

1. Choose **Description** and specify the object, dimensions and features. For example, try “A 60 mm tall aquarium intake guard with vertical slots and a 20 mm mounting collar.” Or choose **Photos** and add one to four still views of the same object. The app converts them to PNG at up to 2048 pixels on the long side. Dust takes photos without a caption.
2. Choose **Generate model** (⌘Return). Source streams into the editor. A complete generation starts a Blender job automatically. If the model stops early, review the draft before building. When you press **Stop** during a queued request, the app waits for the server to finish switching models so it can restore the previous one.
3. Drag to orbit, Shift-drag to pan and scroll or pinch to zoom. Use the controls for top view, wireframe and reset. Double-click also resets the camera. The viewer shows the STL geometry with neutral shading and overall X, Y and Z bounds in millimetres.
4. Open **Source** to change dimensions or features. **Build revision** (⌘B) saves the program and builds a new version. **Import source** (⌘O) opens a local Sand3D file for editing. Building a revision works without running Dust again.
5. Choose **Export** to save binary STL, 3MF, GLB or the saved Python program. STL coordinates and 3MF units are millimetres. GLB uses metres and retains Blender materials. Check wall thickness, fit and mesh quality in a slicer before printing. Dimensions inferred from photos are estimates.

## Files and limits

Each build saves a directory under `~/Dust/Projects/<UUID>/`. The folder button reveals the selected revision. It includes `revision.json` with the parent ID and prompt, `source.py`, any converted input photos, `build.log` and the successful exports. Failed builds keep the source and leave older revisions intact. Build your edits to retain them. To remove a revision, move its directory out of Projects while the app is closed.

Only the native client starts Blender. The HTTP server returns text. Each build runs headless with factory settings, auto-execution disabled, a clean environment and a private temporary directory. The macOS sandbox profile denies network access, restricts file writes to the job and blocks reads from user homes outside the app resources and job. The builder limits source to 1 MiB, geometry to two million triangles and Blender time to three minutes. It rejects general imports and private attributes, exposes a subset of Python with Sand3D and math, and calls the first function without arguments if top-level code creates no mesh. Review unfamiliar imported programs before building. These controls do not guarantee protection against malicious code or excessive memory use.

Run `make studio-test` for request validation, isolated Blender builds, scale, export signatures, revision recovery and malformed mesh checks. It uses a disposable library and needs no live Quench server. For live QA, follow the GPU coordination rules, verify the previous model is restored and compare bounds by reimporting GLB alongside the print files.
