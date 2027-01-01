# Security

## Report a problem

Report it privately. On GitHub, open the **Security** tab of this repository and choose **Report a vulnerability**. If that button is missing, [open an issue](https://github.com/DeeStiz/quench/issues/new) that only asks for a private contact and says nothing about the problem.

Include what an attacker can do, the steps or a file that show it, your Quench version and your macOS version. Leave out API keys and private prompts.

Checkpoints are data to Quench. It runs no code from a model folder, so a crafted model file that crashes it or writes out of bounds is a security problem worth reporting.

## Versions that get fixes

Fixes go to `main` and into the next release. Only the [latest release](https://github.com/DeeStiz/quench/releases/latest) is supported.

## What the server exposes

These are the defaults of `quench-server` and `quench serve`. The [server guide](docs/server.md#who-can-use-the-server) has the options.

- **Programs on this Mac** can use everything without a key, whichever user runs them. The server listens on `127.0.0.1:8090`. With `--api-key`, only `/health`, the icons and CORS `OPTIONS` preflights answer without the key.
- **Other computers** cannot connect until you set `--host`. Set a key as well. Requests travel unencrypted, and there is no rate limit.
- **Web pages** are refused, and so are requests addressed to an unknown host name. `--allow-origin` allows a page. An allowed page can do everything a program on this Mac can.
- **Models.** Clients can use the models you registered and any supported chat model in the `--models-dir` folder, switch between them and resize a model's `context_length` via `POST /v1/models/load` (which reopens the engine and drops cached conversations for all clients until restart). They cannot name a file, a folder or a URL for the server to open.
- **Disk.** Chat prompts stay in memory. `--park-dir`, `--glimmer-prefix-dir` and `quench serve --workspace-cache`, all off by default, save them to disk unencrypted and share that store across all clients of the server. `--save-conversations`, off by default too, adds [whole Glimmer conversations](docs/server.md#save-whole-glimmer-conversations) with replies and tool results. `--record`, also off by default, saves full prompts, replies, tool results and images. Quench encrypts none of these files, so make sure the disk is encrypted, for example with FileVault. Only your account can read [a recording](docs/commands.md#replay-recorded-chats) or a saved conversation. Until a video request ends, other users of the Mac can read its pictures in `/tmp` and its prompt in the process list.
- **The log** goes to standard error. It names clients and models, and it holds the text of speech transcripts. It does not hold prompts, replies or keys.
- **Libraries.** Image, speech and embedding libraries and `quench-media` are loaded from the folder of `quench-server` or from the path you give, never from the current folder.
