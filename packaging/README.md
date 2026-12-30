# Releasing Quench

For maintainers. A release is one archive for Apple silicon, a Homebrew bottle made from it, and the release text. The version comes from [`VERSION`](../VERSION) and the text from the matching section of [`CHANGELOG.md`](../CHANGELOG.md).

## Build and test

1. Set `VERSION` and write its section in `CHANGELOG.md`. Commit both, because the programs print the commit they were built from.
2. Run `make release`. It refuses to start while a tracked file has uncommitted changes. `RELEASE_ALLOW_DIRTY=1` allows a test archive, whose programs report `-dirty` after the commit. It writes to `build/release/`:
   - `quench-vVERSION-macos-arm64.tar.gz` and its `.sha256`
   - `notes.md`, the release text with the checksum filled in
   - `quench.rb`, the Homebrew formula without a bottle
3. Run `packaging/homebrew/bottle.sh`. It installs the archive from a temporary local tap, packs it as `quench-VERSION.arm64_tahoe.bottle.tar.gz`, installs it again from that bottle, runs the formula's test and audit, adds the bottle to `quench.rb`, and removes the tap and the install.
4. Unpack the archive in an empty folder outside the repository and try `quench doctor`, `list`, `check`, `run` and `serve` with an installed model. `run` and `serve` use the GPU, so follow the [live server steps](../AGENTS.md) first.

Nothing is uploaded by any of these. A later commit that changes a program or a file in the archive needs a new archive, and a new archive needs a new bottle.

## Publish

Tag the commit that the archive was built from. `quench --version` prints it. With tag signing on, `git tag` fails without a message, so pass one with `-m`.

```sh
git tag -m "Quench 0.5.0" v0.5.0 COMMIT
git push origin v0.5.0
gh release create v0.5.0 -R DeeStiz/quench --verify-tag --title "Quench 0.5.0" --notes-file build/release/notes.md \
  build/release/quench-v0.5.0-macos-arm64.tar.gz build/release/quench-v0.5.0-macos-arm64.tar.gz.sha256 \
  build/release/quench-0.5.0.arm64_tahoe.bottle.tar.gz
```

Then copy `build/release/quench.rb` to `Formula/quench.rb` in `DeeStiz/homebrew-tap` and push. The formula downloads from the release, so publish the release first. Check the result with `brew install deestiz/tap/quench`.

## Homebrew

The formula installs the archive as it is. Without a bottle, Homebrew refuses to install it on a Mac that has no developer tools, even though nothing is compiled. The bottle avoids that. It is marked for macOS 26 (Tahoe), and Homebrew also uses it on later versions.

`brew install deestiz/tap/quench` adds the tap by itself. Homebrew 7 then asks once whether to trust the formula, because it comes from outside Homebrew's own collection, and installs after a `y`. It does not ask when it runs in a script.

## The recording in the README

`docs/assets/quench-run.svg` is a real run at its real speed. Make a new one when the speed or the output changes. The GPU has to be free, so follow the [live server steps](../AGENTS.md) first. Put the `quench` you want to show on `PATH`.

```sh
python3.15 tools/terminal_capture.py record run.cast 'quench run Qwen3.5-4B-4bit "Why is the sky blue?"'
python3.15 tools/terminal_capture.py draw run.cast docs/assets/quench-run.svg
```

## What macOS does with a downloaded copy

The programs are signed ad hoc, not with an Apple developer certificate, and Apple has not notarized them. Tested on macOS 27.3:

| How it got there | Result |
| --- | --- |
| `brew install` | Runs. Homebrew does not mark its downloads. |
| `curl`, unpacked with `tar` | Runs. `curl` does not mark its downloads. |
| Browser, unpacked with `tar` in a terminal | Runs. `tar` does not pass the browser's mark on. |
| Browser, unpacked by double-clicking in Finder | Blocked, with the message below |

The message is a window titled “quench” Not Opened. It says "Apple could not verify “quench” is free of malware that may harm your Mac or compromise your privacy." and has two buttons, Move to Trash and Done. Neither opens the program. There are two ways past it:

- **Clear the mark from the whole folder.** The release text tells people to do this, and it worked in our test.

  ```sh
  xattr -dr com.apple.quarantine quench-v0.5.0-macos-arm64
  ```

- **Allow it in System Settings.** We have not tried this. [Apple's steps](https://support.apple.com/guide/mac-help/mh40616/mac): within about an hour of the warning, open System Settings > Privacy & Security, go to Security, click Open, then Open Anyway, and enter your login password. That allows the program you tried to start, and Quench has five.

Each launch of a marked copy opens the window, so do not test this on a Mac that someone is using. `spctl --assess --type execute FILE` opens nothing, but it rejects marked and unmarked copies alike, because neither is notarized.

## Notarizing

This is the real fix for browser downloads: Apple scans the programs, and macOS can then verify them. It needs a paid Apple Developer account and has not been done.

1. Create a Developer ID Application certificate and a notary password, and save them with `xcrun notarytool store-credentials quench`.
2. In `make release`, sign each program before the archive is made: `codesign --force --timestamp --options runtime --sign "Developer ID Application: NAME (TEAM)" PROGRAM`.
3. Zip the signed folder with `ditto -c -k --keepParent FOLDER quench.zip`. The notary service takes zip, pkg and dmg files, not tar.gz.
4. Send it with `xcrun notarytool submit quench.zip --keychain-profile quench --wait`.
5. Pack the same signed programs into the release archive and make a new bottle from it.

Apple [cannot attach its ticket to a plain program](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow#Staple-the-ticket-to-your-distribution), so the first launch of a browser download asks Apple online. A notarized `.pkg` or `.dmg` can carry the ticket. `--options runtime` also stops a program from loading libraries that someone else signed, so a `quench-server` signed this way needs the `com.apple.security.cs.disable-library-validation` entitlement to load the image, voice and embedding libraries that people build themselves.
