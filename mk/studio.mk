# macOS client. Sand3D runs only in the short-lived Blender tool.
.PHONY: studio studio-test
studio: | build
	sh studio/build.sh

studio-test: studio
	xcrun swiftc -parse-as-library -swift-version 6 -D STUDIO_TEST studio/StudioCore.swift tests/studio_test.swift -o build/studio-test
	build/studio-test
