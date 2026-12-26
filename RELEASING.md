# Releasing

1. Set the version in `Cargo.toml`: `[workspace.package]` and the `kenlm-*`
   entries of `[workspace.dependencies]`. Update `CHANGELOG.md`.
2. Check the packages. This builds every crate as crates.io will serve it:

   ```sh
   cargo publish --workspace --dry-run
   ```

3. Commit, then publish. Cargo orders the crates by their dependencies and skips
   `kenlm-python` and `kenlm-mobile`, which are not for crates.io:

   ```sh
   cargo login
   cargo publish --workspace
   ```

4. Tag the commit as `v` and the version, and push the tag:

   ```sh
   git tag v0.1.0
   git push origin v0.1.0
   ```

   The [Release workflow](.github/workflows/release.yml) then creates a GitHub
   release with Python wheels, the command-line tools, the Android libraries and
   checksums. It stops if
   the tag does not match the version in `Cargo.toml`. Versions with a hyphen,
   such as `0.2.0-rc.1`, become pre-releases.

Start the workflow by hand to build the same files without a release.

A published version cannot be changed or deleted, only yanked. docs.rs builds the
documentation by itself.
