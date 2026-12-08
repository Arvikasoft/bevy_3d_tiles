# Contributing

Thank you for your interest in `bevy_3d_tiles`. Issues and pull requests are
welcome.

## Before you open a pull request

Run the main checks that CI runs:

```sh
cargo fmt --check
cargo fmt --check --manifest-path prepare/Cargo.toml
cargo clippy --all-features --all-targets -- -D warnings
cargo clippy --manifest-path prepare/Cargo.toml --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown --all-features -- -D warnings
cargo test --all-features
cargo test --manifest-path prepare/Cargo.toml
```

- Keep a pull request to one topic. A small pull request gets a fast review.
- A change of behaviour comes with a test. A new option is off by default.
- Say in the description what breaks for a user of the last release, if
  anything does.
- CI for a first pull request starts after a maintainer approves the run.

## Code from other projects

Tell us in the pull request if a part of your change is a port or a copy of
code from a different project, and name the project and its license. The crate
is offered under MIT or Apache-2.0, so we can only take code that both licenses
allow. An implementation that you wrote from a specification or from public
documentation is fine.

## License of your contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed under MIT or Apache-2.0, at the user's option, without any
additional terms or conditions.
