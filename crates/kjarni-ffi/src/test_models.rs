//! Models the unit tests run on. A test that needs a registry model calls
//! [`ensure`], which downloads it once into the normal Kjarni cache; a download
//! that fails fails the test. Models outside the registry come pinned through
//! [`golden`].

#[path = "../../../tests/support/golden.rs"]
pub mod golden;

/// Downloads `name` from the registry unless it is already in the cache.
pub fn ensure(name: &str, gguf: bool) {
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(kjarni::registry::download_model(name, gguf, true))
        .unwrap_or_else(|e| panic!("downloading {name}: {e}"));
}
