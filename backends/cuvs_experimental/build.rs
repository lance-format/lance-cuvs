// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Record which cuVS checkout this backend is compiling against.
//!
//! `cuvsVersionGet` only returns `x.y.z`, so two commits from the same
//! development cycle look identical at runtime. The checkout revision is
//! baked in here and logged when the Python module loads.

use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest_dir =
        Path::new(&std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR")).to_path_buf();
    let cuvs_dir = manifest_dir.join("../../third_party/cuvs");
    println!(
        "cargo:rerun-if-changed={}",
        cuvs_dir.join(".git/HEAD").display()
    );

    let rev = git_rev(&cuvs_dir).unwrap_or_else(|error| {
        println!("cargo:warning=could not read the cuVS checkout revision: {error}");
        "unknown".to_string()
    });
    let version = workspace_version(&cuvs_dir.join("rust/Cargo.toml")).unwrap_or_else(|error| {
        println!("cargo:warning=could not read the cuVS workspace version: {error}");
        "unknown".to_string()
    });
    println!("cargo:rustc-env=LANCE_CUVS_PINNED_REV={rev}");
    println!("cargo:rustc-env=LANCE_CUVS_PINNED_VERSION={version}");
}

fn git_rev(cuvs_dir: &Path) -> Result<String, String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(cuvs_dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    let rev = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if rev.is_empty() {
        return Err("git rev-parse returned an empty revision".to_string());
    }
    Ok(rev)
}

fn workspace_version(cargo_toml: &Path) -> Result<String, String> {
    let text = std::fs::read_to_string(cargo_toml).map_err(|error| error.to_string())?;
    let mut in_package = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "[workspace.package]" {
            in_package = true;
            continue;
        }
        if in_package && trimmed.starts_with('[') {
            break;
        }
        if in_package {
            if let Some(value) = trimmed.strip_prefix("version") {
                let value = value
                    .trim()
                    .trim_start_matches('=')
                    .trim()
                    .trim_matches('"');
                if !value.is_empty() {
                    return Ok(value.to_string());
                }
            }
        }
    }
    Err(format!(
        "no workspace.package version in {}",
        cargo_toml.display()
    ))
}
