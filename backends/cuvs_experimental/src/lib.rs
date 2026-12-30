// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental backend for `pylance-cuvs`.
//!
//! It is built against a cuVS checkout rather than a crates.io release, and the
//! loader selects it only when `LANCE_CUVS_BACKEND=experimental`.
//!
//! This backend crate is intentionally narrow:
//! - it trains IVF_PQ models with cuVS,
//! - it encodes a Lance dataset into a partition-local artifact,
//! - and it stops before Lance's canonical finalize step.
//!
//! Callers are expected to pass the returned artifact and training outputs back
//! to Lance's own index creation APIs.

mod backend;
mod cuda;
#[cfg(feature = "python")]
mod python;

pub use backend::{
    CuvsVectorBuildBackend, IvfPqBuildParams, PartitionArtifactBuildOutput, TrainedIvfPqIndex,
    VectorBuildBackend, VectorIndexBuildOutput, VectorIndexBuildParams, VectorIndexKind,
    assign_ivf_pq_to_artifact, build_vector_index, train_ivf_pq,
};
