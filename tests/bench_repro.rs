// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CPU-safe schema and regression-classification tests for benchmark manifests.
//!
//! These tests do not require a GPU and must not consult hardware budgets.

use myelin_accelerator::bench::{
    BenchmarkManifest, MANIFEST_SCHEMA_VERSION, RedactionContext, RegressionBudget,
    RegressionClass, SampleSource, canonicalize_json_value, capture_toolchain, classify,
    compare_one, comparison_report, parse_enforce_flag,
};
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bench")
        .join(name)
}

#[derive(Debug, Deserialize)]
struct ClassificationFixture {
    budget: RegressionBudget,
    cases: Vec<ClassificationCase>,
    report: Value,
}

#[derive(Debug, Deserialize)]
struct ClassificationCase {
    name: String,
    baseline_samples_us: Vec<f64>,
    current_samples_us: Vec<f64>,
    expected_class: RegressionClass,
}

#[test]
fn sanitized_manifest_is_parseable_with_null_device_fields() {
    let raw = std::fs::read_to_string(fixture("manifest.sanitized.json")).unwrap();
    let manifest: BenchmarkManifest = serde_json::from_str(&raw).expect("parse sanitized manifest");
    assert_eq!(manifest.schema_version, MANIFEST_SCHEMA_VERSION);
    assert!(manifest.device.name.is_none());
    assert!(manifest.device.uuid.is_none());
    assert!(manifest.device.compute_capability.is_none());
    assert!(manifest.power_clock.persistence_mode.is_none());
    assert!(manifest.power_clock.graphics_clock_mhz.is_none());
    assert!(!manifest.cases.is_empty());

    let value: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(value["schema_version"], 1);
    assert!(value["toolchain"].get("cargo").is_none());
    assert_eq!(manifest.toolchain.cargo, None);
    let dumped = serde_json::to_string(&value).unwrap();
    assert!(
        !dumped.contains("/home/"),
        "sanitized fixture must not contain /home/"
    );
    assert!(
        !dumped.to_ascii_lowercase().contains("alice"),
        "sanitized fixture must not contain a local username"
    );
}

#[test]
fn build_cargo_version_round_trips_without_executable_path() {
    // This test also runs with CARGO set to a nonexistent executable before
    // building, which exercises the missing field through the same entry point.
    let expected = match Command::new(env!("CARGO")).arg("--version").output() {
        Ok(output) if output.status.success() => {
            let stdout = String::from_utf8(output.stdout).expect("Cargo version is UTF-8");
            let mut words = stdout.split_whitespace();
            assert_eq!(words.next(), Some("cargo"));
            Some(words.next().expect("Cargo release version").to_owned())
        }
        Ok(_) => None,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => panic!("could not query Cargo version: {err}"),
    };

    let raw = std::fs::read_to_string(fixture("manifest.sanitized.json")).unwrap();
    let mut manifest: BenchmarkManifest = serde_json::from_str(&raw).unwrap();
    manifest.toolchain = capture_toolchain();
    assert_eq!(manifest.toolchain.cargo, expected);

    let value = serde_json::to_value(&manifest).unwrap();
    assert_eq!(
        value["toolchain"].get("cargo").map(Value::as_str),
        expected.as_deref().map(Some)
    );
    if let Some(version) = expected.as_deref() {
        assert!(!version.contains(['/', '\\', ':']));
    }
    let decoded: BenchmarkManifest = serde_json::from_value(value).unwrap();
    assert_eq!(decoded, manifest);
}

#[test]
fn fixture_classification_is_deterministic() {
    let raw = std::fs::read_to_string(fixture("comparison.fixture.json")).unwrap();
    let fixture: ClassificationFixture =
        serde_json::from_str(&raw).expect("parse comparison fixture");
    let budget = fixture.budget;
    let mut rows = Vec::new();
    for case in &fixture.cases {
        let row = compare_one(
            &case.name,
            SampleSource::Samples(&case.baseline_samples_us),
            SampleSource::Samples(&case.current_samples_us),
            &budget,
        );
        assert_eq!(
            row.class, case.expected_class,
            "class mismatch for {}",
            case.name
        );
        // Re-running with the same samples must not flip the class.
        assert_eq!(
            classify(
                SampleSource::Samples(&case.baseline_samples_us),
                SampleSource::Samples(&case.current_samples_us),
                &budget
            ),
            case.expected_class
        );
        rows.push(row);
    }

    let report = comparison_report(rows, budget, false, Vec::new());
    assert!(!report.enforced);
    assert_eq!(parse_enforce_flag(None), Ok(false));

    assert_eq!(
        serde_json::to_value(&report).expect("serialize comparison report"),
        fixture.report
    );
}

#[test]
fn default_ci_cannot_fail_on_hardware_enforcement() {
    assert_eq!(parse_enforce_flag(None), Ok(false));
    assert_eq!(parse_enforce_flag(Some("0")), Ok(false));
    assert!(parse_enforce_flag(Some("treu")).is_err());
}

#[test]
fn canonical_json_never_leaks_home_or_tokens() {
    let ctx = RedactionContext {
        home: Some("/home/alice".into()),
        user: Some("alice".into()),
    };
    let value = serde_json::json!({
        "nvcc": "/home/alice/cuda/bin/nvcc",
        "note": format!("token=ghp_{}", "a".repeat(36)),
        "z": 1,
        "a": 2,
    });
    let out = canonicalize_json_value(value, &ctx);
    let text = serde_json::to_string(&out).unwrap();
    assert!(!text.contains("alice"));
    assert!(!text.contains("/home/"));
    assert!(!text.contains("ghp_"));
    let keys: Vec<_> = out.as_object().unwrap().keys().cloned().collect();
    assert_eq!(keys, vec!["a", "note", "nvcc", "z"]);
}
