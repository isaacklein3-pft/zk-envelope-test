"""
Integration tests for the ZK Envelope pipeline wired against the UNL engine.

All fleet data is built inline using real FleetReadinessAuditor and
TelemetrySnapshot objects. No external services or network calls.

Covers all 14 required scenarios:
  1.  Valid fleet produces verifiable proof end-to-end
  2.  Tampered UNL output fails verification
  3.  Tampered input digest fails verification
  4.  Integrity-floored validator reflected in envelope and proof
  5.  Quorum failure propagates through envelope to proof rejection
  6.  Empty fleet produces valid envelope with zero-validator proof rejection
  7.  Public inputs exclude private witness fields
  8.  replay_verify matches envelope round-trip through ZK pipeline
  9.  Model version mismatch between UNL engine config and envelope fails proof
  10. Timestamp bounds enforced through integrated pipeline
  11. Maximum UNL size cap reflected in envelope constraints
  12. Tie-breaking determinism preserved through envelope wrapping
  13. Proof artifact schema validation
  14. Composite score breakdown consistency between UNL output and envelope input digest
"""

import copy
import sys
import time

import pytest

sys.path.insert(0, "/mnt/user-data/uploads")
sys.path.insert(0, "/home/claude/pft_unl")
sys.path.insert(0, "/home/claude/pft_inference")
sys.path.insert(0, "/home/claude/pft_zk")
sys.path.insert(0, "/home/claude/pft_integration")

from fleet_readiness_audit import (
    FleetReadinessAuditor,
    TelemetrySnapshot,
    SIGNAL_HEARTBEAT, SIGNAL_LATENCY_P95, SIGNAL_CEREMONY_SUCCESS,
    SIGNAL_SLOT_PARTICIPATION, SIGNAL_RESOURCE, SIGNAL_INTEGRITY, SIGNAL_FRESHNESS,
)
from unl_engine import UNLSelectionEngine
from ambient_inference import (
    compute_input_digest,
    compute_output_digest,
    _canonical_json,
    _sha256_hex,
)
from zk_envelope_circuit import (
    CIRCUIT_MODEL_VERSION,
    CIRCUIT_MODEL_VERSION_HASH,
    ZKEnvelopeCircuit,
    mock_prove,
    mock_verify,
    public_inputs_extract,
)
from zk_integration_pipeline import (
    PipelineResult,
    build_witness,
    round_trip_verify,
    run_pipeline,
)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

CHANNELS = [
    SIGNAL_HEARTBEAT, SIGNAL_LATENCY_P95, SIGNAL_CEREMONY_SUCCESS,
    SIGNAL_SLOT_PARTICIPATION, SIGNAL_RESOURCE, SIGNAL_INTEGRITY, SIGNAL_FRESHNESS,
]

FIXED_NOW = 1774580100.0
FIXED_SELECTION_TS = 1774580000.0


def _entry(wallet: str, op: str) -> dict:
    return {
        "wallet_address": wallet,
        "software_version": "2.1.0",
        "operator_id": op,
        "expected_telemetry_channels": CHANNELS,
        "deployment_metadata": {
            "environment": "mainnet",
            "region": "us-east-1",
            "deploy_timestamp": "2026-03-25T00:00:00Z",
        },
    }


def _healthy(wallet: str) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        wallet_address=wallet,
        heartbeat_age_seconds=30.0,
        latency_p95_ms=180.0,
        ceremony_success_rate=0.98,
        slot_participation_rate=0.97,
        resource_utilization_pct=62.0,
        integrity_pass=True,
        freshness_age_seconds=45.0,
    )


def _integrity_failed(wallet: str) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        wallet_address=wallet,
        heartbeat_age_seconds=30.0,
        latency_p95_ms=180.0,
        ceremony_success_rate=0.98,
        slot_participation_rate=0.97,
        resource_utilization_pct=62.0,
        integrity_pass=False,
        freshness_age_seconds=45.0,
    )


def _degraded(wallet: str) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        wallet_address=wallet,
        heartbeat_age_seconds=120.0,
        latency_p95_ms=390.0,
        ceremony_success_rate=0.60,
        slot_participation_rate=0.70,
        resource_utilization_pct=79.0,
        integrity_pass=True,
        freshness_age_seconds=80.0,
    )


def _make_report(wallets, ops, integrity_fails=()):
    manifest = [_entry(w, o) for w, o in zip(wallets, ops)]
    telemetry = {
        w: _integrity_failed(w) if w in integrity_fails else _healthy(w)
        for w in wallets
    }
    return FleetReadinessAuditor().audit(manifest, telemetry).to_dict()


def _standard_report():
    return _make_report(
        wallets=("rAlpha1", "rBeta2", "rGamma3", "rDelta4", "rEpsilon5"),
        ops=("op-A", "op-B", "op-A", "op-B", "op-A"),
    )


# ---------------------------------------------------------------------------
# TEST 1: Valid fleet produces verifiable proof end-to-end
# ---------------------------------------------------------------------------

class TestValidPipelineEndToEnd:
    def test_full_pipeline_returns_verified_proof(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        assert mock_verify(result.proof, result.public_inputs) is True

    def test_pipeline_result_has_all_artifacts(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        assert result.recommendation is not None
        assert result.envelope is not None
        assert result.witness is not None
        assert result.proof is not None
        assert result.public_inputs is not None

    def test_selected_unl_matches_envelope_output_digest(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        recomputed = compute_output_digest(result.recommendation)
        assert recomputed == result.envelope.output_digest

    def test_round_trip_verify_passes(self):
        report = _standard_report()
        result = run_pipeline(report, now=FIXED_NOW)
        checks = round_trip_verify(
            result.proof, result.public_inputs,
            result.envelope, report,
        )
        assert checks["all_checks_passed"] is True
        assert checks["mock_verify_passed"] is True
        assert checks["replay_verify_passed"] is True
        assert checks["input_digest_consistent"] is True


# ---------------------------------------------------------------------------
# TEST 2: Tampered UNL output fails verification
# ---------------------------------------------------------------------------

class TestTamperedUNLOutput:
    def test_tampered_output_digest_fails_mock_verify(self):
        from ambient_inference import AmbientInferenceEnvelope
        report = _standard_report()
        result = run_pipeline(report, now=FIXED_NOW)

        # Corrupt the output_digest in the envelope, then rebuild the proof
        # The public_inputs will still have the original output_digest, causing mismatch
        corrupted_pi = public_inputs_extract(result.envelope, result.witness)
        # Manually swap output_digest to something wrong
        from zk_envelope_circuit import PublicInputVector
        bad_pi = PublicInputVector(
            request_hash=corrupted_pi.request_hash,
            input_digest=corrupted_pi.input_digest,
            output_digest="a" * 64,
            model_version_hash=corrupted_pi.model_version_hash,
            timestamp_unix=corrupted_pi.timestamp_unix,
            quorum_threshold_met=corrupted_pi.quorum_threshold_met,
            integrity_floor_applied=corrupted_pi.integrity_floor_applied,
        )
        assert mock_verify(result.proof, bad_pi) is False

    def test_tampered_selected_unl_changes_output_digest(self):
        report = _standard_report()
        result = run_pipeline(report, now=FIXED_NOW)
        original_digest = result.envelope.output_digest

        # Different size cap changes which validators are included,
        # which changes the output_digest without failing quorum
        engine2 = UNLSelectionEngine(min_trust_threshold=0.0, max_unl_size=2)
        rec2 = engine2.select(report, now=FIXED_NOW)
        from ambient_inference import envelope_wrap
        env2 = envelope_wrap(report, None, rec2)
        assert env2.output_digest != original_digest


# ---------------------------------------------------------------------------
# TEST 3: Tampered input digest fails verification
# ---------------------------------------------------------------------------

class TestTamperedInputDigest:
    def test_tampered_audit_report_fails_round_trip(self):
        report = _standard_report()
        result = run_pipeline(report, now=FIXED_NOW)

        tampered = copy.deepcopy(report)
        tampered["total_validators"] = 999
        checks = round_trip_verify(
            result.proof, result.public_inputs,
            result.envelope, tampered,
        )
        assert checks["input_digest_consistent"] is False
        assert checks["all_checks_passed"] is False

    def test_tampered_validator_data_changes_input_digest(self):
        report = _standard_report()
        original_digest = compute_input_digest(report, None)

        tampered = copy.deepcopy(report)
        tampered["validators"][0]["wallet_address"] = "rEvil999"
        assert compute_input_digest(tampered, None) != original_digest


# ---------------------------------------------------------------------------
# TEST 4: Integrity-floored validator reflected in envelope and proof
# ---------------------------------------------------------------------------

class TestIntegrityFloorPropagation:
    def test_integrity_fail_reflected_in_public_inputs(self):
        # 5 validators, 1 with integrity failure, still meets 80% quorum
        report = _make_report(
            wallets=("rAlpha1", "rBeta2", "rGamma3", "rDelta4", "rEpsilon5"),
            ops=("op-A", "op-B", "op-A", "op-B", "op-A"),
            integrity_fails=("rGamma3",),
        )
        result = run_pipeline(report, now=FIXED_NOW, min_trust_threshold=0.0)
        assert result.public_inputs.integrity_floor_applied is True

    def test_integrity_failed_candidate_has_zero_score_in_witness(self):
        report = _make_report(
            wallets=("rAlpha1", "rBeta2", "rGamma3", "rDelta4", "rEpsilon5"),
            ops=("op-A", "op-B", "op-A", "op-B", "op-A"),
            integrity_fails=("rGamma3",),
        )
        result = run_pipeline(report, now=FIXED_NOW, min_trust_threshold=0.0)
        failed = next(
            v for v in result.witness.validators
            if not v.integrity_pass
        )
        assert failed.composite_score == 0.0

    def test_integrity_failed_excluded_from_unl(self):
        report = _make_report(
            wallets=("rAlpha1", "rBeta2", "rGamma3", "rDelta4", "rEpsilon5"),
            ops=("op-A", "op-B", "op-A", "op-B", "op-A"),
            integrity_fails=("rGamma3",),
        )
        result = run_pipeline(report, now=FIXED_NOW, min_trust_threshold=0.0)
        assert "rGamma3" not in result.recommendation.selected_unl


# ---------------------------------------------------------------------------
# TEST 5: Quorum failure propagates through envelope to proof rejection
# ---------------------------------------------------------------------------

class TestQuorumFailurePropagation:
    def test_quorum_failure_raises_on_prove(self):
        # 2 validators, both degraded, high threshold -- 0 qualify, quorum fails
        manifest = [_entry("rAlpha1", "op-A"), _entry("rBeta2", "op-B")]
        telemetry = {
            "rAlpha1": _degraded("rAlpha1"),
            "rBeta2":  _degraded("rBeta2"),
        }
        report = FleetReadinessAuditor().audit(manifest, telemetry).to_dict()
        with pytest.raises(ValueError, match="Circuit unsatisfiable"):
            run_pipeline(report, now=FIXED_NOW, min_trust_threshold=0.99)

    def test_quorum_failure_not_met_in_public_inputs(self):
        manifest = [_entry("rAlpha1", "op-A"), _entry("rBeta2", "op-B")]
        telemetry = {
            "rAlpha1": _degraded("rAlpha1"),
            "rBeta2":  _degraded("rBeta2"),
        }
        report = FleetReadinessAuditor().audit(manifest, telemetry).to_dict()
        engine = UNLSelectionEngine(min_trust_threshold=0.99)
        recommendation = engine.select(report, now=FIXED_NOW)
        from ambient_inference import envelope_wrap
        envelope = envelope_wrap(report, None, recommendation)
        witness = build_witness(recommendation, 0.99)
        pi = public_inputs_extract(envelope, witness)
        assert pi.quorum_threshold_met is False


# ---------------------------------------------------------------------------
# TEST 6: Empty fleet produces valid envelope with zero-validator proof rejection
# ---------------------------------------------------------------------------

class TestEmptyFleet:
    def test_empty_fleet_pipeline_raises_on_prove(self):
        report = FleetReadinessAuditor().audit([], {}).to_dict()
        with pytest.raises(ValueError, match="Circuit unsatisfiable"):
            run_pipeline(report, now=FIXED_NOW)

    def test_empty_fleet_envelope_has_valid_digests(self):
        # Build envelope manually without going through proof (which would fail)
        report = FleetReadinessAuditor().audit([], {}).to_dict()
        engine = UNLSelectionEngine()
        rec = engine.select(report, now=FIXED_NOW)
        from ambient_inference import envelope_wrap
        envelope = envelope_wrap(report, None, rec)
        assert len(envelope.input_digest) == 64
        assert len(envelope.output_digest) == 64
        assert rec.selected_unl == []


# ---------------------------------------------------------------------------
# TEST 7: Public inputs exclude private witness fields
# ---------------------------------------------------------------------------

class TestPrivateFieldExclusion:
    def test_no_individual_scores_in_public_inputs(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        pi_dict = result.public_inputs.__dict__
        assert "composite_score" not in pi_dict
        assert "validators" not in pi_dict
        assert "integrity_pass" not in pi_dict

    def test_no_wallet_addresses_in_public_inputs(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        pi_dict = result.public_inputs.__dict__
        assert "wallet_address" not in pi_dict

    def test_public_inputs_contains_only_aggregate_flags(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        pi = result.public_inputs
        # Only boolean aggregates, not per-validator data
        assert isinstance(pi.quorum_threshold_met, bool)
        assert isinstance(pi.integrity_floor_applied, bool)


# ---------------------------------------------------------------------------
# TEST 8: replay_verify matches envelope round-trip through ZK pipeline
# ---------------------------------------------------------------------------

class TestReplayVerifyConsistency:
    def test_replay_verify_consistent_with_mock_verify(self):
        report = _standard_report()
        result = run_pipeline(report, now=FIXED_NOW)
        checks = round_trip_verify(
            result.proof, result.public_inputs,
            result.envelope, report,
        )
        assert checks["mock_verify_passed"] is True
        assert checks["replay_verify_passed"] is True

    def test_replay_verify_fails_on_tampered_report(self):
        report = _standard_report()
        result = run_pipeline(report, now=FIXED_NOW)
        tampered = copy.deepcopy(report)
        tampered["validators"][0]["wallet_address"] = "rTampered"
        checks = round_trip_verify(
            result.proof, result.public_inputs,
            result.envelope, tampered,
        )
        assert checks["replay_verify_passed"] is False
        assert checks["all_checks_passed"] is False


# ---------------------------------------------------------------------------
# TEST 9: Model version mismatch fails proof
# ---------------------------------------------------------------------------

class TestModelVersionMismatch:
    def test_wrong_circuit_version_fails_prove(self):
        report = _standard_report()
        wrong_circuit = ZKEnvelopeCircuit(
            expected_model_version_hash=_sha256_hex(b"unl-selection-engine-v9.9.9")
        )
        with pytest.raises(ValueError, match="Circuit unsatisfiable"):
            run_pipeline(report, now=FIXED_NOW, circuit=wrong_circuit)

    def test_correct_circuit_version_passes(self):
        report = _standard_report()
        correct_circuit = ZKEnvelopeCircuit(
            expected_model_version_hash=CIRCUIT_MODEL_VERSION_HASH
        )
        result = run_pipeline(report, now=FIXED_NOW, circuit=correct_circuit)
        assert mock_verify(result.proof, result.public_inputs) is True


# ---------------------------------------------------------------------------
# TEST 10: Timestamp bounds enforced through integrated pipeline
# ---------------------------------------------------------------------------

class TestTimestampBounds:
    def test_stale_timestamp_fails_pipeline(self):
        report = _standard_report()
        # selection_timestamp = FIXED_NOW, but prove at FIXED_NOW + 48h
        stale_now = FIXED_NOW + 48 * 3600
        # Run selection with FIXED_NOW so envelope has that timestamp
        engine = UNLSelectionEngine()
        recommendation = engine.select(report, now=FIXED_NOW)
        from ambient_inference import envelope_wrap
        envelope = envelope_wrap(report, None, recommendation)
        witness = build_witness(recommendation)
        # Prove at stale_now -- C5 will fail
        with pytest.raises(ValueError, match="Circuit unsatisfiable"):
            mock_prove(envelope, witness, now=stale_now)

    def test_fresh_timestamp_passes_pipeline(self):
        report = _standard_report()
        fresh_now = FIXED_NOW + 60  # 60 seconds later
        engine = UNLSelectionEngine()
        recommendation = engine.select(report, now=FIXED_NOW)
        from ambient_inference import envelope_wrap
        envelope = envelope_wrap(report, None, recommendation)
        witness = build_witness(recommendation)
        proof = mock_prove(envelope, witness, now=fresh_now)
        pi = public_inputs_extract(envelope, witness)
        assert mock_verify(proof, pi) is True


# ---------------------------------------------------------------------------
# TEST 11: Maximum UNL size cap reflected in envelope constraints
# ---------------------------------------------------------------------------

class TestUNLSizeCap:
    def test_size_cap_limits_selected_unl(self):
        report = _standard_report()
        result = run_pipeline(report, now=FIXED_NOW, min_trust_threshold=0.0)
        # Cap at 2 -- only 2 should be included
        engine = UNLSelectionEngine(min_trust_threshold=0.0, max_unl_size=2)
        recommendation = engine.select(report, now=FIXED_NOW)
        assert len(recommendation.selected_unl) == 2

    def test_size_cap_envelope_digest_differs_from_uncapped(self):
        report = _standard_report()
        uncapped = run_pipeline(report, now=FIXED_NOW, min_trust_threshold=0.0)
        engine_capped = UNLSelectionEngine(min_trust_threshold=0.0, max_unl_size=2)
        recommendation_capped = engine_capped.select(report, now=FIXED_NOW)
        from ambient_inference import envelope_wrap
        envelope_capped = envelope_wrap(report, None, recommendation_capped)
        # Different UNL selection means different output_digest
        assert envelope_capped.output_digest != uncapped.envelope.output_digest


# ---------------------------------------------------------------------------
# TEST 12: Tie-breaking determinism preserved through envelope wrapping
# ---------------------------------------------------------------------------

class TestTieBreakingDeterminism:
    def test_identical_inputs_produce_identical_envelope(self):
        report = _standard_report()
        result1 = run_pipeline(report, now=FIXED_NOW)
        result2 = run_pipeline(report, now=FIXED_NOW)
        # Same inputs, same now -- envelopes must be identical
        assert result1.envelope.input_digest  == result2.envelope.input_digest
        assert result1.envelope.output_digest == result2.envelope.output_digest

    def test_tie_broken_by_wallet_address_lexicographic(self):
        # Two validators with identical telemetry
        manifest = [_entry("rZeta9", "op-A"), _entry("rAlpha1", "op-B")]
        telemetry = {
            "rZeta9":  _healthy("rZeta9"),
            "rAlpha1": _healthy("rAlpha1"),
        }
        report = FleetReadinessAuditor().audit(manifest, telemetry).to_dict()
        engine = UNLSelectionEngine(min_trust_threshold=0.0)
        rec = engine.select(report, now=FIXED_NOW)
        # rAlpha1 < rZeta9 lexicographically -- should be ranked first
        assert rec.candidates[0].wallet_address == "rAlpha1"

    def test_tie_breaking_stable_across_pipeline_runs(self):
        manifest = [_entry("rZeta9", "op-A"), _entry("rAlpha1", "op-B")]
        telemetry = {"rZeta9": _healthy("rZeta9"), "rAlpha1": _healthy("rAlpha1")}
        report = FleetReadinessAuditor().audit(manifest, telemetry).to_dict()
        digests = set()
        for _ in range(5):
            engine = UNLSelectionEngine(min_trust_threshold=0.0)
            rec = engine.select(report, now=FIXED_NOW)
            from ambient_inference import envelope_wrap
            env = envelope_wrap(report, None, rec)
            digests.add(env.output_digest)
        assert len(digests) == 1  # always the same


# ---------------------------------------------------------------------------
# TEST 13: Proof artifact schema validation
# ---------------------------------------------------------------------------

class TestProofArtifactSchema:
    def test_proof_to_dict_has_required_keys(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        d = result.proof.to_dict()
        for key in ("public_inputs", "proof_bytes", "circuit_version", "proved_at"):
            assert key in d

    def test_public_inputs_in_proof_are_correct_types(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        d = result.proof.to_dict()["public_inputs"]
        assert len(d["request_hash"]) == 64
        assert len(d["input_digest"]) == 64
        assert len(d["output_digest"]) == 64
        assert isinstance(d["quorum_threshold_met"], bool)
        assert isinstance(d["integrity_floor_applied"], bool)
        assert isinstance(d["timestamp_unix"], float)

    def test_proof_bytes_contains_constraint_log_with_8_entries(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        log = result.proof.proof_bytes["constraint_log"]
        assert len(log) == 8
        assert result.proof.proof_bytes["all_constraints_satisfied"] is True
        assert result.proof.proof_bytes["constraint_count"] == 8


# ---------------------------------------------------------------------------
# TEST 14: Composite score breakdown consistency
# ---------------------------------------------------------------------------

class TestScoreBreakdownConsistency:
    def test_score_breakdown_sums_to_composite(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        for c in result.recommendation.candidates:
            breakdown_sum = sum(d.weighted_score for d in c.score_breakdown)
            assert abs(breakdown_sum - c.composite_score) < 1e-5, (
                f"{c.wallet_address}: sum {breakdown_sum:.8f} != {c.composite_score:.8f}"
            )

    def test_input_digest_commits_to_audit_report(self):
        report = _standard_report()
        result = run_pipeline(report, now=FIXED_NOW)
        recomputed = compute_input_digest(report, None)
        assert recomputed == result.envelope.input_digest
        assert recomputed == result.public_inputs.input_digest

    def test_output_digest_commits_to_recommendation(self):
        result = run_pipeline(_standard_report(), now=FIXED_NOW)
        recomputed = compute_output_digest(result.recommendation)
        assert recomputed == result.envelope.output_digest
        assert recomputed == result.proof.proof_bytes["output_digest_committed"]
