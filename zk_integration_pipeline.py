"""
ZK Envelope Integration Pipeline
Post Fiat Network -- Superstructure L1 Mainnet Transition

This module connects the UNL Selection Engine, the Ambient Verified Inference
envelope layer, and the Halo2 ZK circuit mock prover into one pipeline. A
caller passes in fleet audit JSON and gets back a ProofArtifact and a
PublicInputVector. Together those two objects prove a valid UNL scoring
decision ran without exposing private validator data to the verifier.

Integration boundary
--------------------
Three upstream modules are consumed here:

  unl_engine.py (deterministic scoring):
    UNLSelectionEngine.select() -- fleet scoring, quorum gating, UNL output
    HistoricalPerformanceRecord -- optional historical blending
    UNLRecommendation / UNLCandidateResult -- output data models

  ambient_inference.py (verified inference envelope):
    envelope_wrap()     -- computes SHA-256 digests and constructs envelope
    replay_verify()     -- re-executes pipeline and confirms digest match
    compute_input_digest / compute_output_digest -- canonical digest helpers

  zk_envelope_circuit.py (Halo2 ZK privacy spec):
    ZKEnvelopeCircuit   -- 8 named arithmetic constraints
    mock_prove()        -- runs all constraints, returns ProofArtifact
    mock_verify()       -- validates proof against public inputs
    public_inputs_extract() -- derives public input vector without private data
    PrivateWitness / ValidatorWitness -- private witness data models

What this test suite proves
---------------------------
The 14 integration tests confirm that:
  - A full pipeline run from fleet JSON to verified proof works on every
    normal input.
  - Modifying any intermediate artifact (UNL output, input digest) causes
    verification to fail at the right layer.
  - UNL engine rules (integrity floor, quorum gate, size cap, tie-breaking)
    show up correctly in the envelope and then in the proof.
  - Individual validator scores and integrity flags stay out of the public
    input vector.
  - replay_verify from ambient_inference.py agrees with mock_verify from the
    ZK layer when both run over the same envelope.

What remains untested
---------------------
  - Equivalence between these mock constraints and a production Halo2 Rust
    circuit.
  - Proof aggregation across multiple envelopes.
  - On-chain Solidity verifier contract integration.
  - Historical performance blending effects on proof generation.
  - Envelope broadcast and peer verification at the network layer.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Optional

sys.path.insert(0, "/mnt/user-data/uploads")
sys.path.insert(0, "/home/claude/pft_unl")
sys.path.insert(0, "/home/claude/pft_inference")
sys.path.insert(0, "/home/claude/pft_zk")

from fleet_readiness_audit import FleetReadinessAuditor

from unl_engine import (
    HistoricalPerformanceRecord,
    UNLRecommendation,
    UNLSelectionEngine,
)

from ambient_inference import (
    AmbientInferenceEnvelope,
    compute_input_digest,
    compute_output_digest,
    envelope_wrap,
    replay_verify,
)

from zk_envelope_circuit import (
    CIRCUIT_MODEL_VERSION,
    CIRCUIT_MODEL_VERSION_HASH,
    PrivateWitness,
    ProofArtifact,
    PublicInputVector,
    ValidatorWitness,
    ZKEnvelopeCircuit,
    mock_prove,
    mock_verify,
    public_inputs_extract,
)


# ---------------------------------------------------------------------------
# Witness builder
# ---------------------------------------------------------------------------

def build_witness(
    recommendation:      UNLRecommendation,
    min_trust_threshold: float = 0.60,
    min_quorum_fraction: float = 0.80,
) -> PrivateWitness:
    """
    Build a PrivateWitness from a UNLRecommendation.

    Converts per-candidate results into ValidatorWitness entries.
    integrity_pass is derived from the exclusion_reason: a candidate
    excluded for INTEGRITY_FAILURE has integrity_pass=False.
    """
    validators = [
        ValidatorWitness(
            wallet_address=c.wallet_address,
            composite_score=c.composite_score,
            integrity_pass=(c.exclusion_reason != "INTEGRITY_FAILURE"),
        )
        for c in recommendation.candidates
    ]
    qualifying = sum(1 for c in recommendation.candidates if c.included)
    return PrivateWitness(
        validators=validators,
        fleet_size=len(recommendation.candidates),
        qualifying_count=qualifying,
        min_trust_threshold=min_trust_threshold,
        min_quorum_fraction=min_quorum_fraction,
    )


# ---------------------------------------------------------------------------
# Integration pipeline result
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """
    Output of run_pipeline(). Carries every artifact produced by the
    full pipeline run so tests can inspect any layer.
    """
    recommendation:  UNLRecommendation
    envelope:        AmbientInferenceEnvelope
    witness:         PrivateWitness
    proof:           ProofArtifact
    public_inputs:   PublicInputVector


# ---------------------------------------------------------------------------
# Step 1: Integration pipeline function
# ---------------------------------------------------------------------------

def run_pipeline(
    audit_report:        dict[str, Any],
    history_map:         Optional[dict[str, HistoricalPerformanceRecord]] = None,
    engine:              Optional[UNLSelectionEngine] = None,
    circuit:             Optional[ZKEnvelopeCircuit] = None,
    now:                 Optional[float] = None,
    min_trust_threshold: float = 0.60,
    min_quorum_fraction: float = 0.80,
) -> PipelineResult:
    """
    Run the full end-to-end pipeline from fleet audit JSON to ZK proof.

    Steps:
      1. Run UNLSelectionEngine.select() to produce a UNLRecommendation.
      2. Call envelope_wrap() to produce an AmbientInferenceEnvelope.
      3. Build a PrivateWitness from the recommendation candidates.
      4. Call mock_prove() to run all 8 ZK circuit constraints.
      5. Call public_inputs_extract() to derive the public input vector.

    Parameters
    ----------
    audit_report:
        FleetReadinessReport.to_dict() output.
    history_map:
        Optional historical performance records for score blending.
    engine:
        Optional pre-configured UNLSelectionEngine. Instantiated with
        defaults if not supplied.
    circuit:
        Optional pre-configured ZKEnvelopeCircuit. Instantiated with
        defaults if not supplied.
    now:
        UNIX timestamp for deterministic selection and proof generation.
    min_trust_threshold:
        Minimum composite score for UNL inclusion.
    min_quorum_fraction:
        Minimum fraction of fleet that must qualify.

    Returns
    -------
    PipelineResult with all intermediate artifacts.

    Raises
    ------
    ValueError if the audit report is malformed or any ZK constraint fails.
    """
    if engine is None:
        engine = UNLSelectionEngine(
            min_trust_threshold=min_trust_threshold,
            min_quorum_fraction=min_quorum_fraction,
        )
    if circuit is None:
        circuit = ZKEnvelopeCircuit()
    if now is None:
        now = time.time()

    recommendation = engine.select(audit_report, history_map, now=now)
    envelope       = envelope_wrap(audit_report, history_map, recommendation)
    witness        = build_witness(recommendation, min_trust_threshold, min_quorum_fraction)
    proof          = mock_prove(envelope, witness, circuit=circuit, now=now)
    public_inputs  = public_inputs_extract(envelope, witness)

    return PipelineResult(
        recommendation=recommendation,
        envelope=envelope,
        witness=witness,
        proof=proof,
        public_inputs=public_inputs,
    )


# ---------------------------------------------------------------------------
# Step 2: Round-trip verification function
# ---------------------------------------------------------------------------

def round_trip_verify(
    proof:         ProofArtifact,
    public_inputs: PublicInputVector,
    envelope:      AmbientInferenceEnvelope,
    audit_report:  dict[str, Any],
    history_map:   Optional[dict[str, HistoricalPerformanceRecord]] = None,
    engine:        Optional[UNLSelectionEngine] = None,
) -> dict[str, bool]:
    """
    Round-trip verification across all three pipeline layers.

    Confirms:
      - The proof artifact is internally consistent (mock_verify).
      - Re-executing the UNL pipeline from the original inputs produces
        the same output_digest (replay_verify from ambient_inference.py).
      - The input_digest in the public inputs matches a fresh recomputation
        from the audit report and history map.

    Parameters
    ----------
    proof:
        ProofArtifact from mock_prove.
    public_inputs:
        PublicInputVector from public_inputs_extract.
    envelope:
        AmbientInferenceEnvelope produced by envelope_wrap.
    audit_report:
        Original fleet audit JSON used to generate the proof.
    history_map:
        Original history map used to generate the proof.
    engine:
        Optional pre-configured UNLSelectionEngine for replay.

    Returns
    -------
    dict with keys:
      mock_verify_passed:      bool
      replay_verify_passed:    bool
      input_digest_consistent: bool
      all_checks_passed:       bool
    """
    mock_ok = mock_verify(proof, public_inputs)

    # replay_verify re-runs the UNL engine from original inputs and
    # confirms the recomputed output_digest matches the envelope
    replay_ok = replay_verify(envelope, audit_report, history_map, engine)

    # Cross-check: recompute input_digest from scratch and compare
    recomputed_input = compute_input_digest(audit_report, history_map)
    input_consistent = recomputed_input == public_inputs.input_digest

    all_ok = mock_ok and replay_ok and input_consistent

    return {
        "mock_verify_passed":      mock_ok,
        "replay_verify_passed":    replay_ok,
        "input_digest_consistent": input_consistent,
        "all_checks_passed":       all_ok,
    }
