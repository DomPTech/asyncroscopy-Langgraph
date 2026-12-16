**Build one library of deterministic microscope procedures, orchestrate it with LangGraph, and export the same procedure code into standalone challenge files. Use small models to interpret requests—not to control the inner measurement loop.**

## 1. Purpose, authority, and reading order

Use this document as the proposed implementation contract for the workflow library and AI Skill Factory. Treat **MUST**, **SHOULD**, and **MAY** as project requirements, recommendations, and optional extensions.

**Evidence boundary:** Treat challenge names, thresholds, submission details, AutoScript paths, and EDMORE/asyncroscopy compatibility in the supplied project brief as working requirements pending inspection of pinned upstream source. Do not present this design as an executed integration or a verified interpretation of the competition rules. The challenge repository and scorer were not independently verified while preparing this document.

All architecture, interfaces, schemas, and acceptance gates below are **proposed project decisions**, not claims about existing upstream implementations. Code blocks define intended interfaces or examples; they are not a completed microscope driver.

LangGraph supports shared-state graphs with both deterministic and model-driven nodes; it does not require LangChain as an additional abstraction layer.[doc14] Use that separation explicitly.

| Reader | Read first | Then read |
|---|---|---|
| Coding agent | Sections 2–6 | The section for its assigned component, then 16 |
| Microscopist | Sections 5, 7, 13 | Guides and task-specific acceptance gates |
| Factory developer | Sections 8–11 | Records and isolation requirements |
| Demo/integration developer | Sections 7, 12, 14 | Runtime recovery requirements |
| Reviewer | Sections 2, 10, 13, 15 | Evidence records and unresolved questions |

**First implementation milestone:** one hand-written autofocus procedure, one direct simulator adapter, one standalone export, and real scorer output. Do not begin by building a general-purpose agent platform.

## 2. Architectural decisions

### 2.1 One codebase, two execution profiles

Keep scientific algorithms in one place. Choose the transport and packaging at the boundary.

| Concern | `research_mcp` | `challenge_direct` |
|---|---|---|
| Procedure source | Shared | Shared |
| Role contracts | Shared | Shared |
| Instrument access | Approved asyncroscopy commands | Supplied AutoScript simulator object |
| Workflow runner | Deterministic LangGraph | Standalone `run(microscope, **params)` |
| Model calls during procedure execution | Forbidden | Forbidden |
| General network access in procedure | Forbidden | Forbidden |
| Framework dependencies | LangGraph and MCP in hosting layer | No repository, MCP, or LangGraph imports |
| Physical instrument use | Only after integration and approval checks | Refuse |
| Ground truth access | Evaluation service only | Evaluation service only |

Do not fork the algorithms into a “fast version” and a “portable version.” Permit separately recorded parameter presets and adapter optimizations only after measurement. Keep any scientifically different method as a named procedure variant with its own evidence.

**Transport clarification:** enforce “no network in the skill” as no skill-created connections, HTTP, MCP, model endpoints, or arbitrary sockets. Permit the challenge-authorized calls on the supplied microscope object, including transport performed internally by the vendor client. Verify that interpretation against the scorer before freezing the sandbox policy.

### 2.2 Three distinct graphs and runtimes

1. **Factory graph:** gather → author → validate → export/evaluate → repair or freeze → holdout → record. Models are allowed only in selected authoring and interpretation nodes.
2. **Request graph:** normalize goal → find compatible workflows → propose selection/settings → validate → obtain required approval → launch. Prefer deterministic lookup, then a small model, then escalation.
3. **Microscope workflow graph:** preflight → procedures → measured checks → bounded recovery → result. No model calls.

A workflow can be a LangGraph without being an LLM agent.[doc14] Use the word **deterministic** to mean code-defined decisions with no model inference, not a promise that camera measurements or floating-point results are identical on every run.

### 2.3 Project vocabulary

| Term | Required meaning |
|---|---|
| Role | Versioned operation contract: meaning, input, output, units, frames, completion, errors |
| Capability | A role implementation plus supported ranges, modes, calibration, and conformance evidence |
| Role map / adapter | Explicit translation from roles to one instrument interface |
| Scope | Validated synchronous role access for a procedure |
| Procedure | Complete bounded task algorithm exposed as `steps(scope, **params)` |
| Workflow | Deterministic LangGraph composition of procedures |
| Guide | `SKILL.md` instructions about selection, interpretation, and limitations |
| Lesson | A failure and proposed or confirmed explanation, linked to evidence |
| Test record | Immutable measurements for exact source, adapter, environment, and test cases |
| Exported skill | One standalone challenge-compatible Python file |

### 2.4 Non-negotiable invariants

- **INV-01:** Procedure code MUST use roles; it MUST NOT name vendor tools or inspect the underlying microscope client.
- **INV-02:** Measurements, thresholds, retries, stopping conditions, and limits MUST execute in code.
- **INV-03:** Models MUST NOT authorize instrument actions, alter safety limits, or certify success.
- **INV-04:** Procedure and workflow execution MUST NOT require a model after launch.
- **INV-05:** Ground truth MUST remain outside the candidate process and production runtime.
- **INV-06:** Exported skills MUST contain their full required algorithm, checks, and bounded recovery.
- **INV-07:** Capability discovery MUST distinguish unsupported, unverified, and verified capabilities.
- **INV-08:** An adapter MUST NOT silently substitute a different mode, coordinate frame, unit, or data representation.
- **INV-09:** Report simulator validation as empirical evidence on specified cases, not proof of universal correctness or physical-instrument readiness.
- **INV-10:** Success claims MUST name the tested source hash and evidence record.

## 3. Repository layout and dependency boundaries

Adopt `microworkflows` as the internal package name unless the existing repository already has a suitable package name. Preserve existing working modules where possible; map their responsibilities to this structure rather than rewriting them solely for naming consistency.

```text
microscope-workflows/
├── README.md
├── AGENTS.md                         # Short coding-agent rules; points here
├── MICROSCOPE_ARCHITECTURE.md
├── pyproject.toml
├── requirements.lock                 # Resolved deployment dependencies
├── configs/
│   ├── models.yaml                   # Provider IDs, revisions, routing budgets
│   ├── instruments/                  # Endpoint, adapter, calibration references
│   └── evaluation/                   # Public development suites only
├── src/microworkflows/
│   ├── core/
│   │   ├── values.py                 # Dataclasses and enums
│   │   ├── contracts.py              # Small ABCs
│   │   ├── roles.py                  # Canonical role definitions and schemas
│   │   └── errors.py                 # Stable error taxonomy
│   ├── runtime/
│   │   ├── scope.py                  # Validation, limits, dispatch, stop checks
│   │   ├── sessions.py               # Instrument ownership and worker lifetime
│   │   └── journal.py                # Action identity and recovery evidence
│   ├── rolemaps/
│   │   ├── autoscript.py             # Simulator-only direct adapter
│   │   ├── asyncroscopy.py           # Approved MCP command translation
│   │   └── conformance.py            # Shared adapter tests
│   ├── analysis/
│   │   ├── focus.py                  # Pure image metrics
│   │   ├── registration.py           # Pure image registration
│   │   ├── particles.py              # Segmentation and morphology
│   │   └── mosaic.py                 # Stitching and duplicate reconciliation
│   ├── procedures/
│   │   ├── tem_autofocus.py
│   │   ├── eucentric_height.py
│   │   ├── center_c2_aperture.py
│   │   ├── find_particles.py
│   │   └── raster_count.py
│   ├── workflows/
│   │   ├── registry.py               # Manifests and procedure bindings
│   │   ├── task_workflows.py         # Thin graph wrappers for scored tasks
│   │   └── particle_eds.py           # Composed research demo
│   ├── models/
│   │   ├── contracts.py              # Text extraction, authoring, speech ABCs
│   │   ├── router.py                 # Deterministic escalation policy
│   │   ├── cactus_needle.py          # Optional local intent/extraction adapter
│   │   ├── cactus_whistle.py         # Optional speech adapter
│   │   └── author.py                 # Configured code-authoring provider
│   ├── factory/
│   │   ├── graph.py                  # Seven-stage factory orchestration
│   │   ├── state.py                  # Small checkpointable state
│   │   ├── context.py                # Task-specific prompt assembly
│   │   ├── validation.py             # Static candidate checks
│   │   └── prompts/                  # Versioned author and repair prompts
│   ├── export/
│   │   ├── standalone.py            # Deterministic source assembly
│   │   └── templates/               # Pinned challenge wrapper and metadata
│   ├── evaluation/
│   │   ├── runner.py                 # Isolated candidate lifecycle
│   │   ├── oracle.py                 # Twin reset and hidden values
│   │   └── scoring.py                # Pinned scorer invocation/normalization
│   ├── library/
│   │   ├── discovery.py              # Exact compatibility filter, then ranking
│   │   ├── lessons.py                # Filter + keyword retrieval
│   │   └── records.py                # Immutable record persistence
│   └── server/
│       ├── tools.py                  # Existing list/show/run/stop + find
│       └── request_graph.py
├── guides/<workflow-name>/SKILL.md
├── records/
│   ├── attempts/<attempt-id>/
│   ├── tests/<record-id>.json
│   ├── lessons/<lesson-id>.md
│   └── conformance/<record-id>.json
├── skills/                           # Generated submission files; never hand-edit
│   ├── tem_autofocus.py
│   ├── eucentric_height.py
│   ├── center_c2_aperture.py
│   ├── find_particles.py
│   └── raster_count.py
└── tests/
    ├── unit/
    ├── contracts/
    ├── integration/
    ├── export/
    └── routing/
```

Keep the EDMORE configuration and TEM magnification command in the asyncroscopy repository. Record that repository's commit alongside this one. Do not duplicate its driver code here.

**Import policy:**

| Package | May import | Must not import |
|---|---|---|
| `core` | Standard library; NumPy for image value types if needed | LangGraph, MCP, providers, vendor clients |
| `analysis` | NumPy, SciPy, scikit-image | Scope, adapters, models, evaluation |
| `procedures` | Export-approved core values/contracts and analysis helpers | LangGraph, MCP, vendor clients, models, oracle |
| `runtime`, `rolemaps` | Core; interface-specific SDKs where needed | Factory prompts, model providers |
| `workflows` | Core, procedures, LangGraph | Vendor SDKs, model providers, oracle |
| `models` | Model contracts and provider SDKs | Instrument clients, actuation scope, oracle |
| `factory` | Model services, exporter, evaluation coordinator, records | Real instrument sessions |
| `evaluation` | Scorer and privileged twin interface | Production instrument endpoints |
| `server` | Discovery, request graph, runtime services | Unvalidated candidate execution |

Enforce import direction with a small CI import check. Use separate optional dependency groups for `research`, `factory`, `cactus`, and `test`. Keep the exported environment separate from the full development environment.

Do not create an abstract base class for every file. Introduce ABCs only at replacement boundaries: scope/adapter, model services, evaluation, and storage when a second implementation is needed.

## 4. Swift-like contract structuring in Python

Use **explicit conformance through small ABCs**, **dataclasses for values**, **generics for associated input/output types**, and **composition for capabilities**. Do not use `typing.Protocol` or a large `BaseMicroscope` inheritance hierarchy.

| Desired design concept | Project implementation rule |
|---|---|
| Protocol requirement | ABC with a small set of abstract methods |
| Conforming implementation | Explicit subclass, constructor injection, shared conformance tests |
| Value type | Prefer `@dataclass(frozen=True, slots=True)` |
| Associated input/output types | Generic role and procedure descriptors |
| Protocol composition | Compose role bindings in an adapter registry |
| Default behavior | Small shared helper or wrapper; no hidden instrument actions |
| Extension | Register a new tested role binding without changing algorithms |

### 4.1 Representative values and scope contract

Use this as the shape of the core interface. Keep external JSON validation separate from dataclass construction. Validate both adapter results and incoming requests; type annotations are not the runtime acceptance gate.

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar
import numpy as np

P = TypeVar("P")
R = TypeVar("R")

@dataclass(frozen=True, slots=True)
class Role(Generic[P, R]):
    name: str
    version: int
    operation: str
    request_type: type[P]
    response_type: type[R]

@dataclass(frozen=True, slots=True)
class NoArgs:
    pass

@dataclass(frozen=True, slots=True)
class FocusTarget:
    defocus_m: float

@dataclass(frozen=True, slots=True)
class FocusReading:
    defocus_m: float
    observed_at_s: float

@dataclass(frozen=True, slots=True)
class ImageRequest:
    width_px: int
    height_px: int
    exposure_s: float
    mode: str = "TEM"

@dataclass(frozen=True, slots=True)
class ImageFrame:
    pixels: np.ndarray
    pixel_size_xy_m: tuple[float, float]
    pixel_to_specimen_m: np.ndarray | None
    coordinate_frame_id: str | None
    acquired_at_s: float
    data_key: str | None = None

class Scope(ABC):
    @abstractmethod
    def act(self, role: Role[P, R], request: P) -> R:
        raise NotImplementedError

    @abstractmethod
    def read(self, role: Role[P, R], request: P) -> R:
        raise NotImplementedError

FOCUS_SET = Role(
    "optics.focus", 1, "act", FocusTarget, FocusReading
)
FOCUS_READ = Role(
    "optics.focus", 1, "read", NoArgs, FocusReading
)
IMAGE_ACQUIRE = Role(
    "acquire.image", 1, "act", ImageRequest, ImageFrame
)
```

Treat the frozen `ImageFrame` as an immutable envelope. Require the adapter to transfer buffer ownership or provide a read-only copy; do not rely on the envelope to make NumPy arrays immutable. Preserve original camera values and dtype in `pixels`; make explicit working copies for numerical processing.

Use typed role tokens inside hand-written procedures:

```python
reading = scope.read(FOCUS_READ, NoArgs())
scope.act(FOCUS_SET, FocusTarget(defocus_m=-60e-9))
frame = scope.act(IMAGE_ACQUIRE, ImageRequest(512, 512, 0.2))
```

Preserve the original string-based syntax as an optional **boundary facade**, not a second contract:

```python
scope.act("optics.focus", defocus_m=-60e-9)
```

If provided, the facade MUST resolve a registered operation, construct its request, run the same validators, and delegate to the typed scope. Do not expose arbitrary vendor method names through either interface.

### 4.2 Replacement boundaries

Define these ABCs when their milestone requires them:

| ABC | Required operations | Concrete implementations |
|---|---|---|
| `Scope` | Typed `act`, `read` | `ValidatedScope` |
| `InstrumentAdapter` | `capabilities`, `act`, `read`, `close` | `AutoScriptTwinAdapter`, `AsyncroscopyAdapter` |
| `StructuredExtractor` | `extract(request) -> ExtractionResult` | `NeedleExtractor`; optional larger fallback |
| `CodeAuthor` | `author(context) -> Candidate`, `repair(context) -> Candidate` | Configured authoring provider |
| `SpeechTranscriber` | `transcribe(audio) -> Transcript` | Optional `WhistleTranscriber` |
| `Evaluator` | `evaluate(artifact, suite_id) -> EvaluationReport` | Isolated simulator evaluator |
| `LessonStore` | `find(task, instrument, text)`, `save(lesson)` | Markdown-backed keyword store |

Keep the privileged `TwinOracle` separate from `InstrumentAdapter`; do not make the production adapter a subclass of the oracle. Pass service dependencies explicitly to graph builders, not through module globals.

Prefer a plain function plus `ProcedureSpec` over a subclass per procedure. The factory should author scientific code, not repetitive class boilerplate.

## 5. Role contracts and capability matching

### 5.1 Contract rules

For each role operation, define:

- Stable name, integer contract version, request dataclass, and response dataclass.
- Physical meaning, units, sign convention, coordinate frame, and absolute/relative semantics.
- Supported modes, required calibration, and valid ranges.
- Completion condition: accepted, settled, or acquired; specify which the role guarantees.
- Readback tolerance and observable effect test.
- Deadline, error classes, and whether retry is permitted.
- Mutated state, state restoration policy, and expected specimen exposure.

Use SI for physical quantities internally: metres, radians, seconds, amperes, and joules where applicable. Explicitly mark dimensionless controls, counts, and pixels. Never relabel an uncalibrated vendor control as metres.

### 5.2 Initial registry

| Role operation | Proposed normalized contract | Conformance requirement |
|---|---|---|
| `acquire.image / act` | Width/height in pixels, exposure in seconds, explicit TEM/STEM mode → raw `ImageFrame` | Shape, dtype, counts, calibration, orientation, acquisition freshness |
| `optics.focus / read, act` | Absolute reported objective defocus setting in metres → observed setting | Set/readback plus image response across a focus sweep |
| `stage.move / act` | Explicit target axes in metres and alpha/beta in radians; omitted axes unchanged → settled pose | Axis sign, preserved axes, settling, displacement and tilt behavior |
| `stage.read / read` | Current physical pose and timestamp | Do not return a cached command as a measured pose |
| `optics.magnification / read, act` | TEM mode, dimensionless nominal magnification → actual accepted setting | Readback and independently changed image scale |
| `optics.c2_aperture / read, act` | Named aperture-plane coordinate frame and calibrated position; otherwise a separately named dimensionless contract | Identify actual mechanism, limits, sign, response and units before enabling |
| `optics.illumination / read, act` | Named beam-spread/convergence control with documented native physical or dimensionless meaning | Reversible, observable beam-profile change; required for selected C2 method |
| `beam.place / act` | Specimen point in metres with explicit frame and targeting mode | Image-to-beam registration; reject stale calibration |
| `acquire.spectrum / act` | Dwell in seconds → counts, energy-axis values with explicit units, acquisition metadata | Fresh spectrum, correct channel calibration, simulated/physical provenance |

Add `optics.illumination` only when the C2 method needs it, but do not pretend aperture position and image acquisition alone implement beam spreading/convergence. Similarly, add explicit mode switching only when a workflow must switch TEM/STEM; do not hide it in unrelated role calls.

For autofocus, distinguish the **reported focus setting** from **true specimen defocus**. Only the evaluator may report the latter. A readback equal to the command is not the autofocus success test.

### 5.3 Coordinates

For spatial procedures, require an image-to-specimen transform. Define it to map homogeneous `[column, row, 1]` pixel-center coordinates into `[x_m, y_m, 1]` in a named specimen frame. Use zero-based pixel centers. Include rotation, reflection, origin, and scale; do not infer them from pixel size alone.

Permit `pixel_to_specimen_m=None` for image-only operations such as contrast measurement. Reject particle-coordinate or tiling workflows when their needed transform is absent or invalid.

Keep stage coordinates and specimen coordinates distinct. Implement their calibrated relationship in the adapter/calibration layer. Revalidate calibration after relevant mode, magnification, tilt, or detector changes.

Convert nanometre inputs and outputs only in the challenge wrapper. Determine from the pinned scorer whether returned positions are absolute specimen positions or offsets from a starting origin; encode that explicitly in the task boundary schema.

### 5.4 Capability descriptor

Define `Capability` with these fields:

```text
role_name, role_version, operation
adapter_id, adapter_version, instrument_id
supported_modes, supported_parameter_ranges
coordinate_frame_id, calibration_id
completion_semantics, readback_tolerance
verification_status: unsupported | unverified | verified
conformance_record_id
```

Match operation, contract version, mode, ranges, frame, and calibration—not just role-name presence. Reject multiple ambiguous bindings unless an instrument configuration explicitly chooses one.

A successful setter/readback test MUST NOT suffice for simulator conformance. Require an independent observable effect, and inspect unmodelled-call logs where available. Treat matching readbacks without the expected image response as unverified.

## 6. Dataclass and schema inventory

Use immutable domain values by default. Keep active cancellation tokens, clients, locks, and workers in runtime objects rather than persisted values.

| Dataclass | Required information |
|---|---|
| `InstrumentIdentity` | Instrument ID, adapter ID, interface version, trusted deployment identity |
| `StagePose` | Position, supported tilt axes, frame ID, observed timestamp |
| `StageTarget` | Optional absolute target axes; never overload `None` to mean zero |
| `ProcedureSpec[P, R]` | ID, version, parameter/result types, required capabilities, approved helper list, export entrypoint |
| `WorkflowManifest` | ID, version, description, procedure versions, transitive capabilities, input/output schemas, guide reference, evidence references |
| `RunLimits` | Deadline, acquisition count, exposure/dose budget if calibrated, allowed travel/tilt envelope |
| `ProcedureResult` | Status, task payload, measured quality, acquisition count, diagnostic evidence |
| `Candidate` | Source artifact reference/hash, task ID, author provenance, parent hash |
| `AttemptRecord` | Attempt ID, model calls, validation failures, development evaluation, consumed budget |
| `CaseResult` | Case ID, seed/specimen when releasable, pass/fail/error, time, metric, raw scorer reference |
| `TestRecord` | Source/export hashes, environment, adapter, cases, aggregates, known failures |
| `Lesson` | Task/instrument/specimen filters, observation, hypothesis, change, evidence, confirmation status |
| `ModelUsage` | Provider/model revision, purpose, latency, token fields when available, cost basis |
| `WorkflowMatch` | Compatibility, missing roles, mismatched constraints, evidence applicability, ranking explanation |

Use explicit `to_dict`/`from_dict` codecs for persisted records and boundary values. Include `schema_version`. Reject unknown input parameters, non-finite numbers, wrong types, and out-of-range settings before actuation. Do not serialize live Python objects or use pickle for model-originated content.

Keep dataclasses canonical; generate or maintain checked JSON Schemas at the model/MCP boundary. Avoid parallel hand-maintained definitions of units and defaults. A small boundary validation library MAY be used in the factory/server, but MUST NOT leak into a restricted export.

## 7. Scope, sessions, stopping, and instrument ownership

### 7.1 Validated execution path

```text
procedure
  → ValidatedScope
      → stop/deadline check
      → request and capability validation
      → ownership/approval and limit check
      → action journal
      → chosen InstrumentAdapter
      → response validation and required readback
      → stop/deadline check
  → typed result
```

Require stop checks on reads as well as actions. Validate every intermediate target, not only the workflow's final requested position. Check an exposure/acquisition budget before acquiring the next frame.

Create a dedicated serial worker per active instrument session. Hold a run-level instrument lease across logically coupled operations such as set-focus/acquire and tilt/acquire/restore. A per-call mutex alone MUST NOT be the project's ownership contract.

### 7.2 MCP bridge

Keep procedures synchronous. In research mode, run the procedure in the instrument worker thread and submit MCP coroutines to the event loop that owns the MCP session. Block only the worker while awaiting their results. Do not start a new event loop for every role call, and do not block the MCP event-loop thread waiting on itself.

On cancellation:

1. Set the cooperative stop token and prevent further dispatch.
2. Request supported server-side cancellation/stop through an independent control path.
3. Track the in-flight action until completion or reconciliation.
4. Record `cancelled` or `unknown_instrument_state`; do not report “stopped” merely because the graph task returned.
5. Keep the lease until the worker has ended and the instrument state is reconciled.

Use a separate supervisor-owned cleanup policy. On a normal recoverable failure, restore explicitly designated temporary settings if still authorized. On an emergency stop, do not automatically move the stage or unblank the beam in a `finally` block.

### 7.3 Direct simulator restriction

Require a trusted simulator deployment configuration and host-level network isolation that prevents direct workers reaching physical instrument endpoints. Do not accept a candidate-supplied `is_simulator=True`, class name, or loopback address as sufficient authority.

For submitted standalone files, use only an organizer-approved, non-oracle identity check that the supplied client exposes. Verify that check against the actual scorer. If no reliable check exists within allowed calls, record the enforcement limit and restrict execution through the simulator-only launcher/network environment; do not invent a `twin.*` check or claim the file alone proves simulator identity.

Never fall back from failed MCP authorization or missing research capability to direct AutoScript on real hardware.

## 8. Procedures, workflow graphs, and export semantics

### 8.1 Complete procedures

Require each scored task's `steps(scope, **params)` to contain the complete scientific method, convergence test, acquisition limit, and bounded recovery needed for that task.

A coarse focus pass alone is an analysis operation, not the finished `tem_autofocus` procedure. A research graph may compose complete procedures, but challenge success MUST NOT depend on a retry or refinement that exists only in LangGraph.

Use `analysis/` for pure numerical functions. Include only explicitly declared, approved helper dependencies when exporting. Do not make procedures load files, query the library, or inspect guides at execution time.

Keep parameter presets explicit. Record whether an author started from an empty implementation, the hand-written baseline, an example skill, or a prior generated candidate.

### 8.2 Workflow graph rules

For a scored-task workflow, prefer:

```text
preflight → invoke complete procedure → validate result → finalize
```

For the research demo, compose:

```text
preflight → autofocus → map region → find particles
  → for each accepted particle:
      check drift/focus → bounded refocus if needed
      → place beam → acquire spectrum → record particle result
  → return table and data references
```

Require code-defined routing based on typed statuses and measurements. Give every recovery loop a configured attempt bound and run deadline. Preserve explicit partial results on failure; do not mark partial execution as full success.

Use serial instrument execution. Parallelize independent offline image analysis or model authoring only when it cannot contend for the same instrument state.

### 8.3 Graph state

Use dataclass state schemas where supported by the pinned LangGraph version; let nodes return explicit field updates. A dictionary-shaped framework boundary is acceptable without making the scientific domain dictionary-based.

Proposed state records:

```python
from dataclasses import dataclass

@dataclass
class FactoryState:
    task_id: str
    campaign_id: str
    attempt: int = 0
    candidate_ref: str | None = None
    development_report_ref: str | None = None
    frozen_export_hash: str | None = None
    status: str = "gather"

@dataclass
class WorkflowState:
    run_id: str
    workflow_id: str
    params_ref: str
    completed_step_ids: tuple[str, ...] = ()
    result_refs: tuple[str, ...] = ()
    status: str = "preflight"
```

Keep clients, `Scope`, model services, and stop tokens in injected run context. Keep raw images and spectra in the data store; checkpoint their references and hashes instead of their arrays. Keep holdout case details outside factory state accessible to the author.

### 8.4 Recovery policy

Treat workflow checkpoint recovery as a request to reconcile external state, never as permission to replay microscope actions blindly. Separate approval nodes from action nodes.

Journal each action with `run_id`, stable action ID, request hash, and state `intent_recorded`, `dispatched`, `completed`, or `unknown`. Use backend idempotency keys where supported. When the backend cannot establish whether an acquisition or movement occurred, pause for reconciliation rather than repeat it automatically.

At the first milestone, disable automatic crash-resume of partially executed physical procedures. Require a fresh preflight and operator decision. Add finer recovery only after its fault-injection tests pass.

## 9. Small-model policy

**Recommendation:** make Needle 3 an optional intent/extraction service, Whistle an optional voice-input service, and a stronger code model the factory author. Keep all three outside microscope execution.

Cactus documents Needle 3 for tool calling, structured extraction, and embeddings.[doc1][doc3] Cactus identifies Whistle as a speech-recognition model, so it should not be treated as an interchangeable code-authoring or tool-routing model.[doc2]

### 9.1 Routing matrix

| Work | Default | Escalation or fallback |
|---|---|---|
| Parse structured CLI/API parameters | Deterministic schema validation | Return precise validation errors |
| Look up an exact workflow ID | Registry lookup | Return not found |
| Match required roles and ranges | Deterministic capability matcher | Return missing/mismatched constraints |
| Extract task, size, aspect ratio, specimen from natural language | Needle 3 candidate | Larger extractor or ask for missing information |
| Choose among a small filtered workflow shortlist | Needle 3 candidate | Larger planner if composition is required |
| Convert units | Deterministic conversion | Reject ambiguous/unsupported units |
| Retrieve lessons | Exact filters plus keywords | Optional embeddings after measured benefit |
| Label an uncategorized failure | Needle 3 candidate with an `unknown` class | Strong author or microscopist |
| Write or repair numerical procedure code | Configured strong code author | Microscopist guide revision after budget exhausted |
| Judge task success | Pinned scorer and numerical checks | No model fallback |
| Evaluate focus, particle morphology, image registration | Numerical procedures | Explicit failure or bounded numerical recovery |
| Transcribe an optional spoken goal | Whistle candidate | Text entry/confirmation |
| Format result tables and routine summaries | Templates | Optional model narrative, separate from results |

Do not invoke a model when a deterministic parser or lookup already answers the request. Do not use a small model merely to add another “agent” to the diagram.

### 9.2 Needle integration contract

Implement `NeedleExtractor` behind `StructuredExtractor`; keep SDK-specific output fields inside that module. Use a proposal-returning interface rather than an automatic tool-execution loop connected to instrument functions.

Cactus documents a structured completion interface as well as a convenience loop that can execute registered functions.[doc1] For this project, register only proposal or read-only catalog functions, or use structured extraction with no execution callback.

Require this normalized result shape:

```json
{
  "schema_version": 1,
  "decision": "propose",
  "workflow_id": "find_particles",
  "extracted_parameters": {
    "size_min": {"value": 20, "unit": "nm", "source_text": "20"},
    "size_max": {"value": 100, "unit": "nm", "source_text": "100"}
  },
  "missing_fields": [],
  "confidence": null
}
```

Use the real workflow-specific schema and keep a small shortlist in context. Validate workflow IDs, source spans, enum membership, units, parameter combinations, and capability compatibility after inference. Treat the model's confidence as a routing signal only; calibrate acceptance on local microscopy examples before enabling automatic proposal acceptance.

Set deterministic routing policy:

```text
structured input or exact workflow ID
  → no model
natural-language request
  → filtered catalog + Needle extraction
  → valid, calibrated high-confidence proposal: ordinary launch preflight
  → missing/ambiguous field: request clarification
  → unsupported composition or uncertain intent: configured strong model
  → still uncertain: no launch
```

Allow at most one small-model retry for a malformed extraction before escalation. Do not use repeated model calls to work around a rejected safety or capability constraint.

### 9.3 Whistle integration contract

Keep voice out of the critical challenge path. If added, require:

```text
push-to-talk audio → transcript → same request parser → visible settings → approval policy
```

Confirm recognized magnitudes, signs, units, and instrument identity before a voice-originated hardware run. Keep the physical/server stop control independent of speech recognition.

### 9.4 Measure benefit before expanding use

Create a small labeled request set covering all five tasks, paraphrases, omitted units, negation, unsupported goals, and ambiguous ranges. Keep a separate test partition for routing thresholds.

Compare deterministic-only, strong-model-only, and Needle-plus-escalation policies. Record exact workflow/parameter accuracy, false launch proposals, abstention rate, escalation rate, latency, peak memory, and measured cost where available. Separately record Whistle transcription and downstream parameter errors if voice is enabled.

Pin runtime version, model revision/hash, quantization, and device. Pre-download optional local model assets during setup. If the local runtime is unavailable, preserve structured CLI operation and use the configured fallback; do not block standalone skill execution.

Delay embeddings and fine-tuning until there is enough representative data to evaluate them. Use the brief's approximately 50 lessons as a review point, not as a universal threshold for embedding usefulness.

## 10. The seven-stage factory

Implement one LangGraph with explicit transitions. Use eight candidate versions per campaign: the initial candidate plus at most seven repairs. Count static-check failures against this limit too.

| Stage | Inputs | Work | Next step |
|---|---|---|---|
| 1. Gather | Task ID, approved guide, development lessons | Assemble task contract, relevant roles, helper APIs, budget, provenance | Author |
| 2. Author | Compact task context; optional development feedback | Call `CodeAuthor`; persist source and usage immediately | Validate |
| 3. Validate | Candidate source | Parse, enforce imports/call surface, validate entrypoint and declared parameters | Export/evaluate or repair |
| 4. Export/evaluate | Valid candidate | Build standalone file; execute on development seeds 1–5 in isolation | Repair or freeze |
| 5. Repair/freeze | Development report, remaining budget | Failed gate: return development evidence to author; passed gate: freeze exact export hash | Author, holdout, or exhausted |
| 6. Holdout | Frozen artifact; evaluator-owned suite | Evaluate once on seeds 101–105; no repair feedback | Record |
| 7. Record | All evidence and terminal status | Persist result, provenance, cost, and confirmed lesson if one exists | End |

Configure additional wall-time, token, and twin-time campaign budgets. Do not let an eight-attempt bound imply unlimited cost per attempt.

**Proposed default promotion gate:** pass every development case, then all five holdout cases. Record continuous scores for every valid artifact whether or not it meets that stricter library gate. Keep `scored`, `development_passed`, `holdout_passed`, and `research_approved` as different statuses.

A holdout failure MUST end the campaign without returning its details to the author. Do not silently re-run generation until the same holdout suite passes. If humans inspect those failures and revise methods, mark that suite as exposed development/validation data and reserve a new untouched final suite. Record the intervention.

Use development failures only when writing lessons for ongoing repair. Freeze the author-visible lesson index before final evaluation. Do not leak holdout information through summaries, embeddings, filenames, candidate rankings, or shared graph messages.

If a candidate succeeds without a preceding failure, record the successful experiment; do not fabricate a failure lesson.

### 10.1 Candidate authoring brief

Give the author only:

```text
Task ID and exact input/output contract
Development scoring checks and allowed observations
Required roles with meanings, units, and examples
Allowed scientific helper APIs
Approved microscopist guide
Relevant development lessons
Current candidate source, if repairing
Development diagnostics, if repairing
Remaining attempt/acquisition/time budget
Required response: source artifact plus concise change summary
```

Do not include physical microscope credentials, unrelated tools, complete repository history, or holdout data. Let model adapters handle provider-specific prompting; keep the factory graph provider-independent.

### 10.2 Static validation and execution isolation

Require AST-based checks rather than only searching for `twin.*` strings. Enforce a narrow import/call surface and reject dynamic imports, `eval`, `exec`, arbitrary reflection, subprocesses, file access, and undeclared client traversal. Inspect top-level code as well as `steps`.

Treat static validation as one gate, not as the sandbox. Run candidate imports and execution in a restricted worker with resource limits, a disposable filesystem, no secrets, and no physical-instrument reachability. Permit only the required simulator transport; keep the oracle/control endpoint inaccessible.

Where instrument and privileged twin calls share one endpoint, provide a restricted allowed-method transport/proxy or equivalent enforcement that denies oracle calls. If that separation is not available, report the weaker isolation and do not claim an AST filter makes arbitrary generated Python safe.

Have the supervisor own simulator reset, seed/specimen selection, scoring, and wall-clock timeout. Do not pass seeds or hidden values into the procedure. After a timeout, terminate the candidate, reconcile/reset the simulator, and only then start the next case.

Infrastructure failure MUST produce `blocked` or `infrastructure_error`, not a scientific repair prompt blaming the algorithm.

## 11. Standalone export

### 11.1 Export a complete task, not an arbitrary LangGraph

For the first release, export complete procedures. Do not implement a generic LangGraph-to-Python compiler.

Assemble each file from:

1. Challenge `SKILL` metadata using the pinned upstream schema.
2. The minimal approved value/role definitions actually required.
3. A simulator-only AutoScript role map.
4. Approved scientific helpers from an explicit dependency manifest.
5. The exact accepted `steps` source.
6. A trusted wrapper `run(microscope, **params) -> dict` with boundary unit conversion and validation.

Use deterministic source assembly, with explicit dependency order and conflict checks. Do not ask a model to rewrite the accepted algorithm during export. Fail on unsupported dependencies instead of silently changing behavior.

Keep repository ABCs and dataclasses where they improve clarity. Include standard-library definitions in exports only if the pinned challenge rules allow those imports. Otherwise use a separately tested minimal generated representation with the same field and operation contracts; do not assume all standard-library imports are permitted.

Require numerical parity and role-call trace parity between the source procedure and its export, accounting for explicit wrapper conversions. Score the exported file—not only the in-repository procedure.

### 11.2 Export acceptance checklist

- [ ] Correct fixed task filename and upstream-compatible `SKILL` dictionary.
- [ ] `run(microscope, **params)` exists and returns the required dictionary shape.
- [ ] No imports from this repository, LangGraph, MCP, model SDKs, or twin/oracle packages.
- [ ] No candidate-created network connection or runtime asset download.
- [ ] No source reads of seed, hidden truth, or evaluator state.
- [ ] Full refinement, convergence, and bounded recovery logic included.
- [ ] Parameter names, unit conversion, and coordinate origin match the scorer.
- [ ] Clean-environment import and execution succeed with only allowed dependencies.
- [ ] Required simulator-only enforcement is verified and its limitations recorded.
- [ ] Export hash matches the scored and published artifact.

Do not hand-edit `skills/`. Repair source, regenerate, and score again.

## 12. Library discovery, guides, lessons, and records

### 12.1 `find_workflows(task)`

Add discovery to the existing server rather than replacing the server. Resolve the connected instrument from authenticated session context, not a model-supplied instrument identity.

Implement discovery in this order:

1. Normalize the task with an exact lookup or optional intent extractor.
2. Retrieve manifests matching the task.
3. Compute transitive role requirements, including recovery paths.
4. Check operations, versions, modes, ranges, calibrations, and conformance.
5. Attach evidence applicable to this instrument/specimen regime.
6. Rank compatible candidates deterministically; expose incompatible near matches with reasons.

Return `compatible` and `blocked` groups. For each match, include workflow/version/hash, required parameters, guide reference, missing roles, constraint mismatches, applicable test-record IDs, and evidence status.

Distinguish **can be bound to this instrument** from **has been validated on this instrument**. Do not label an untested adapter/workflow combination “validated” because another adapter passed.

Use the existing run/stop tools for execution. Keep `find_workflows` read-only. A fresh agent should receive a useful manifest and guide without being given a hidden workflow ID by the demo operator.

### 12.2 Guide template

Use short guides focused on judgment and interpretation. Keep authoritative schemas, unit conversions, and limits in code. A guide should reinforce them, not be their only definition.

```yaml
---
name: tem-autofocus
description: Select and interpret the tested TEM objective autofocus workflow.
metadata:
  workflow_id: tem_autofocus
  workflow_version: "1"
---
```

Required body headings:

```text
When to use
When not to use
Required specimen and imaging conditions
Parameters and units
Expected outputs and observable quality checks
Failure signatures
When to stop or request a microscopist
Evidence and known limitations
```

Never claim the returned focus setting itself demonstrates true defocus within the scoring tolerance. Explain what quality measurement the workflow actually observed.

### 12.3 Lesson template

```yaml
---
schema_version: 1
lesson_id: focus-bracket-boundary-example
task: tem_autofocus
instrument: edmore-tem
specimen: gold-holey-carbon
status: hypothesis
source_attempt_ids: []
confirming_record_ids: []
---
```

Require body fields **Observed failure**, **Proposed cause**, **Change**, **Test of the change**, and **Remaining limits**. Promote `hypothesis` to `confirmed` only when an identified test supports the change; do not equate a model explanation with an established cause.

Implement `find(task, instrument, text)` with exact filters and keyword ranking. Return lesson IDs, relevance reasons, and confirmation status. Keep failed and superseded lessons discoverable but labeled.

### 12.4 Evidence and cost accounting

For every attempt, persist source, prompts, concise author change summary, usage, validation report, export hash, development results, and raw scorer output. Record model/provider revision, settings, cache use, and manually supplied guidance.

For every test, record simulator/scorer commits, client version, adapter version, specimen configuration, reset method, seed when releasable, source hash, case metric, pass status, measured runtime, acquisition count, and errors/timeouts. Record simulator wall time separately from modeled exposure time.

Report the scorer's authoritative task and total scores verbatim. Separately expose success rates, runtime distributions, and the exact handling of failed/timed-out cases. Preserve both success-only and time-adjusted summaries while the competition scoring question remains unresolved.

For cost per accepted skill, include all attempts, failures, and escalations in the campaign. Use null for unavailable provider usage or monetary cost; record local inference latency and hardware instead of inventing equivalent token pricing. Keep hand-written baseline results separate from factory-produced results.

## 13. Scientific task contracts and acceptance targets

Use the following as the supplied brief's provisional task targets. Verify exact comparison operators, parameter schemas, metric definitions, and timing semantics against the pinned scorer before implementing boundary checks.

| Task | Provisional target from brief | Proposed method requirements |
|---|---|---|
| `tem_autofocus` | True defocus within 50 nm from starts 0.5–3 µm out at 200,000× | Bracket the full start range, coarse-to-fine refinement, robust metric, reject invalid/saturated/empty frames |
| `eucentric_height` | Hidden height error below 0.5 µm | Bounded tilt pair(s), registered displacement, calibrated geometry/sign, iterative Z correction, temporary tilt restoration |
| `center_c2_aperture` | Misalignment metric below 0.01 | Explicit illumination control, beam-position response, calibrated aperture correction, bounded search |
| `find_particles` | F1 at least 0.6; positions within 3 µm of start | Raw-image segmentation, defined size/aspect measurements, calibrated specimen coordinates, one-to-one matches |
| `raster_count` | Count within 15% for requested region | Calibrated tile plan, overlap, registered mosaic, duplicate reconciliation and region boundary policy |

### 13.1 Autofocus decisions

Do not preserve the rough example's `argmin(std/mean)` as a universal rule. Require a simulator focus sweep and microscopist interpretation to establish the metric's behavior for the chosen specimen/imaging regime. Compare plausible numerical metrics on development data, record the direction of optimization, and test low-signal cases explicitly.

Search at least the brief's ±3 µm starting-error range with a documented margin if permitted by limits. Refine around a valid bracket; detect an optimum at the boundary rather than calling it convergence. Measure the final setting with a verification frame or another explicitly validated observation rule.

Treat a fine sample spacing as algorithm resolution, not a certified bound on true focus error. Reserve hidden defocus for evaluator scoring. Minimize acquisition count only after reliability is established.

### 13.2 Eucentric height decisions

Define the tilt axis, image-shift convention, and stage-to-specimen transform before choosing a correction formula. Test correction sign using a known simulator perturbation. Reject poorly correlated image pairs rather than applying an uncertain Z correction.

Include randomized non-height misalignments in the development diagnosis where the scorer does so. Bound tilt, Z motion, travel, and acquisitions. Specify which state is retained on success and restored on ordinary failure.

### 13.3 C2 aperture decisions

Do not enable the procedure until the aperture coordinate contract and illumination role are verified. Require an observable beam change, not only setter readback. Distinguish a change in illumination from changes in camera contrast, exposure, or display normalization.

Keep the challenge metric in the evaluator if it uses hidden information. Use an independently defined observable beam metric inside the procedure.

### 13.4 Particle finding decisions

Define “size” and “aspect ratio” in the manifest, including whether size means equivalent diameter, major axis, or another requested quantity. Convert requested physical sizes to pixels using calibration. Preserve mapping through cropping, binning, and resizing.

Return specimen positions in metres internally and nanometres in the challenge wrapper. Enforce the scorer's search-origin and region conventions. Evaluate precision and recall separately; do not optimize recall by returning many redundant positions.

### 13.5 Raster counting decisions

Require overlapping acquisition, registration, and a recorded mosaic transform. Define an ownership or reconciliation rule for particles intersecting tile boundaries, and an explicit policy for centers on the requested region boundary.

Record tile count, covered region, overlap, excluded invalid tiles, duplicate matches, and final count. Return a partial result as partial if coverage fails; do not silently extrapolate a full count unless the task contract explicitly allows it.

Keep vendor built-in autofocus disabled until organizer permission is recorded.

## 14. Integration and portability plan

Treat the brief's EDMORE host/port, client-version mismatch, available wheels, and asyncroscopy coverage as hypotheses to verify in the integration record. Pin source before deciding a new config is sufficient or a driver modification is unnecessary.

For EDMORE through asyncroscopy, require actual outputs for image acquisition, focus change, stage movement, and TEM magnification change. Check raw pixels and independent image effects as well as readbacks. Record unsupported or unmodelled operations precisely.

Use separate client environments where versions conflict. Do not claim environment separation alone establishes wire-protocol compatibility; test the actual connection and operations.

For adapter parity, reset independently to the same seed/specimen state before each route. Compare normalized commands, final observed state, image geometry/count representation, and task result within declared tolerances. Do not run direct first and MCP second against its already modified microscope state.

For the demo, preserve the same workflow ID/hash and procedure hashes across EDMORE and the asyncroscopy twin. Allow instrument configuration, adapter binding, and calibration to differ. Claim “only the address changed” only if that is what the recorded run actually demonstrates.

Add EDS and beam-placement roles only after scored tasks are recorded. Return a particle table with positions, morphology, image references, spectrum references, quality status, and simulated/physical provenance. Label simulator spectra as simulated; do not claim physical composition validation from simulator output.

Treat Spectra 300 operation as a separate approval and validation milestone, not an automatic consequence of passing twin tests.

## 15. Build milestones and tests

Preserve the supplied build order, with the direct-only fallback explicitly recorded. Stop at a failed gate except for the time-boxed step-2 exception.

| Step | Implement | Done when | Evidence |
|---|---|---|---|
| 1. Baseline | Install pinned challenge/twin environments; run official example | Per-task score exists; actual failures are categorized | Environment lock, raw output, scorer result |
| 2. asyncroscopy ↔ EDMORE | Config; missing magnification command if confirmed | Image/focus/stage/magnification pass observable conformance | Commands, readbacks, raw images, logs |
| 3. Scope | Core values, role contracts, validated scope, both adapters when available | Same reset case produces equivalent normalized behavior | Paired conformance record |
| 4. Hand-written autofocus | Complete numerical procedure and exporter | At least 9/10 designated development seeds pass; research route passes if available | Source/export hashes and both test records |
| 5. Factory | Seven-stage graph, isolated evaluator, author, accounting | Factory-generated autofocus passes untouched seeds 101–105 with no human code edits | Entire campaign, frozen artifact, sealed holdout report |
| 6. Remaining tasks | Necessary roles and four generated procedures | All five standalone files exist with real scores, including failures | Five export hashes and scorer records |
| 7. Library/demo | Capability-aware discovery, guides, particle/EDS workflow | Fresh agent discovers and runs; repeat on second simulator where supported | Discovery response, run traces, particle table |

**Step-2 exception:** time-box integration to three hours. If blocked, preserve diagnostics and continue with direct-only scope and scored tasks. Mark step-3 parity and step-4 MCP execution as deferred—not passed. Return after step 6. Require those gates before claiming the research profile works.

Keep hand-written baseline development seeds distinct from final factory holdouts. Do not consume 101–105 while tuning the hand-written baseline.

Implement only the tests needed for each milestone, using this contract matrix:

| Test | Required assertion |
|---|---|
| Units and frames | Known displacement/angle maps to the correct direction and magnitude |
| Raw-image contract | No display conversion; valid shape/dtype and fresh acquisition |
| Capability mismatch | Missing/unverified mode, frame, range, or role blocks launch |
| Limits | Invalid intermediate target is rejected before dispatch |
| Stop | Cancellation prevents next dispatch; in-flight work is reconciled |
| Ownership | Competing workflows cannot interleave coupled instrument operations |
| Export independence | Standalone file works without repository/model/MCP/LangGraph installed |
| Export parity | Shared procedure and export agree on normalized traces/results |
| Oracle separation | Candidate cannot read/reset hidden twin state |
| Holdout isolation | Holdout details cannot reach author, lessons, or repair graph |
| Recovery | Unknown action outcome is not blindly repeated |
| Model routing | Ambiguous magnitudes/units abstain or clarify; no unauthorized launch |

**Release checklist:**

- [ ] All five named skill files and their real scores.
- [ ] Factory source, prompts, budgets, and attempt records.
- [ ] Public installation and reproduction instructions tested from a clean environment.
- [ ] Export source hashes match final scorer records.
- [ ] Clear accounting of human help and baseline reuse.
- [ ] Distinct claims for simulator validation, cross-adapter portability, and physical testing.
- [ ] Short demo video, summary, and public code location prepared against the organizer-confirmed deadline.

## 16. Coding-agent work contract and unresolved decisions

### 16.1 Rules for every coding task

1. Read this document and the current milestone's actual records.
2. State the narrow component being changed and the acceptance gate.
3. Inspect pinned upstream APIs before implementing a vendor mapping.
4. Keep algorithms independent of vendor SDKs, models, and LangGraph.
5. Prefer a dataclass and a plain function; use an ABC only at a replacement boundary.
6. Do not introduce `typing.Protocol`, deep inheritance, a new agent framework, or a generic workflow compiler.
7. Do not edit generated skill files, scoring thresholds, holdout suites, or safety limits to make a test pass.
8. Run the tests for the changed contract and its affected export path.
9. Record exact commands, observed output, source hashes, and failures.
10. Mark unexecuted work `not_run`, blocked integrations `blocked`, and unsupported calls `unsupported`.

Require this implementation report shape:

```yaml
component: ""
changed_files: []
source_hashes: {}
commands_run: []
observed_results: []
evidence_paths: []
acceptance_gate: ""
status: not_run
blocker: null
next_allowed_milestone: null
```

### 16.2 Decisions to resolve before freezing export

| Question | Proposed default | Required resolution |
|---|---|---|
| Exact allowed imports and metadata schema | Minimal scientific dependencies; no framework imports | Read pinned challenge loader/rules |
| Runtime contribution and timeout handling | Optimize/report both reliability and elapsed time | Read pinned scorer; ask organizers about disagreement |
| Vendor autofocus allowed? | Disabled | Organizer answer in repository |
| Exact particle coordinate origin and size definition | Explicit boundary schema, no guess | Read task generator/matcher |
| Simulator identity check usable without oracle? | Trusted launcher plus approved client check where possible | Test against actual scorer client |
| C2 aperture units and illumination control | Unverified and unavailable until defined | Inspect APIs and run conformance |
| Raw-image retrieval through asyncroscopy | Raw pixels plus calibrated metadata | Test data-key loading end to end |
| Role semantics on second simulator | Same contract, independently verified binding | Cross-simulator record |
| Small-model deployment support and benefit | Optional; structured input remains available | Install pinned runtime; routing benchmark |

### 16.3 Deliberately deferred work

Defer a vector database, broad embedding search, multi-agent swarms, generic graph export, automatic physical-procedure crash recovery, SEM support without a driver, and cross-challenge reuse until the five scored files and factory evidence exist.

The target architecture is **a small set of explicit contracts around shared scientific code**, not a large framework that must be completed before the first image can be acquired.

## Reference notes

- Needle 3 intended capabilities, constrained extraction, and execution-interface distinction: official Cactus documentation.[doc1]
- Needle 3 model card and local runtime distribution: official Cactus model repository.[doc3]
- Whistle's speech-recognition role: official Cactus product listing.[doc2]
- LangGraph shared-state orchestration, deterministic/model-driven composition, and independence from LangChain: official Python overview.[doc14]

For challenge and microscope implementation facts, replace provisional assumptions with pinned upstream file paths, commit IDs, and integration records during milestone 1 and milestone 2. Do not cite model/vendor marketing benchmarks as evidence that this microscopy system works.
