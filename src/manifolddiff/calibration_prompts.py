"""Plain-text multi-domain calibration prompts and loader for CausalLM geometry extraction."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pathlib import Path

_BLANK_LINE_SPLIT_RE = re.compile(r"\r?\n\s*\r?\n+")

DEFAULT_CALIBRATION_PROMPTS: tuple[str, ...] = (
    # --- Math (8 prompts) ---
    (
        "Consider a smooth convex function defined over a compact subset of Euclidean space "
        "whose Hessian eigenvalues are bounded between two strictly positive constants mu and L. "
        "Starting from an arbitrary interior point, gradient descent with fixed step size equal "
        "to the reciprocal of L reduces the objective gap geometrically at every iteration. "
        "Explain how the condition number L divided by mu governs the worst-case contraction "
        "factor along flat versus steep eigendirections, why momentum terms inspired by damped "
        "harmonic oscillators accelerate convergence toward the square root of the condition "
        "number, and how diagonal preconditioning reshapes the local Riemannian metric so that "
        "level sets become nearly spherical before taking each update step across ill-conditioned "
        "quadratic valleys in high dimension."
    ),
    (
        "Suppose a fair six-sided die is rolled repeatedly until three consecutive outcomes "
        "display strictly increasing face values, such as one followed by three and then five. "
        "Formulate a finite-state Markov chain whose states summarize only the length of the "
        "current strictly increasing suffix together with the most recent face value observed. "
        "Derive the system of linear equations that determines the expected number of rolls "
        "starting from every transient state, noting why outcomes equal to six can never start "
        "a strictly increasing triple unless reset immediately. Discuss how absorbing state "
        "matrix inversion compares with solving the recurrence backward by value, and verify "
        "whether the variance of the stopping time remains finite under repeated independent "
        "trials."
    ),
    (
        "Let A be a real symmetric positive definite matrix of size n by n whose entries decay "
        "rapidly away from the main diagonal. Compare the Cholesky factorization of A with its "
        "orthogonal eigendecomposition when solving repeated linear systems with different "
        "right-hand sides. Show why the Cholesky factor exists uniquely with strictly positive "
        "diagonal entries, how forward and backward triangular substitution reduce solver cost "
        "to quadratic time once factored, and why the logarithm of the determinant can be "
        "accumulated safely by summing the logarithms of diagonal entries instead of multiplying "
        "values that risk overflow or underflow. Conclude by examining how adding a small "
        "positive multiple of the identity improves stability when the smallest eigenvalue nears "
        "machine epsilon."
    ),
    (
        "Analyze the behavior of a second-order linear ordinary differential equation with "
        "constant damping coefficient gamma and natural frequency omega driven by a bounded "
        "periodic forcing function. Classify the homogeneous solution across underdamped, "
        "critically damped, and overdamped regimes according to the discriminant of the "
        "characteristic quadratic polynomial. Derive the steady-state amplitude and phase lag "
        "of the particular solution as functions of the driving frequency, highlighting the "
        "resonance peak when damping is small and the driving frequency approaches omega. "
        "Explain how Laplace transforms convert the initial-value problem into rational "
        "algebraic fractions whose poles determine both transient decay rates and long-term "
        "oscillatory energy transfer between the external driver and the conservative restoring "
        "force."
    ),
    (
        "In elementary number theory, the Chinese Remainder Theorem guarantees a unique residue "
        "class modulo the product of pairwise coprime positive integers when individual "
        "congruences are specified. Construct the solution explicitly using modular "
        "multiplicative inverses computed via the extended Euclidean algorithm, and prove both "
        "existence and uniqueness modulo the total product. Extend the discussion to cases "
        "where the moduli share nontrivial common factors, stating the exact compatibility "
        "condition involving the greatest common divisor of each pair of moduli. Finally, "
        "explain how residue number systems allow large integer multiplications and additions "
        "to execute independently across narrow channels without carry propagation until final "
        "reconstruction into standard positional binary representation."
    ),
    (
        "Consider a continuous random variable supported on the entire real line that maximizes "
        "differential entropy subject to fixed mean and finite variance constraints. Use the "
        "calculus of variations with Lagrange multipliers to demonstrate that the unique "
        "maximizing density is the Gaussian distribution matching the specified first and "
        "second moments. Next, show that for any other density sharing the same mean and "
        "variance, the Kullback-Leibler divergence from that density to the matching Gaussian "
        "equals the exact difference in differential entropy between them. Reflect on why "
        "nonnegativity of KL divergence yields an immediate global optimality proof without "
        "needing second-variation sufficiency checks, and note how similar exponential-family "
        "arguments govern constrained distributions on bounded intervals."
    ),
    (
        "Examine the combinatorial problem of counting lattice paths from the origin to a "
        "diagonal target (n, n) using only unit rightward and upward steps while never crossing "
        "above the main diagonal y equals x. Present the reflection principle argument that "
        "establishes a bijection between invalid paths touching the shifted line y equals x "
        "plus one and all unrestricted paths reaching (n minus 1, n plus 1). Deduce the closed "
        "form for the nth Catalan number in terms of central binomial coefficients divided by "
        "n plus one, then connect this exact sequence to balanced parenthesis expressions, "
        "full binary trees with n internal nodes, and triangulations of convex polygons having "
        "n plus two sides in planar geometry."
    ),
    (
        "Describe how the singular value decomposition factors an arbitrary rectangular real "
        "matrix M into two orthogonal matrices flanking a diagonal matrix of nonnegative "
        "singular values arranged in descending order. State the Eckart-Young-Mirsky theorem "
        "explaining why truncating the sum of rank-one outer products to the top k singular "
        "triples produces the optimal rank-k approximation under both the Frobenius norm and "
        "the spectral operator norm. Distinguish clearly between the column space, row space, "
        "null space, and left null space partitions induced by the decomposition, and illustrate "
        "how the Moore-Penrose pseudoinverse replaces nonzero singular values with their "
        "reciprocals while discarding directions dominated by measurement noise during "
        "least-squares regression on underdetermined systems."
    ),
    # --- Code (8 prompts) ---
    (
        "Write a clear architectural explanation of how to design a thread-safe LRU cache in "
        "Python or systems languages using a hash map paired with an intrusive doubly linked "
        "list. Trace the exact pointer updates required on cache hit, insertion of a new key, "
        "and eviction of the least recently used entry when capacity is exceeded, ensuring every "
        "operation executes in strict amortized constant time without scanning the backing "
        "table. Discuss lock granularity tradeoffs between a single coarse mutex, striped "
        "locking across independent shards, and read-through single-flight coalescing to avoid "
        "thundering herds when cold keys expire simultaneously. Include how sentinel head and "
        "tail nodes eliminate boundary branch errors during deletion and insertion under heavy "
        "concurrent workload churn."
    ),
    (
        "Explain how Rust enforces memory safety and data-race freedom at compile time through "
        "ownership, move semantics, and borrow checking without relying on a tracing garbage "
        "collector. Contrast shared immutable references against exclusive mutable references "
        "and show why aliasing combined with mutation creates iterator invalidation or use-after-"
        "free bugs in unmanaged languages. Walk through how lifetime annotations allow functions "
        "returning borrowed slices to express input-to-output dependency graphs for the "
        "compiler without generating extra runtime instructions. Finally, clarify when interior "
        "mutability wrappers such as RefCell or Mutex defer aliasing checks from compile time "
        "to runtime, and explain how Send and Sync marker traits govern safe data sharing "
        "across operating system worker threads."
    ),
    (
        "Compare B-tree indexes against hash indexes and log-structured merge trees inside "
        "modern relational and embedded storage engines. Detail why B-trees support equality "
        "lookups, ordered range scans, prefix matching, and low worst-case read amplification "
        "using balanced high-fanout disk pages, while hash indexes excel only at exact-match "
        "point queries. Analyze how LSM-trees transform random writes into sequential memtable "
        "flushes and sorted string tables, shifting cost onto background compaction and Bloom "
        "filter checks for absent keys. Conclude with practical criteria for choosing composite "
        "column ordering in multi-column B-tree indexes, explaining why placing high-selectivity "
        "equality predicates before range columns minimizes scanned leaf pages during analytical "
        "and transactional query execution."
    ),
    (
        "Walk through the Raft consensus protocol as implemented in replicated state machines "
        "that must remain consistent despite crash failures and temporary network partitions. "
        "Describe the roles of follower, candidate, and leader nodes alongside monotonically "
        "increasing term numbers that detect stale messages immediately. Explain how randomized "
        "election timeouts prevent repeated split votes, why log matching invariants require "
        "checking both previous index and previous term during AppendEntries calls, and when "
        "a leader is permitted to advance the commit index only for entries written during its "
        "current term. Address log compaction through snapshotting and clarify why linearizable "
        "client reads still require a quorum heartbeat round-trip or safe lease mechanism to "
        "prevent stale responses from partitioned former leaders."
    ),
    (
        "Analyze how memory alignment, struct padding, and CPU cache line boundaries influence "
        "throughput in tight numeric loops written in C or C++. Explain why ordering struct "
        "fields from largest natural alignment down to smallest reduces wasted padding bytes "
        "and packs more useful records inside each 64-byte cache line. Contrast array-of-structs "
        "layouts with struct-of-arrays layouts when SIMD instructions stream contiguous float "
        "vectors through registers for reduction or transformation kernels. Finally, examine "
        "false sharing in multithreaded programs where independent threads repeatedly update "
        "unrelated counters residing on the same cache line, causing coherence traffic to stall "
        "every core until per-thread counters are padded to distinct cache line boundaries."
    ),
    (
        "Explain how structural typing, discriminated unions, and exhaustive pattern matching "
        "in TypeScript reduce invalid runtime states when modeling asynchronous frontend API "
        "workflows. Show how replacing parallel boolean flags such as isLoading, isError, and "
        "hasData with a tagged union state type makes impossible combinations unrepresentable "
        "at compile time. Walk through narrowing guards using literal tag fields and helper "
        "type predicates, including a never-typed default branch that turns unhandled new "
        "variants into immediate compiler diagnostics. Conclude by describing why external JSON "
        "payloads still require runtime schema validation at network boundaries before trusting "
        "static TypeScript interfaces, keeping compile-time ergonomics aligned with actual wire "
        "data invariants during version rollouts."
    ),
    (
        "Describe the memory hierarchy and tiling strategy used to write a high-arithmetic-"
        "intensity matrix multiplication kernel on modern GPUs using CUDA or Triton. Trace how "
        "global memory loads feed thread-block shared memory tiles while keeping accesses "
        "coalesced across adjacent threads inside each warp to avoid wasted memory transactions. "
        "Explain how bank conflicts occur in shared memory when multiple threads address words "
        "mapped to the same module bank, and how modest row padding removes those stalls. "
        "Contrast accumulator precision inside registers with reduced-precision input tiles on "
        "tensor cores, then note why double buffering overlaps asynchronous tile prefetches "
        "with ongoing multiply-accumulate compute to keep execution pipelines fully saturated "
        "without exceeding register limits."
    ),
    (
        "Outline the core phases of a modern optimizing compiler transforming source code into "
        "efficient native machine instructions via static single assignment intermediate "
        "representation. Explain how converting mutable local variables into versioned values "
        "with phi nodes at control-flow merge points simplifies def-use chain tracking for "
        "dead code elimination, constant propagation, and global value numbering. Follow that "
        "with loop-invariant code motion and strength reduction over induction variables, then "
        "describe how register allocation models live-range interference as a graph coloring "
        "problem that spills excess values to stack frames based on estimated loop depth. "
        "End with instruction scheduling heuristics balancing latency hiding, branch behavior, "
        "and cache footprint across superscalar out-of-order CPU backends."
    ),
    # --- Factual recall (8 prompts) ---
    (
        "Summarize the scientific and engineering milestones that enabled the transition from "
        "vacuum-tube computers to modern complementary metal-oxide-semiconductor integrated "
        "circuits during the second half of the twentieth century. Cover the invention of the "
        "point-contact transistor, the development of the planar manufacturing process using "
        "photolithography on silicon wafers, and how pairing p-type and n-type field-effect "
        "transistors slashed static power consumption compared with earlier bipolar logic "
        "families. Explain Dennard scaling and why constant power density held for decades as "
        "feature sizes shrank before subthreshold leakage currents broke voltage scaling in "
        "the mid-2000s, prompting the industry pivot toward multicore processors, specialized "
        "accelerators, and advanced three-dimensional packaging."
    ),
    (
        "Explain the lifecycle of a main-sequence star comparable in mass to our Sun, tracing "
        "the balance between inward gravitational collapse and outward thermal pressure fueled "
        "by core hydrogen fusion through the proton-proton chain. Describe what occurs when "
        "core hydrogen runs low and inert helium ash contracts, heating the surrounding shell "
        "and expanding the outer envelope into a luminous red giant. Detail the helium flash "
        "inside a degenerate core, the relatively brief helium-burning horizontal branch phase, "
        "and subsequent mass loss during the asymptotic giant branch stage that sheds a glowing "
        "planetary nebula while leaving behind a compact carbon-oxygen white dwarf stabilized "
        "against further collapse strictly by electron degeneracy pressure."
    ),
    (
        "Trace the central dogma of molecular biology from chromosomal DNA replication and "
        "RNA polymerase transcription through spliceosome intron removal and ribosomal peptide "
        "translation in eukaryotic cells. Distinguish messenger RNA carrying codon triplets from "
        "transfer RNA adaptors presenting complementary anticodons and ribosomal RNA forming "
        "the catalytic peptidyl transferase center. Explain how promoter regions, enhancers, "
        "transcription factors, and chromatin histone modifications regulate tissue-specific "
        "gene expression without altering the underlying nucleotide sequence. Conclude by "
        "noting how chaperone proteins guide nascent polypeptide folding inside the endoplasmic "
        "reticulum and how ubiquitin-proteasome tagging clears misfolded or damaged proteins "
        "to maintain steady cellular homeostasis over time."
    ),
    (
        "Compare classical monetary policy transmission channels with fiscal policy mechanisms "
        "during a demand-driven economic recession when nominal interest rates remain well "
        "above the effective lower bound. Explain how central bank adjustments to policy rates "
        "affect short-term interbank borrowing costs, bond yields, mortgage refinancing, credit "
        "availability, and currency exchange rates, thereby altering household consumption and "
        "business capital investment after variable lags. Contrast those indirect channels with "
        "direct government purchases and targeted transfers, noting how marginal propensity to "
        "consume shapes the short-run fiscal multiplier. Discuss why high public debt levels, "
        "supply-side bottlenecks, and anchored inflation expectations can each weaken or amplify "
        "policy effectiveness across different open economies."
    ),
    (
        "Describe the major geological forces responsible for the formation of the Himalayas "
        "and the Tibetan Plateau over tens of millions of years. Explain how the northward "
        "drift of the Indian tectonic plate closed the ancient Tethys Ocean before initiating "
        "continental-continental collision with the Eurasian plate. Contrast buoyant granitic "
        "continental crust that thickens and crumples into thrust faults and folded mountain "
        "belts against denser oceanic lithosphere that readily subducts into the mantle. "
        "Discuss how rapid tectonic uplift interacts with South Asian monsoon precipitation "
        "and glacial erosion to carve deep river gorges, redistribute sediments into fertile "
        "alluvial plains downstream, and draw down atmospheric carbon dioxide gradually via "
        "long-term silicate rock weathering."
    ),
    (
        "Review the physical principles underlying classical thermodynamics through the lens "
        "of the zeroth, first, second, and third laws. Define thermal equilibrium and explain "
        "why temperature acts as a transitive state variable. Connect internal energy changes "
        "to heat added and mechanical work performed by an expanding gas across isothermal, "
        "adiabatic, isobaric, and isochoric paths. Derive the Carnot efficiency limit for a "
        "reversible heat engine operating between hot and cold reservoirs, linking macroscopic "
        "entropy production directly to the microscopic multiplicity of accessible quantum "
        "states via Boltzmann's constant. Finally, state why approaching absolute zero cannot "
        "be achieved in a finite number of idealized thermodynamic cooling steps."
    ),
    (
        "Outline the structural differences among crystalline metals, covalent network solids, "
        "ionic ceramics, and semicrystalline polymers when predicting stiffness, ductility, "
        "and thermal conductivity. Explain how delocalized metallic bonding lets crystal "
        "dislocations glide under shear stress without immediate brittle fracture, whereas "
        "directional covalent bonds or alternating ionic charges resist slip and cause sharp "
        "cleavage planes under load. Describe how grain boundary strengthening, alloying with "
        "interstitial atoms such as carbon in iron, and controlled quenching heat treatments "
        "tailor hardness and toughness across steel microstructures. Finish by contrasting how "
        "chain entanglement and glass transition temperature govern viscoelastic deformation "
        "in common engineering thermoplastics under cyclic thermal loading."
    ),
    (
        "Recount how early information theory and coding theory reshaped long-distance digital "
        "communications following Claude Shannon's foundational 1948 paper. Define source "
        "entropy in bits per symbol and clarify how lossless prefix-free codes such as Huffman "
        "or arithmetic coding compress skewed message streams toward the entropy limit without "
        "discarding information. Distinguish source coding from channel coding, stating the "
        "noisy-channel capacity theorem for an additive white Gaussian noise link in terms of "
        "bandwidth and signal-to-noise ratio. Explain conceptually why adding structured parity "
        "redundancy via Hamming, Reed-Solomon, turbo, or low-density parity-check codes lets "
        "receivers detect and correct burst or random transmission errors reliably at rates "
        "approaching theoretical channel capacity."
    ),
    # --- Multi-hop reasoning (8 prompts) ---
    (
        "A regional water utility notices elevated turbidity readings at three downstream "
        "treatment plants immediately after heavy rainfall, while two upstream reservoirs "
        "report clear water. Between the reservoirs and the downstream intakes sit an unpaved "
        "highway construction corridor, an older agricultural tributary, and a hydroelectric "
        "spillway whose gates remained closed all week. Analyze which observations rule out "
        "each candidate source, what additional turbidity and conductivity measurements should "
        "be gathered upstream and downstream of the tributary confluence, and how flow-delay "
        "travel times help distinguish a short surface-runoff pulse from chronic riverbank "
        "erosion. Rank the hypotheses by evidentiary support and propose a staged sampling "
        "plan that confirms causality before committing capital funding."
    ),
    (
        "Compare two competing software deployment strategies for a latency-sensitive payment "
        "service handling peak traffic during holiday sales: blue-green full environment swaps "
        "versus incremental canary rollouts guided by automated error-budget gates. Suppose a "
        "recent database schema migration added a non-nullable column with a default value, "
        "and downstream fraud scoring depends on an updated event payload field. Trace how "
        "an immediate rollback interacts with backward-incompatible writes in both strategies, "
        "identifying why expand-and-contract migrations decouple code release risk from data "
        "format risk. Evaluate total infrastructure overhead, tail-latency detection speed, "
        "and blast radius when a subtle rounding bug impacts only two percent of international "
        "currency conversions."
    ),
    (
        "An agricultural research team tests a new drought-resistant wheat variety across twelve "
        "plots spanning three soil types and two irrigation schedules. Preliminary results show "
        "higher average grain yield for the new variety, yet every plot assigned to the new "
        "variety happened to occupy the sunlit southern edge of the valley while control plots "
        "sat near a shaded windbreak. Identify every confounding variable introduced by this "
        "non-randomized layout and explain why pooling raw averages produces a biased estimate "
        "of treatment effect. Design a randomized complete block experiment stratified by soil "
        "type and sun exposure, specifying which interaction terms to inspect in analysis of "
        "variance so researchers separate true genetic gains from microclimate advantages "
        "accurately."
    ),
    (
        "Five teams must complete a hardware launch sequence involving sensor calibration, "
        "thermal vacuum testing, firmware signing, flight harness assembly, and range safety "
        "review. Firmware signing cannot begin until calibration parameters lock; thermal vacuum "
        "testing requires a completed flight harness; range safety review requires signed "
        "firmware and a passing thermal vacuum report. If harness assembly unexpectedly slips "
        "by four days while calibration finishes two days early, trace the updated dependency "
        "graph to determine which milestone sits on the critical path. Explain why expediting "
        "firmware signing fails to pull in the final launch date, identify the minimum slack "
        "remaining across non-critical tasks, and suggest parallel mitigation steps that keep "
        "the overall schedule intact."
    ),
    (
        "Three clinics serve overlapping neighborhoods and share one centralized diagnostic "
        "laboratory. Over two months, Clinic A reports rising test turnaround delays, Clinic B "
        "shows flat turnaround times despite growing patient volume, and Clinic C reports fewer "
        "tests ordered overall with steady turnaround times. Courier logs show Clinic A's van "
        "leaves two hours later after a route change, putting its batch behind evening hospital "
        "priority samples inside the lab analyzer queue. Connect the route timing, analyzer "
        "batching policy, and priority preemption rule to explain why aggregate daily lab "
        "capacity looks adequate on monthly averages yet produces severe delays exclusively "
        "for Clinic A. Propose two measurable operational fixes and specify counter-metrics "
        "that detect shifted bottlenecks elsewhere."
    ),
    (
        "A battery manufacturer experiences intermittent capacity fade in one production line "
        "after switching to a cheaper graphite supplier while keeping electrolyte formulation "
        "and coating thickness unchanged. Ambient humidity inside the dry room briefly spiked "
        "during a chiller repair three days before the first defective batch left assembly, "
        "and later lots made after the repair still showed slightly elevated fade compared "
        "with a parallel reference line using the original graphite. Separate the transient "
        "moisture contamination event from the persistent raw-material effect using controlled "
        "crossover experiments. Detail how pairing each graphite source with both dry-room "
        "batches isolates additive versus synergistic degradation modes across solid-electrolyte "
        "interphase formation and first-cycle Coulombic efficiency tests."
    ),
    (
        "Suppose a web search team observes higher click-through rates immediately after "
        "introducing longer answer snippets on the results page, yet downstream session "
        "retention and return visits decline over the following four weeks. Consider competing "
        "explanations: users might find curiosity-gap headlines more enticing initially while "
        "feeling dissatisfied after clicking; or longer snippets might satisfy simple queries "
        "directly without clicks while hurting complex exploratory browsing; or a novelty "
        "effect could distort short-horizon engagement metrics. Map out observable behavioral "
        "signals—dwell time, query reformulation rate, zero-click abandonment, and cohort "
        "retention split by query intent—that distinguish each hypothesis cleanly and explain "
        "why optimizing click-through rate alone creates Goodhart distortion over long user "
        "lifecycles."
    ),
    (
        "Evaluate the counterfactual impact of replacing a city's radial bus network with a "
        "high-frequency grid anchored by two rapid-transit corridors. Travel times drop "
        "sharply for cross-town commuters who previously transferred through the central hub, "
        "whereas elderly riders living near outer loop stops face slightly longer walking "
        "distances to reach the nearest arterial stop. Assess second-order effects on peak "
        "bus bunching, fare-box recovery, commercial foot traffic near former transfer hubs, "
        "and equitable accessibility across income tiers. Show how combining origin-destination "
        "smart-card traces with isochrone mapping highlights service gaps prior to rollout, "
        "and recommend targeted feeder shuttles that preserve doorstep access without slowing "
        "core grid headway reliability during dense weekday commute windows."
    ),
)


def _parse_jsonl_prompts(raw_text: str, path: Path) -> list[str]:
    prompts: list[str] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            item: object = json.loads(line)
        except json.JSONDecodeError as exc:
            msg = f"Invalid JSON on line {line_no} of {path}: {exc}"
            raise ValueError(msg) from exc
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            mapping = cast("dict[object, object]", item)
            candidate = mapping.get("prompt")
            if candidate is None:
                candidate = mapping.get("text")
            if not isinstance(candidate, str):
                msg = (
                    f"JSONL line {line_no} of {path} must be a string or an object "
                    "with a string 'prompt' or 'text' field."
                )
                raise TypeError(msg)
            text = candidate.strip()
        else:
            msg = f"JSONL line {line_no} of {path} must be a JSON string or object."
            raise TypeError(msg)
        if text:
            prompts.append(text)
    return prompts


def load_prompts_file(path: Path, max_samples: int) -> list[str]:
    """Load up to ``max_samples`` non-empty plain-text prompts from a ``.txt`` or ``.jsonl`` file.

    For plain-text files, blank-line separated paragraphs are preferred when present;
    otherwise each non-empty line is treated as a separate prompt. For ``.jsonl`` files,
    each non-empty line must be a JSON string or an object containing ``"prompt"`` or
    ``"text"``.
    """
    if max_samples < 1:
        msg = f"max_samples must be >= 1, got {max_samples}."
        raise ValueError(msg)

    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        prompts = _parse_jsonl_prompts(raw_text, path)
    else:
        paragraphs = [chunk.strip() for chunk in _BLANK_LINE_SPLIT_RE.split(raw_text)]
        non_empty_paragraphs = [p for p in paragraphs if p]
        if len(non_empty_paragraphs) >= 2:  # noqa: PLR2004
            prompts = non_empty_paragraphs
        else:
            prompts = [line.strip() for line in raw_text.splitlines() if line.strip()]

    if not prompts:
        msg = f"No non-empty calibration prompts found in {path}."
        raise ValueError(msg)
    return prompts[:max_samples]
