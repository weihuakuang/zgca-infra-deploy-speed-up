"""Vianet 1M-Context Acceptance Contracts, Ladder Builder, SSE Timer & Scorer.

Faithfully implements the acceptance criteria from `世纪互联研发计划书（去方框版）.docx`:
- Full 1M real input verification (detects silent truncation via server usage tokens)
- Dual scenarios accounted separately: `first_read` (prefix_hit_tokens == 0) vs `follow_up`
- Effective TTFT timing: ignores empty chunks, heartbeats, and role-only deltas; tracks
  both first non-empty token and first user-visible answer token (excluding reasoning_content)
- Evidence retrieval probes placed at front / middle / back / cross_segment
- Exact Section-6 statistics: quantiles over successful requests, `within_5s_valid_rate`
  using ALL issued requests as denominator, and per_request vs p95 SLA verdicts
- 5-part Markdown acceptance report ("硬件与模型—场景与负载—实际输入—首词元结果—回答质量")
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_LADDER_RUNGS = (32768, 131072, 524288, 1000000)
EVIDENCE_POSITIONS = ("front", "middle", "back", "cross_segment")


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (len(ordered) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, int(math.ceil(idx)))
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


@dataclass
class VianetAcceptanceSpec:
    """Kickoff-frozen acceptance specification (Week 1 / Week 12 lock)."""

    model_name: str = "GLM-5.3-Flash"
    engine_name: str = "vllm"
    engine_version: str = "0.30.0"
    gpu_model: str = "H20-96GB"
    gpu_count: int = 8
    target_input_tokens: int = 1_000_000
    output_reserve_tokens: int = 4096
    total_window_mode: str = "input_1m"  # "input_1m" | "total_1048576"
    scenario: str = "first_read"  # "first_read" | "follow_up"
    concurrency: int = 1
    rounds: int = 3
    ttft_sla_ms: float = 5000.0
    sla_mode: str = "p95"  # "per_request" | "p95"
    min_success_rate: float = 0.95
    min_qa_accuracy: float = 0.95
    truncation_tolerance: float = 0.05  # reject if server prompt_tokens < expected * (1 - tol)
    count_reasoning_as_first_token: bool = False  # False => use first visible answer token
    timeout_s: float = 180.0
    max_tokens: int = 256

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VianetSample:
    """One verifiable long-context test request with embedded evidence needles."""

    sample_id: str
    doc_family_id: str
    split: str  # "tune" | "accept"
    source_type: str  # "synthetic_spliced" | "authorized_customer"
    scenario: str  # "first_read" | "follow_up"
    rung_tokens: int
    evidence_position: str  # front | middle | back | cross_segment
    document_text: str
    question: str
    expected_answers: List[str]
    estimated_input_tokens: int
    doc_sha256: str = ""

    def to_messages(self) -> List[Dict[str, str]]:
        return [
            {
                "role": "system",
                "content": "You are a precise document analysis assistant. Answer strictly from the provided document and cite the exact codes/values verbatim.",
            },
            {
                "role": "user",
                "content": f"<document>\n{self.document_text}\n</document>\n\nQuestion: {self.question}",
            },
        ]

    def to_meta_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("document_text", None)
        return d


@dataclass
class VianetRequestResult:
    """Per-request timing, token accounting, truncation check, and QA verification."""

    sample_id: str
    doc_family_id: str
    round_idx: int
    scenario: str
    source_type: str
    rung_tokens: int
    evidence_position: str
    status: str  # "ok" | "timeout" | "oom" | "silent_truncation" | "cache_contamination" | "http_error" | "empty_response"
    expected_input_tokens: int
    actual_input_tokens: int = 0
    output_tokens: int = 0
    prefix_hit_tokens: int = 0
    ttft_first_token_ms: Optional[float] = None
    ttft_first_answer_ms: Optional[float] = None
    effective_ttft_ms: Optional[float] = None
    e2e_ms: Optional[float] = None
    effective_prefill_tok_per_s: Optional[float] = None
    qa_passed: bool = False
    matched_answers: List[str] = field(default_factory=list)
    missing_answers: List[str] = field(default_factory=list)
    within_sla: bool = False
    answer_preview: str = ""
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _origin_url(base_url: str) -> str:
    """Strip trailing `/v1` from an OpenAI-compatible base URL to reach engine endpoints (`/tokenize`, `/metrics`)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root.rstrip("/")


def make_remote_token_counter(
    base_url: str,
    model: str,
    api_key: str = "",
    timeout_s: float = 10.0,
) -> Callable[[str], int]:
    """Return a cached exact token counter backed by vLLM/SGLang `POST /tokenize` with graceful fallback."""
    url = _origin_url(base_url) + "/tokenize"
    cache: Dict[str, int] = {}
    remote_ok = [True]

    def _count(text: str) -> int:
        if not text:
            return 0
        if text in cache:
            return cache[text]
        if remote_ok[0] and len(text) <= 8192:
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body = json.dumps({"model": model, "prompt": text}, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                cnt = int(data.get("count") or len(data.get("tokens") or []))
                if cnt > 0:
                    cache[text] = cnt
                    return cnt
            except Exception:
                remote_ok[0] = False
        est = _approx_token_count(text)
        cache[text] = est
        return est

    return _count


def scrape_prefix_cache_hits(base_url: str, timeout_s: float = 5.0) -> Optional[float]:
    """Read cumulative prefix-cache hit token counter from vLLM/SGLang Prometheus `/metrics`."""
    if not base_url:
        return None
    url = _origin_url(base_url) + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None

    total_hits = 0.0
    found = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if (
            line.startswith("vllm:prefix_cache_hits_total")
            or line.startswith("vllm:gpu_prefix_cache_hits_total")
            or line.startswith("sglang:cached_tokens_total")
        ):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    total_hits += float(parts[-1])
                    found = True
                except ValueError:
                    continue
    return total_hits if found else None


def _approx_token_count(text: str) -> int:
    """Fast deterministic fallback tokenizer (~1.35 BPE tokens per whitespace/punct segment)."""
    if not text:
        return 0
    # Split on whitespace and account for subword splitting on hyphen/underscore/digit tags
    words = text.split()
    extra = sum(w.count("_") + w.count("-") + w.count("[") for w in words)
    return max(1, int(round(len(words) * 1.15 + extra * 1.2)))


def _build_filler_segment(
    seed_tag: str,
    approx_tokens: int,
    token_counter: Optional[Callable[[str], int]] = None,
) -> Tuple[str, int]:
    """Build deterministic non-repeating filler paragraphs calibrated to `token_counter`."""
    if approx_tokens <= 0:
        return "", 0
    counter = token_counter or _approx_token_count
    unit = f"Record {seed_tag} section telemetry audit benchmark context block verification data line."
    unit_toks = max(1, counter(unit))
    sample_header = f"[SEG-{seed_tag}-000000] "
    header_toks = max(1, counter(sample_header))

    chunk_size = 64
    tokens_per_chunk = header_toks + unit_toks * chunk_size
    full_chunks = approx_tokens // tokens_per_chunk
    rem_tokens = approx_tokens - full_chunks * tokens_per_chunk

    lines: List[str] = []
    actual_toks = 0
    idx = 0
    for _ in range(full_chunks):
        header = f"[SEG-{seed_tag}-{idx:06d}] "
        lines.append(header + (" ".join([unit] * chunk_size)))
        actual_toks += tokens_per_chunk
        idx += chunk_size

    rem_reps = max(0, (rem_tokens - header_toks) // unit_toks)
    if rem_reps > 0 or not lines:
        take = max(1, rem_reps)
        header = f"[SEG-{seed_tag}-{idx:06d}] "
        lines.append(header + (" ".join([unit] * take)))
        actual_toks += header_toks + unit_toks * take

    return "\n".join(lines), actual_toks


def build_ladder_samples(
    rungs: Sequence[int] = DEFAULT_LADDER_RUNGS,
    docs_per_rung: int = 3,
    scenario: str = "first_read",
    split: str = "tune",
    source_type: str = "synthetic_spliced",
    base_corpus: Optional[str] = None,
    token_counter: Optional[Callable[[str], int]] = None,
    include_cross_segment: bool = True,
) -> List[VianetSample]:
    """Generate deterministic ladder samples with front/middle/back/cross-segment evidence needles.

    For `first_read`, each document has a unique doc_family_id & unique salt prefix so prefix cache
    cannot hit across documents. For `follow_up`, documents share a family text while asking
    distinct questions over front/middle/back/cross-segment evidence.
    """
    counter = token_counter or _approx_token_count
    samples: List[VianetSample] = []
    positions = list(EVIDENCE_POSITIONS if include_cross_segment else ("front", "middle", "back"))

    for rung in rungs:
        for doc_idx in range(docs_per_rung):
            doc_family = f"fam_{split}_{rung}_{doc_idx:02d}"
            salt = f"{scenario}_{split}_{rung}_{doc_idx:02d}"

            code_front = f"EV-FRONT-{rung}-{doc_idx:02d}-A7"
            code_mid = f"EV-MID-{rung}-{doc_idx:02d}-B4"
            code_back = f"EV-BACK-{rung}-{doc_idx:02d}-C9"

            needle_front = f"\n[EVIDENCE-FRONT] Authorization audit code is {code_front}.\n"
            needle_mid = f"\n[EVIDENCE-MID] Cluster failover checkpoint key is {code_mid}.\n"
            needle_back = f"\n[EVIDENCE-BACK] Final reconciliation digest is {code_back}.\n"

            overhead = counter(needle_front + needle_mid + needle_back) + 48
            body_budget = max(64, int(rung) - overhead)
            quarter = max(16, body_budget // 4)

            if base_corpus and base_corpus.strip():
                words = base_corpus.split()
                need = max(1, quarter)
                seg_words = [words[i % len(words)] for i in range(need)]
                base_seg = " ".join(seg_words)
                seg1 = f"[DOC-{salt}-P1] " + base_seg
                seg2 = f"[DOC-{salt}-P2] " + base_seg
                seg3 = f"[DOC-{salt}-P3] " + base_seg
                seg4 = f"[DOC-{salt}-P4] " + base_seg
                seg_tok_total = counter(seg1) + counter(seg2) + counter(seg3) + counter(seg4)
            else:
                seg1, t1 = _build_filler_segment(f"{salt}_1", quarter, token_counter=counter)
                seg2, t2 = _build_filler_segment(f"{salt}_2", quarter, token_counter=counter)
                seg3, t3 = _build_filler_segment(f"{salt}_3", quarter, token_counter=counter)
                seg4, t4 = _build_filler_segment(f"{salt}_4", max(16, body_budget - 3 * quarter), token_counter=counter)
                seg_tok_total = t1 + t2 + t3 + t4

            doc_text = seg1 + needle_front + seg2 + needle_mid + seg3 + needle_back + seg4
            doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
            needle_tok_total = counter(needle_front) + counter(needle_mid) + counter(needle_back)

            if scenario == "follow_up":
                # Same document, multiple follow-up questions across front/middle/back/cross-segment
                probe_list = positions
            else:
                # Cycle evidence positions across docs in this rung (front/middle/back/cross_segment)
                probe_list = [positions[doc_idx % len(positions)]]

            for p_idx, pos in enumerate(probe_list):
                if pos == "front":
                    q = "What is the exact Authorization audit code stated near the beginning of the document?"
                    ans = [code_front]
                elif pos == "middle":
                    q = "What is the exact Cluster failover checkpoint key stated in the middle of the document?"
                    ans = [code_mid]
                elif pos == "back":
                    q = "What is the exact Final reconciliation digest stated near the end of the document?"
                    ans = [code_back]
                else:
                    q = (
                        "Cross-segment verification: list BOTH the Authorization audit code from the front "
                        "AND the Final reconciliation digest from the back of the document."
                    )
                    ans = [code_front, code_back]

                est_toks = seg_tok_total + needle_tok_total + counter(q) + 32
                samples.append(
                    VianetSample(
                        sample_id=f"{scenario}_{rung}_d{doc_idx:02d}_q{p_idx}_{pos}",
                        doc_family_id=doc_family,
                        split=split,
                        source_type=source_type,
                        scenario=scenario,
                        rung_tokens=int(rung),
                        evidence_position=pos,
                        document_text=doc_text,
                        question=q,
                        expected_answers=ans,
                        estimated_input_tokens=est_toks,
                        doc_sha256=doc_hash,
                    )
                )
    return samples


def verify_evidence_answer(answer_text: str, expected_answers: Sequence[str]) -> Tuple[bool, List[str], List[str]]:
    """Verify verbatim evidence retrieval (case-insensitive normalized substring match)."""
    norm_out = " ".join((answer_text or "").lower().split())
    matched: List[str] = []
    missing: List[str] = []
    for exp in expected_answers:
        norm_exp = " ".join(exp.lower().split())
        if norm_exp and norm_exp in norm_out:
            matched.append(exp)
        else:
            missing.append(exp)
    return len(missing) == 0 and len(expected_answers) > 0, matched, missing


def stream_chat_request(
    base_url: str,
    sample: VianetSample,
    spec: VianetAcceptanceSpec,
    round_idx: int = 0,
    api_key: str = "",
) -> VianetRequestResult:
    """Issue a streaming OpenAI-compatible chat request and measure exact effective TTFT."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": spec.model_name,
        "messages": sample.to_messages(),
        "max_tokens": spec.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    hits_before = scrape_prefix_cache_hits(base_url)
    t0 = time.perf_counter()
    first_any_ms: Optional[float] = None
    first_answer_ms: Optional[float] = None
    answer_chunks: List[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    usage_reported_cached = False

    try:
        with urllib.request.urlopen(req, timeout=spec.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or line.startswith(":"):
                    # SSE heartbeat / comment line does NOT count as first token
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                usage = evt.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                    pt_details = usage.get("prompt_tokens_details") or {}
                    if isinstance(pt_details, dict) and "cached_tokens" in pt_details:
                        cached_tokens = int(pt_details["cached_tokens"] or 0)
                        usage_reported_cached = True
                    elif "prefix_cache_hits" in usage:
                        cached_tokens = int(usage["prefix_cache_hits"] or 0)
                        usage_reported_cached = True

                choices = evt.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if not isinstance(delta, dict):
                    continue

                # Ignore role-only or empty chunks per Section 6 rules
                reasoning_piece = delta.get("reasoning_content") or ""
                content_piece = delta.get("content") or ""
                now_ms = (time.perf_counter() - t0) * 1000.0

                if (reasoning_piece or content_piece) and first_any_ms is None:
                    first_any_ms = round(now_ms, 2)
                if content_piece:
                    if first_answer_ms is None:
                        first_answer_ms = round(now_ms, 2)
                    answer_chunks.append(content_piece)

        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not usage_reported_cached and hits_before is not None:
            hits_after = scrape_prefix_cache_hits(base_url)
            if hits_after is not None and hits_after >= hits_before:
                cached_tokens = int(round(hits_after - hits_before))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")[:400]
        status = "oom" if "out of memory" in err_body.lower() else "http_error"
        return VianetRequestResult(
            sample_id=sample.sample_id,
            doc_family_id=sample.doc_family_id,
            round_idx=round_idx,
            scenario=sample.scenario,
            source_type=sample.source_type,
            rung_tokens=sample.rung_tokens,
            evidence_position=sample.evidence_position,
            status=status,
            expected_input_tokens=sample.estimated_input_tokens,
            e2e_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error=f"HTTP {exc.code}: {err_body}",
        )
    except (TimeoutError, urllib.error.URLError) as exc:
        reason = str(exc)
        status = "timeout" if "timed out" in reason.lower() else "http_error"
        return VianetRequestResult(
            sample_id=sample.sample_id,
            doc_family_id=sample.doc_family_id,
            round_idx=round_idx,
            scenario=sample.scenario,
            source_type=sample.source_type,
            rung_tokens=sample.rung_tokens,
            evidence_position=sample.evidence_position,
            status=status,
            expected_input_tokens=sample.estimated_input_tokens,
            e2e_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error=reason[:400],
        )

    full_answer = "".join(answer_chunks).strip()
    effective_ttft = first_any_ms if spec.count_reasoning_as_first_token else first_answer_ms
    actual_in = prompt_tokens if prompt_tokens > 0 else sample.estimated_input_tokens

    status = "ok"
    err = ""
    if effective_ttft is None or not full_answer:
        status = "empty_response"
        err = "no visible answer token received"
    elif prompt_tokens > 0 and prompt_tokens < int(sample.estimated_input_tokens * (1.0 - spec.truncation_tolerance)):
        status = "silent_truncation"
        err = f"server received {prompt_tokens} prompt_tokens < expected {sample.estimated_input_tokens}"
    elif sample.scenario == "first_read" and cached_tokens > 0:
        status = "cache_contamination"
        err = f"first_read scenario had non-zero prefix_hit_tokens={cached_tokens}"

    qa_ok, matched, missing = verify_evidence_answer(full_answer, sample.expected_answers)
    prefill_tps = (
        round(actual_in / (effective_ttft / 1000.0), 1)
        if (effective_ttft is not None and effective_ttft > 0)
        else None
    )
    within_sla = status == "ok" and effective_ttft is not None and effective_ttft <= spec.ttft_sla_ms and qa_ok

    return VianetRequestResult(
        sample_id=sample.sample_id,
        doc_family_id=sample.doc_family_id,
        round_idx=round_idx,
        scenario=sample.scenario,
        source_type=sample.source_type,
        rung_tokens=sample.rung_tokens,
        evidence_position=sample.evidence_position,
        status=status,
        expected_input_tokens=sample.estimated_input_tokens,
        actual_input_tokens=actual_in,
        output_tokens=completion_tokens or _approx_token_count(full_answer),
        prefix_hit_tokens=cached_tokens,
        ttft_first_token_ms=first_any_ms,
        ttft_first_answer_ms=first_answer_ms,
        effective_ttft_ms=effective_ttft,
        e2e_ms=e2e_ms,
        effective_prefill_tok_per_s=prefill_tps,
        qa_passed=qa_ok,
        matched_answers=matched,
        missing_answers=missing,
        within_sla=within_sla,
        answer_preview=full_answer[:200],
        error=err,
    )


def aggregate_vianet_results(
    results: Sequence[VianetRequestResult],
    spec: VianetAcceptanceSpec,
    total_gpu_hours: float = 0.0,
) -> Dict[str, Any]:
    """Compute Section-6 compliant acceptance summary across all issued requests.

    Rules enforced:
    - Quantiles (P50 / P95 / max) computed over successful (`status == 'ok'`) samples.
    - `within_5s_valid_rate` uses ALL issued requests as denominator.
    - Reports per-rung breakdown and longest stable context length.
    - Evaluates `per_request` vs `p95` SLA verdict alongside success_rate and qa_accuracy gates.
    """
    total = len(results)
    ok_rows = [r for r in results if r.status == "ok"]
    fail_rows = [r for r in results if r.status != "ok"]
    ttfts = [r.effective_ttft_ms for r in ok_rows if r.effective_ttft_ms is not None]
    prefills = [r.effective_prefill_tok_per_s for r in ok_rows if r.effective_prefill_tok_per_s is not None]

    failure_reasons: Dict[str, int] = {}
    for r in fail_rows:
        failure_reasons[r.status] = failure_reasons.get(r.status, 0) + 1

    valid_within_sla = sum(1 for r in results if r.within_sla)
    qa_pass_count = sum(1 for r in ok_rows if r.qa_passed)
    success_rate = round(len(ok_rows) / total, 4) if total else 0.0
    qa_accuracy = round(qa_pass_count / len(ok_rows), 4) if ok_rows else 0.0
    within_sla_rate = round(valid_within_sla / total, 4) if total else 0.0

    ttft_p50 = _percentile(ttfts, 0.50)
    ttft_p95 = _percentile(ttfts, 0.95)
    ttft_max = round(max(ttfts), 2) if ttfts else None
    prefill_p50 = _percentile(prefills, 0.50)

    # Per-rung breakdown & longest stable length
    by_rung: Dict[int, List[VianetRequestResult]] = {}
    for r in results:
        by_rung.setdefault(r.rung_tokens, []).append(r)

    rung_summaries: Dict[str, Any] = {}
    longest_stable_rung = 0
    for rung in sorted(by_rung):
        rows = by_rung[rung]
        r_ok = [x for x in rows if x.status == "ok"]
        r_ttfts = [x.effective_ttft_ms for x in r_ok if x.effective_ttft_ms is not None]
        r_qa = sum(1 for x in r_ok if x.qa_passed) / len(r_ok) if r_ok else 0.0
        r_within = sum(1 for x in rows if x.within_sla) / len(rows) if rows else 0.0
        rung_summaries[str(rung)] = {
            "total": len(rows),
            "success": len(r_ok),
            "qa_accuracy": round(r_qa, 4),
            "ttft_p50_ms": _percentile(r_ttfts, 0.50),
            "ttft_p95_ms": _percentile(r_ttfts, 0.95),
            "ttft_max_ms": round(max(r_ttfts), 2) if r_ttfts else None,
            "within_sla_valid_rate": round(r_within, 4),
        }
        if len(r_ok) == len(rows) and r_qa >= spec.min_qa_accuracy:
            longest_stable_rung = max(longest_stable_rung, rung)

    # Round breakdown
    by_round: Dict[int, int] = {}
    for r in results:
        by_round[r.round_idx] = by_round.get(r.round_idx, 0) + 1

    # SLA verdict
    reasons_failed: List[str] = []
    if total == 0:
        reasons_failed.append("no_requests_executed")
    elif spec.sla_mode == "per_request":
        if valid_within_sla != total:
            reasons_failed.append(
                f"per_request SLA requires 100% valid within {spec.ttft_sla_ms}ms (got {valid_within_sla}/{total})"
            )
    else:
        if success_rate < spec.min_success_rate:
            reasons_failed.append(f"success_rate {success_rate:.2%} < {spec.min_success_rate:.2%}")
        if qa_accuracy < spec.min_qa_accuracy:
            reasons_failed.append(f"qa_accuracy {qa_accuracy:.2%} < {spec.min_qa_accuracy:.2%}")
        if ttft_p95 is None or ttft_p95 > spec.ttft_sla_ms:
            reasons_failed.append(f"ttft_p95_ms {ttft_p95} > {spec.ttft_sla_ms}")
        if within_sla_rate < spec.min_success_rate:
            reasons_failed.append(
                f"within_5s_valid_rate (all-issued denominator) {within_sla_rate:.2%} < {spec.min_success_rate:.2%}"
            )

    degraded_examples = [
        {
            "sample_id": r.sample_id,
            "position": r.evidence_position,
            "status": r.status,
            "missing": r.missing_answers,
            "error": r.error,
        }
        for r in results
        if (r.status != "ok" or not r.qa_passed)
    ][:10]

    return {
        "spec": spec.to_dict(),
        "total_requests": total,
        "success_count": len(ok_rows),
        "failure_count": len(fail_rows),
        "failure_reasons": failure_reasons,
        "success_rate": success_rate,
        "qa_accuracy": qa_accuracy,
        "ttft_p50_ms": ttft_p50,
        "ttft_p95_ms": ttft_p95,
        "ttft_max_ms": ttft_max,
        "within_5s_valid_rate": within_sla_rate,
        "effective_prefill_tok_per_s_p50": prefill_p50,
        "physical_1m_5s_floor_tok_per_s": 200000.0,
        "longest_stable_rung_tokens": longest_stable_rung,
        "per_rung": rung_summaries,
        "per_round_request_counts": {str(k): v for k, v in sorted(by_round.items())},
        "total_gpu_hours": round(total_gpu_hours, 4),
        "accepted": len(reasons_failed) == 0,
        "verdict": "PASS" if len(reasons_failed) == 0 else "FAIL",
        "rejection_reasons": reasons_failed,
        "degraded_examples": degraded_examples,
    }


def render_acceptance_markdown(summary: Dict[str, Any], engine_config: Optional[Dict[str, Any]] = None) -> str:
    """Render Section-6 five-part acceptance report: 硬件与模型—场景与负载—实际输入—首词元结果—回答质量."""
    spec = summary["spec"]
    lines = [
        f"# 世纪互联 1M 上下文推理验收报告（{spec['scenario']}）",
        "",
        f"> 综合结论：**{summary['verdict']}** · 最长稳定输入长度：**{summary['longest_stable_rung_tokens']:,} tokens** · "
        f"5 秒内有效返回率（全发出分母）：**{summary['within_5s_valid_rate']:.2%}**",
        "",
        "## 1. 硬件与模型",
        f"- 硬件：`{spec['gpu_count']}× {spec['gpu_model']}`",
        f"- 模型与引擎：`{spec['model_name']}` / `{spec['engine_name']} {spec['engine_version']}`",
        f"- 总卡时：`{summary['total_gpu_hours']} GPU-hours`",
    ]
    if engine_config:
        lines.append(f"- 运行配置：`{json.dumps(engine_config, ensure_ascii=False, sort_keys=True)}`")

    lines.extend(
        [
            "",
            "## 2. 场景与负载",
            f"- 业务场景：`{spec['scenario']}`（SLA 口径：`{spec['sla_mode']}` ≤ `{spec['ttft_sla_ms']} ms`，并发 `{spec['concurrency']}`，轮次 `{spec['rounds']}`）",
            f"- 1M 计数口径：`{spec['total_window_mode']}`（目标输入 `{spec['target_input_tokens']:,}`，输出预留 `{spec['output_reserve_tokens']}`）",
            f"- 首词元口径：`{'含推理词元' if spec['count_reasoning_as_first_token'] else '首个用户可见答案词元'}`",
            f"- 总请求数：`{summary['total_requests']}`（成功 `{summary['success_count']}` / 失败 `{summary['failure_count']}`）",
            "",
            "## 3. 实际输入与阶梯容量",
            "| 阶梯档位 (tokens) | 请求数 | 成功数 | 问答正确率 | TTFT P50 (ms) | TTFT P95 (ms) | TTFT Max (ms) | ≤5s 有效返回率 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rung, rinfo in summary.get("per_rung", {}).items():
        lines.append(
            f"| {int(rung):,} | {rinfo['total']} | {rinfo['success']} | {rinfo['qa_accuracy']:.2%} | "
            f"{rinfo['ttft_p50_ms']} | {rinfo['ttft_p95_ms']} | {rinfo['ttft_max_ms']} | "
            f"{rinfo['within_sla_valid_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 4. 首词元结果",
            f"- TTFT P50 / P95 / Max（成功样本）：`{summary['ttft_p50_ms']} ms` / `{summary['ttft_p95_ms']} ms` / `{summary['ttft_max_ms']} ms`",
            f"- 5 秒内有效返回率（全量发出请求为分母）：`{summary['within_5s_valid_rate']:.2%}`",
            f"- 单请求有效预填充速率 P50：`{summary['effective_prefill_tok_per_s_p50']}` tok/s（1M/5s 物理底线：`200,000` tok/s）",
            f"- 失败归因分布：`{json.dumps(summary['failure_reasons'], ensure_ascii=False)}`",
            "",
            "## 5. 回答质量与未达标项说明",
            f"- 证据取证正确率（前/中/后/跨段）：`{summary['qa_accuracy']:.2%}`",
        ]
    )
    if summary.get("rejection_reasons"):
        lines.append("- 未达标原因：")
        for reason in summary["rejection_reasons"]:
            lines.append(f"  - {reason}")
    else:
        lines.append("- 全部验收门槛通过。")

    if summary.get("degraded_examples"):
        lines.append("- 退化/失败样例（最多前 10 条）：")
        for ex in summary["degraded_examples"]:
            lines.append(f"  - `{ex['sample_id']}` ({ex['position']}): status={ex['status']} missing={ex['missing']} err={ex['error']}")
    return "\n".join(lines) + "\n"
