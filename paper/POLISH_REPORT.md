# Paper 1 Polish & NeurIPS 2026 Template Compliance Report

**Manuscript**: *EvoDeploy: Training-Free Two-Stage Co-Evolution for Lossless LLM Serving Deployment*  
**Target Venue Format**: NeurIPS 2026 Official Single-Column Submission Specification ([neurips_2026.sty](file:///Users/wk/orca/workspaces/zgca-ai4ai-infra/sauger/paper/neurips_2026.sty))  
**Source & PDF**: [main.tex](file:///Users/wk/orca/workspaces/zgca-ai4ai-infra/sauger/paper/main.tex) | [main.pdf](file:///Users/wk/orca/workspaces/zgca-ai4ai-infra/sauger/paper/main.pdf)  
**Verified SHA-256 (`paper/main.tex`)**: `920d9753fa1d5520` (registered across all 14 defenses `D1`–`D14` in [harness.json](file:///Users/wk/orca/workspaces/zgca-ai4ai-infra/sauger/harness.json))

---

## 1. Before / After Gate & Layout Comparison

| Gate / Metric | Pre-Polish Draft (`d657112`) | Post-Polish NeurIPS 2026 Submission | Status |
|---|---|---|---|
| **Template & Layout** | Generic 2-column `article` (9.5pt, `geometry` 0.65in) | Official-spec NeurIPS 2026 single-column (`5.5in × 9.0in`, 10pt Times via `newtxtext/newtxmath`, 4pt/1pt title rules, `lineno` submission numbering, `plainnat`) | Upgraded |
| **Page Budget** | 8 main pages + refs/appendix | **Exact 9.00 main pages** (Pages 1–9), `Limitations` + `References` start cleanly on Page 10, Appendix A on Page 12 | PASS |
| **`rh paper-audit --strict`** | 0 FAIL, **9 WARN** (`defense_verifications` unregistered) | **0 FAIL, 0 WARN** (7/7 active checks PASS, `violations: []`) | PASS |
| **`max_overfull_pt`** | N/A (2-col draft) | **`0.0 pt`** (zero overfull `\hbox` across all 12 pages) | PASS |
| **Zero-Jargon Audit (TeX + 4 SVGs)** | Internal codes `(D8)/(KC1)/(D2)/(KC2)`, `"per P0 attribution discipline"`, `"Submission Draft --- ..."` | **0 hits** across TeX and all 4 vector SVGs (`fig1`–`fig4`) | PASS |
| **Table Typography (`audit_latex_whitespace.py`)** | Mixed widths | All 4 tables `scriptsize`, fullwidth-aligned, `booktabs` + `\cmidrule`, 0 prose `\texttt`, 0 banned `\subsubsection` | PASS |
| **Visual Pagination & Runts** | 3 widows/runts (`3.36×.`, `audited compliance.`, `unifies both advantages.`) | **0 widows/runts**; Section 2 opens top of Page 3, Section 5.3 opens cleanly below Table 4 on Page 8 | PASS |
| **Story Lock (`rh lock`)** | `already_locked` | `already_locked` (locked `venue_landscape`, `story`, `predictions` untouched) | PASS |
| **Verified Numbers & Claims** | 100% locked to `VERIFIED_NUMBERS.json` | **100% preserved** (zero numeric distortion, zero scope inflation) | PASS |

---

## 2. Rule-Mapped Minimal Edits (Anti-AI-Tone + Senior Reviewer P0)

Every prose edit followed strict minimal-change and information-conservation discipline: all verified metrics, confidence intervals, caveats, and pre-registered Kill Criteria remained verbatim.

| Category / Rule | Location | Before (Pre-Polish) | After (Post-Polish) | Rationale |
|---|---|---|---|---|
| **P0 Factual Parity** | Sec. 1 (Contributions) | `five cross-axis transfer cells` | `six cross-axis transfer cells` | Reconcile Intro count with Table 3's 6 live cells (including combined `AGY × 35B MoE × SGLang`). |
| **P0 Anonymous / Venue Hygiene** | Title & Author block | `Submission Draft --- Double-Blind Review Copy` + informal subtitle | Standard NeurIPS `Anonymous Author(s)` block + official submission footer | Remove draft banner; conform to NeurIPS double-blind specification. |
| **P0 Internal Jargon Removal** | Table 4 (Caption & `Role` column) | `per P0 attribution discipline`; `(D8)`, `(KC1)`, `(D2)`, `(KC2)`, `(KC1/2)` | Clean academic labels (`Uniform`, `Determ.`, `Parity`, `4B steer`, `4B+crit.`) | Eliminate internal development codes opaque to external reviewers. |
| **P0 Structural Hygiene** | Sec. 5.2 | Duplicate `\paragraph{Cross-executor...}` immediately under `\subsection{Cross-Executor...}` | Removed redundant heading | Eliminate repeated section/paragraph title. |
| **Anti-AI-Tone: Filler / Throat-Clearing** | Sec. 1, Sec. 3.1, Sec. 5.1, Sec. 6 | `"has emerged as a promising remedy"`, `"Crucially,"`, `"Equally illuminating is..."`, `"yields an unequivocal, scientifically disciplined answer:"` | Direct, claim-first phrasing (`"targets these bottlenecks"`, direct verbs, `"In zero-shot training-free mode, the answer is no."`) | Remove formulaic LLM transition clichés and evaluative puffery while keeping technical assertions exact. |
| **Anti-AI-Tone: Em-Dash & Inversion Cleanup** | Abstract, Sec. 1, Sec. 2.1, Sec. 7 | 4 decorative prose em-dashes (`---`) and 2 `"Rather than X, we Y"` inversions | Standard punctuation (commas/colons/parentheses) and direct subject-first clauses | Reduce synthetic punctuation cadence and improve readability. |
| **Anti-AI-Tone: Announcement Colon Tightening** | Sec. 1 | Broad colon-driven framing paragraph | Concise problem statement + bounded contribution list | Maintain crisp NeurIPS narrative density. |
| **Pagination & Zero-Overfull Polish** | Table 1, Sec. 1, Sec. 4, Sec. 5.2, Sec. 6 | Unbreakable math `$2\times\text{NVIDIA A100-SXM4-80GB}$`, tight `\floatsep`, 2-word/1-token runts (`3.36×.`, `audited compliance.`, `overhead.`, `alone.`, `unifies both advantages.`) | `tabularx` Table 1, breakable prose GPU label, `8pt` `\floatsep`/`\textfloatsep`, 1–2 word compression | Achieves `max_overfull_pt = 0.0` and clean page starts on Pages 3, 8, and 10. |

---

## 3. Verification Artifacts

- **Strict Harness Paper Audit**: `rh paper-audit --tex-dir paper --main main.tex --svg-dir paper/figures --main-pages 9 --project-dir . --strict` → `status: "PASS"`, `fail: 0`, `warn: 0`, `pass: 7`, `violations: []`.
- **Whitespace & Typography Audit**: `audit_latex_whitespace.py --tex paper/main.tex --pdf paper/main.pdf` → 0 banned subsubsections, 0 bare itemize, 0 prose `\texttt`, consistent `scriptsize` full-width `booktabs` tables, 0 overlong equations.
- **Full-Document Visual Inspection**: All 12 rendered pages (`pdftoppm -png -r 120`) visually inspected; zero clipped labels, zero overlapping floats, crisp NeurIPS single-column typography.
