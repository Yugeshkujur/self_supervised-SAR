# AGENTS.md — SAR Despeckling Project
## Common rules for all agents

---

### Codebase navigation
- Read only files relevant to the current task. Do not scan the full tree on every turn.
- Before editing, check whether the file already exists and is functional — do not regenerate working code.
- When unsure what exists, run `find . -name "*.py" | head -30` or `ls <dir>` rather than reading all files.

### Code quality
- Prefer existing dependencies in `environment.yml` / `requirements.txt`. Add a package only when no existing one covers the need.
- Write modular, reusable functions. No copy-paste logic across files.
- Validate ML algorithms mathematically before implementing. Never hardcode or fabricate metrics or experimental results.
- Run the relevant test suite after every code change: `pytest tests/<relevant_module>/ -q`.

### Output discipline
- Summarize completed work as: **changed files · test results · remaining issues**. No verbose blow-by-blow narration.
- Do not repeat explanations already given in the same session.
- Keep progress reports to ≤ 5 lines unless detail is explicitly requested.

### UI/UX
- Follow the established palette: Cream `#FBF7F0` · Burgundy `#3B1C24` · Gold `#C59B27` · Ink `#18181B`.
- Use existing shared components before creating new ones. All new components must be responsive and keyboard-accessible.
- Never use hardcoded pixel breakpoints — use CSS custom properties or Tailwind tokens.

### ML integrity
- Never generate fake loss curves, PSNR numbers, or ENL values.
- All reported metrics must come from actual evaluation runs against real or synthetic data.
- Ablation variants must be trained and evaluated independently — no copy of results between variants.

### Agent handoff
- When a task crosses into another agent's domain, state the handoff explicitly:
  `→ Handing off to [agent]: [specific sub-task]`
- Include the minimal context the receiving agent needs — no full history dump.

---

Agents defined in `.antigravity/agents/`. Skills defined in `skills/`.
