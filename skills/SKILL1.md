---
name: frontend-design
description: >
  Apply when making visual design decisions for the SAR results dashboard:
  layout, colour usage, typography, spacing, component hierarchy, or
  accessibility. Use when the user mentions: design system, palette, tokens,
  layout, responsive, accessibility, WCAG, component, spacing, or typography.
  For component implementation details use react-typescript. For chart design
  specifically also load data-visualization.
---

# Frontend Design & UI/UX

## Design tokens (single source of truth)
All tokens live in `src/styles/tokens.css`. Never hardcode values inline.

```css
:root {
  /* Palette */
  --color-cream:      #FBF7F0;
  --color-burgundy:   #3B1C24;
  --color-gold:       #C59B27;
  --color-ink:        #18181B;
  --color-gold-light: #E8C96A;
  --color-surface:    #FFFFFF;
  --color-muted:      #EDE7D9;

  /* Typography */
  --font-serif:  'Playfair Display', Georgia, serif;
  --font-sans:   'Source Sans 3', system-ui, sans-serif;
  --font-mono:   'JetBrains Mono', 'Courier New', monospace;

  /* Scale (1.25 ratio) */
  --text-xs:  0.64rem;
  --text-sm:  0.8rem;
  --text-md:  1rem;
  --text-lg:  1.25rem;
  --text-xl:  1.563rem;
  --text-2xl: 1.953rem;

  /* Spacing (8-pt grid) */
  --space-1: 4px;   --space-2: 8px;   --space-3: 12px;
  --space-4: 16px;  --space-6: 24px;  --space-8: 32px;
  --space-12: 48px; --space-16: 64px;

  /* Radii */
  --radius-sm: 2px;
  --radius-md: 4px;
  --radius-lg: 8px;
}
```

## Layout principles
- **Grid**: 12-column CSS Grid on desktop; single column on mobile (<640px).
- **Max content width**: 1200px, centred with `margin: 0 auto`.
- **Section rhythm**: use `--space-12` between major sections, `--space-6` between items.
- Left-align body text. Centre only headings in hero/landing contexts.
- Max line length: 70ch for prose, 90ch for code blocks.

## Typography rules
- Display headings: `var(--font-serif)`, weight 600.
- Body text: `var(--font-sans)`, weight 300–400, line-height 1.65.
- Metric values / data labels: `var(--font-mono)`.
- Never use all-caps for labels. Sentence case throughout.
- Do not accent a single word in a heading with a different colour — style the whole element.

## Colour usage
| Token | Use |
|---|---|
| `--color-cream` | Page and panel background |
| `--color-burgundy` | Primary headings, section borders, active states |
| `--color-gold` | Accent lines, metric highlights, icons |
| `--color-ink` | All body text |
| `--color-muted` | Card backgrounds, table row alternates |
| `--color-surface` | White panels, metric cells |

Minimum contrast ratio: 4.5:1 for body text, 3:1 for large text (WCAG AA).

## Component hierarchy
1. Check `src/components/` for existing components before creating a new one.
2. New components: atomic first (Icon, Badge, Button), then molecular (MetricCard, ImageViewer), then organism (ExperimentTable, Dashboard).
3. Every component exposes `className` prop for extension. No inline styles.

## Accessibility
- All interactive elements: visible `:focus-visible` ring using `--color-gold`.
- Images and charts: meaningful `alt` text. Charts: include a data table as fallback.
- Motion: wrap transitions in `@media (prefers-reduced-motion: no-preference)`.
- Keyboard navigation: logical tab order, `role` and `aria-*` attributes on custom widgets.
- Test with axe-core or Lighthouse before shipping any page change.

## Anti-patterns to avoid
- Identical rounded cards for every content block — vary shape by content hierarchy.
- Gradient washes as decoration — use them only to encode data.
- `→` appended to every link.
- Dot-separated ALL-CAPS meta strings (`A · B · C`).
