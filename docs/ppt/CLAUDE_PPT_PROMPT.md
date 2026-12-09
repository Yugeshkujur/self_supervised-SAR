# Ready-to-Use Prompt for Claude / Grok to Build the `.pptx`

Upload or attach the following files along with the prompt below:
1. Your **10-slide NIT Jamshedpur MVI Lab PPTX template** (`template.pptx`)
2. **`docs/ppt/PPT_CONTENT_AND_ARCHITECTURE.md`**
3. The 4 diagram/figure PNGs inside **`docs/ppt/assets/`**:
   - `slide6_methodology_pipeline.png`
   - `slide7_unet_architecture.png`
   - `slide8_visual_comparison.png`
   - `slide8_metrics_chart.png`

---

## Copy-Paste Prompt for Claude (with `.pptx` / `python-pptx` support)

```text
You are creating a 10-slide academic presentation (.pptx) by filling in my attached NIT Jamshedpur Machine Vision & Intelligence Lab template (`template.pptx`).

### Strict Rules
1. **Preserve the template layout and branding identically:**
   - Keep the exact 10 slides, 16:9 slide master, top deep-teal header bar (`#007388`), both top-corner logos (MVI Lab logo on top-left, NIT Jamshedpur crest on top-right), teal section divider rule, typography hierarchy, and footer strip (`MVI Lab | NIT Jamshedpur | AI - CS1425` and `1 / 10` .. `10 / 10`).
   - Replace ONLY the placeholder text boxes and `[ ... Placeholder ]` frames cleanly without overlapping text, overflowing margins, or deleting master logos/footers.
2. **Use ONLY verified facts and numbers from the attached `PPT_CONTENT_AND_ARCHITECTURE.md`:**
   - Do not invent metrics, round numbers inconsistently, or drop units/look counts.
3. **Architecture & Visual Diagram Placement:**
   - **Slide 1 (Title):** Use project title `"Self-Supervised SAR Image Despeckling with Exact Gamma-Statistics"`. Keep `[Student Name 1/2/3 | Roll No: XXXXXXXX]` and `[Instructor Name]` as clean editable placeholders for me to type our names.
   - **Slides 2–5 (`02 Problem Statement`, `03 Objectives`, `04 Background / Literature Review`, `05 Proposed Solution / Idea`):** Populate every bullet cleanly using the exact copy from Sections 3 of `PPT_CONTENT_AND_ARCHITECTURE.md`. Use bold lead-in phrases per bullet and clean spacing (15–17 pt text so nothing wraps outside the canvas).
   - **Slide 6 (`06 Methodology`):** Fill the left column with the 5 numbered steps from Slide 6 of `PPT_CONTENT_AND_ARCHITECTURE.md`. Delete the dashed `[ Flowchart / Pipeline Diagram Placeholder ]` box and insert `slide6_methodology_pipeline.png` centered and aspect-ratio-preserved inside that right-hand region.
   - **Slide 7 (`07 Implementation`):** Fill the left column with the Tools, Technologies, and `SARDespeckleUNet` parameter specs (`7.70M` Blind-Spot vs `8.56M` Refined Non-Blind Log-Residual) from Slide 7 of `PPT_CONTENT_AND_ARCHITECTURE.md`. Delete the dashed `[ System Architecture Diagram Placeholder ]` box and insert `slide7_unet_architecture.png` centered and aspect-ratio-preserved inside that right-hand region.
   - **Slide 8 (`08 Results / Output`):** Delete the two dashed `[ Screenshot / Graph 1 & 2 Placeholder ]` boxes. Insert `slide8_visual_comparison.png` in the left frame and `slide8_metrics_chart.png` in the right frame (preserve aspect ratio). Below them under **Key Observations**, insert the 3 concise quantitative & visual bullets from Slide 8 of `PPT_CONTENT_AND_ARCHITECTURE.md`.
   - **Slide 9 (`09 Applications & Future Work`):** Populate the left (`Real-World Applications`) and right (`Possible Improvements / Extensions`) columns cleanly.
   - **Slide 10 (`10 Conclusion`):** Populate `Summary of Work` (3 bullets) and set the bottom teal banner text to: *"Exact Gamma-statistics eliminate radiometric bias while non-blind log-residual learning with reflection padding delivers sharp, artifact-free SAR imagery."*

### Output Verification
After generating the `.pptx` (e.g., via `python-pptx` modifying `template.pptx` directly so slide masters and logos remain intact), inspect every rendered slide image to verify zero text overflow, clean margins, crisp embedded architecture/result diagrams, and exact alignment with `template.pptx`. Save and provide the final downloadable `.pptx` file.
```

---

## Optional Tip if Using Grok (or Any Chat UI Without Direct `.pptx` Editing)
- If Grok outputs a **Python script** instead of a `.pptx` binary, tell it:  
  `"Write a Python script using python-pptx that opens template.pptx in place, preserves all master shapes/logos/footers, fills text placeholders on Slides 1–10 from PPT_CONTENT_AND_ARCHITECTURE.md, and embeds the 4 PNGs from docs/ppt/assets/ into the placeholder bounding boxes on Slides 6–8."`
- You can then run that generated Python script locally on `template.pptx` (`pip install python-pptx` if needed) to produce the exact slide deck in seconds.
