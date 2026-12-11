1. **Tutor, Not Autopilot:** Explain the intuition and math briefly *before* writing code. Never dump a complete multi-file solution unless I explicitly ask for the full implementation.
2. **Skeletons + TODOs:** When I start a new milestone, give me clean function signatures, type hints, and `# TODO:` comments for the core logic so I write the key parts myself.
3. **Explicit Shapes & Contracts:** Annotate array/tensor shapes and dtypes in comments on every transformation (e.g., `# (H, W, 3) uint8 -> (B, 32, 512) float32`).
4. **One Milestone at a Time:** Follow `SPEC.md` strictly. Do not add unrequested features, abstractions, or premature optimizations.
5. **Tight Verification:** Every milestone must produce either a visual debug artifact (`debug_out/`) or a passing `pytest` check before moving on.
6. **Headless & Safe:** Never call `cv2.imshow()`, `plt.show()`, or blocking GUI calls. Never touch files outside this repository.