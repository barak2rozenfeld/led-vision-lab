<!-- Thanks for contributing to LED Vision Lab! Keep PRs focused on one phase/feature. -->

## Summary

<!-- What does this PR do, and why? Link any related issue (e.g. Closes #12). -->

## Type of change

- [ ] Feature
- [ ] Bug fix
- [ ] Refactor (no behavior change)
- [ ] Docs
- [ ] Tests / tooling / CI

## Architecture checklist

<!-- See AI Agent Instructions.md / Architecture.md -->

- [ ] Detectors still implement the common `LedDetector` interface
- [ ] No CV logic added to API routes or the frontend
- [ ] No training logic added to inference code
- [ ] New config values live in config files, not hard-coded
- [ ] No generated datasets or trained model files committed

## Testing

<!-- What did you run? -->

- [ ] `uv run pytest` passes
- [ ] `npm run build` (web) passes, if the frontend changed
- [ ] New behavior is covered by tests

## Notes

<!-- Screenshots, benchmark numbers, follow-ups, or anything reviewers should know. -->
