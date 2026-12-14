# Repository map

- `Cargo.toml`: Cargo workspace, shared package metadata and planned craft-libs revisions.
- `Cargo.lock`: committed workspace lockfile.
- `crates/canvas-core`: settings, seeds, WebP/JPEG output formats, picture metadata and errors.
- `crates/canvas-core/src/settings.rs`: default-off adult and metadata settings, WebP and random-seed defaults.
- `crates/canvas-models`: the single Z-Image Turbo FP8 pack and MDL-installed LoRA readers.
- `crates/canvas-pipeline`: text-to-image, restyle, inpaint with region refine, outpaint and engine stubs.
- `crates/canvas-pipeline/src/engine.rs`: runs the minors gate before the engine.
- `crates/canvas-minors`: the only content limit; all minors-block checks live here.
- `crates/canvas-minors/src/prompt_check.rs`: Qwen3Guard prompt assessment for text-to-image.
- `crates/canvas-minors/src/input_age.rs`: uploaded-photo apparent-age check for 18+ edits.
- `crates/canvas-minors/src/lora_preview.rs`: LoRA preview age check before import.
- `crates/canvas-minors/src/adult_direction.rs`: adult-direction age and youth-wording check.
- `crates/canvas-minors/src/writer_guidance.rs`: adult-line writer instruction text.
- `crates/canvas-enlarge`: external `voxprint-enlarge-cli` discovery, arguments and process spawning.
- `crates/canvas-io`: WebP-default/JPEG-fallback writer and seed-metadata stubs.
- `crates/canvas-app/src/main.rs`: `voxprint-canvas` CLI parsing stub and planned craft-ui entry point.
- `.github/workflows/rust.yml`: formatting and locked workspace checks.
