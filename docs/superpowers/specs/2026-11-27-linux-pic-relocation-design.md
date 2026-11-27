# Linux PIC relocation design

## Intent

Fix `cargo fma nuclear` and `contract` on Linux, where LLVM-generated objects currently use absolute relocations but rustc links executables as PIE.

## Goals and constraints

- Preserve the platform's default PIE behavior and make the rewritten object link successfully.
- Leave Windows linker behavior unchanged.
- Keep the change limited to the rewritten object-generation step.

## Approaches

- **Emit PIC on Linux (selected):** pass `-relocation-model=pic` to `llc` for Linux targets. This matches the existing PIE link mode without changing linker policy.
- Disable PIE during final linking: avoids the relocation mismatch but changes normal platform hardening.
- Infer relocation mode from linker arguments: more general, but adds complexity beyond the demonstrated Linux issue.

## Design

Use the configured target host triple to select PIC relocation for Linux in the existing `llc` invocation; keep current behavior on other platforms. Verify with the Linux `nuclear` smoke build and existing Rust checks.

## Non-goals

No linker-policy changes, general cross-target support work, or changes to the `fast` build path.
