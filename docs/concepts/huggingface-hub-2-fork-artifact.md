# Hugging Face Hub 2 fork artifact

The Semantica upstream-sync PR requires Transformers 5.25.0 to address
GHSA-p9cj-vqc4-6qf6. This Docling fork already permits huggingface-hub <3, but
the models-local extra binds the previous immutable IBM wheel, which caps Hub
at <2. The direct dependency must change together with the Semantica pin.

The models-local owner now uses the published IBM 4.0.4+ontoscience.4 wheel
from commit 82a9e6d5caa0b21372273cd9f8aabac1726ad4b2 with SHA256
e11b98a2bba97b1a84aaa57664f35fa676333fec7e1c0c312a619f6b6eb99e76.
That wheel passed 30 offline native model tests with Transformers 5.25.0 and
huggingface-hub 2.4.0 after installation into an isolated target. This change
does not alter Docling parsing behavior or customer data. Docling's new wheel
version is 2.149.0+ontoscience.2. The user explicitly approved the increment
from 2.149.0+ontoscience.1 and GitHub wheel publication on 2026-12-28.
The upstream docling meta-package, App version and customer data do not change.

Qualification on 2026-12-28:

- `make validate` passed after reviewing the regenerated lock. uv normalized
  lock metadata; the package/version set changed only for the two approved
  fork artifacts.
- All 331 Python modules in the built wheel match source bytes.
- Wheel SHA256: df686f3a8e0000a9f795d08e4b04164c6788a0370b8d47225496053f4c19bf79.
- The native PyMuPDF backend contract passed all 7 cases against source and
  again against the installed wheel in an isolated target, with network/model
  access disabled. This checks rendering, crops, rotation, text and lifecycle;
  it does not claim a full Docling suite or model-download acceptance.
- Existing lock warning: av 18.1.0 is yanked for an audio decoding defect.
  No unrelated dependency version was changed in this artifact release.
