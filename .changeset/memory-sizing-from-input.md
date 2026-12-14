---
"@platforma-open/milaboratories.antibody-variant-designer.block": patch
"@platforma-open/milaboratories.antibody-variant-designer.workflow": patch
"@platforma-open/milaboratories.antibody-variant-designer.model": patch
"@platforma-open/milaboratories.antibody-variant-designer.ui": patch
"@platforma-open/milaboratories.antibody-variant-designer.software-antifold.workflow": patch
"@platforma-open/milaboratories.antibody-variant-designer.software-developability.workflow": patch
"@platforma-open/milaboratories.antibody-variant-designer.software-antifold": patch
"@platforma-open/milaboratories.antibody-variant-designer.software-developability": patch
"@platforma-open/milaboratories.antibody-variant-designer.kind": patch
---

- Liability scanning asks for 1 GiB plus three quarters of the total size of its input structures, at least 4 GiB, so large datasets get the memory they need
- Memory for structural tolerance and variant design follows the input size, with no fixed upper limit
- A step that runs out of memory now retries up to twice, each time with double the memory
- Small bug fixes and improvements
