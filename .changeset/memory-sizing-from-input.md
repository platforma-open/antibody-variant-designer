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

Liability scanning now accounts for both structure files and the full confidence table, even when few structures pass the confidence threshold. Scanning, structural tolerance and variant design no longer cap automatic memory requests at 12 GiB. On supported queues, scanning and variant design can retry twice after an out-of-memory failure, doubling memory each time.

Variant construction now stores search states more compactly and retains fewer intermediate results while preserving the original ranking and stopping rules.
