# Prompt templates

Four templates that the mock models stand in for. They are here because the point of the
repository is the *contract*, not the model: each one is written so that a real model plugged
into `runtime.backend` can be held to the same interface, and so the failure mode of each is
visible.

| file | what it pins down |
|---|---|
| `agent-system.md` | the tool loop contract: one action per turn, observation or refusal |
| `tool-call-contract.md` | the five dialect shapes and a balanced-brace parsing rule |
| `think-gate.md` | when to spend thinking tokens, as an explicit decision rule |
| `distill-teacher.md` | how a domain specialist teacher is prompted so distillation has a target |

These are short on purpose. A prompt that needs a page of preamble to define its output format
is a prompt whose output format should have been a schema.
