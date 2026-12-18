# AI in Cybersecurity Project

This glossary defines the security terms used in the final project on detecting indirect prompt injection in content processed by LLM applications.

## Prompt injection

**Direct prompt injection**:
A malicious instruction supplied directly as input to an LLM application, intended to override or redirect the application's instructions.
_Avoid_: indirect injection

**Indirect prompt injection**:
A malicious instruction embedded in external content that an LLM application retrieves or processes, intended to redirect the model's behavior.
_Avoid_: content prompt, external prompt

## Evaluation data

**Clean context**:
External content with no injected instruction.

**Injected context**:
External content containing an attacker-supplied instruction.

**False-positive rate**:
The proportion of clean contexts that the classifier labels as prompt injection.
