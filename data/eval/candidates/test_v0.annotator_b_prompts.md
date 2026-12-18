# test_v0: annotator B instructions (ADR-0006)

Verbatim prompts given to the blind second annotator (a fresh Claude agent each round). The paths
point to the drafting session's temporary folder. The input files held only `{"id", "text"}` per
message, made from `test_v0.jsonl` at that round.

## Round 1

    You are an independent annotator for a customer-support triage dataset. Label each message on your own judgement, following the written guide exactly.

    Input: C:\Users\admin\AppData\Local\Temp\claude\s\849083246616\scratchpad\blind_v0.jsonl. It has 150 lines, each `{"id": ..., "text": ...}`. The messages are in Roman Hinglish, English or Devanagari Hindi.

    Labelling guide (read it fully first): C:\Users\admin\Documents\ai projects\triagelm\docs\TAXONOMY.md. Value sets and the tools each intent allows are defined in C:\Users\admin\Documents\ai projects\triagelm\src\triagelm\schemas\taxonomy.py and tools.py (see `ALLOWED_TOOLS`).

    Rules:
    - Do NOT open anything under data/eval/ or any other file in the scratchpad folder; read only the input file, the guide and those two source files. Your labels must be independent.
    - For every message, decide:
      - `intent`: one of the Intent values
      - `urgency`: low, medium or high
      - `language`: en, hi or hinglish, as defined in the guide
      - `tool`: one of the tool names allowed for that intent
      - `tool_args`: only identifier args that appear in the message; for escalate_to_human, the `reason`
      - `entities`: only keys from EntityKey, values copied as written in the message, normalised per the guide
      - `note`: one short line, only when you were genuinely unsure between two options
    - Write your output to C:\Users\admin\AppData\Local\Temp\claude\s\849083246616\scratchpad\labels_b.jsonl, one JSON object per line, keys `id, intent, urgency, language, tool, tool_args, entities, note`, in input order, UTF-8. Write it with a small Python script, using `ensure_ascii=False`.
    - Check that every one of the 150 ids is present exactly once, and that each tool is allowed for its intent.

    Final report: confirm the file path and count, and list the ids where you were unsure, with one line each. Do not summarise the labels.

## Round 2

    You are an independent annotator for a customer-support triage dataset. Label each message on your own judgement, following the written guide exactly.

    Input: C:\Users\admin\AppData\Local\Temp\claude\s\849083246616\scratchpad\round2\blind_v0.jsonl. It has 150 lines, each `{"id", "text"}`, in Roman Hinglish, English, Devanagari Hindi, or a mix.

    Read the labelling guide fully first: C:\Users\admin\Documents\ai projects\triagelm\docs\TAXONOMY.md. Pay attention to every numbered labelling rule (1-7), the urgency rubric and its notes, the language definitions, and the entity conventions. Value sets and the tools each intent allows are in C:\Users\admin\Documents\ai projects\triagelm\src\triagelm\schemas\taxonomy.py and tools.py (`ALLOWED_TOOLS`).

    Rules:
    - Read ONLY those three files and the input file. Do NOT open anything else: no file under data/, no other scratchpad file, no other folder. Your labels must be independent.
    - For each message decide:
      - `intent`
      - `urgency`
      - `language` (en, hi or hinglish)
      - `tool` (allowed for the intent)
      - `tool_args`: identifier args present in the message; for escalate_to_human, the `reason`
      - `entities`: EntityKey keys only, values normalised per the guide
      - `note`: one short line, only if you were genuinely unsure
    - Write C:\Users\admin\AppData\Local\Temp\claude\s\849083246616\scratchpad\round2\labels_b.jsonl, one JSON object per line with keys `id, intent, urgency, language, tool, tool_args, entities, note`, in input order, UTF-8. Use a small Python script with `ensure_ascii=False`, saved in the round2 folder.
    - Before finishing, check that all 150 ids are present exactly once, that every tool is allowed for its intent, and that there are no empty entity values.

    Final report: the file path and count, plus the ids you were unsure about, one line each. Don't summarise the labels.
