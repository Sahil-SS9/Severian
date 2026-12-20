# Host contract: `person_text`

Severian hands a reminder to the agent as "instructions you were given earlier". Since Handoff 2 a reminder is made
only from the person's own message for the turn, which the host declares at the write boundary because the host
knows exactly what the person typed before it added anything to the turn.

## What the host passes

`SeverianMemoryProvider.sync_turn(..., person_text: str)` — the person's own message for this turn, exactly as the
person gave it, verbatim, with nothing added by the host or the gateway.

- It is trusted because the HOST PROCESS passes it. It is never accepted from an agent's tool call
  (`severian_ingest`), from MCP, from the HTTP API, from the SDK, from `source`, or from model output; passing it on
  any of those surfaces is refused as an invalid argument.
- It is stored only on a turn the host labels `person` (`origin="person"`) and only when it is sound for the saved
  turn; otherwise nothing is stored and the turn itself is still saved. Fail closed: not a string, empty after
  trimming, longer than the user's seat of the saved turn, or not contained in that seat character for character
  means it is dropped.
- With `SEVERIAN_ANTICIPATION` unset (the default) it is not stored: save, recall and every tool return exactly what
  they returned before.
- A memory reminds with `person_text` and nothing else, only when it is the saved turn or that text character for
  character (as it is, or the date-stamped form the write path gives it) and the turn is labelled `person` and is
  not a correction. A correction never carries `person_text` forward; a row relabelled away from `person` loses it;
  purge scrubs it with the content.
- The text may be several lines. What the person typed is treated as the person's own message: if the person typed
  a quotation of someone else (`Bob wrote: "..."`), it reminds as the person's own message, because the host is the
  one saying what the person typed.

## What it must never include

The host must pass only what the person typed in this turn. It must never include:

- the message the person replied to (a reply quote) or any quotation of it;
- channel context or history (other people's messages, `[New message]` markers, recent-channel blocks);
- forwarded text or a forwarded block;
- sender prefixes or labels the host or gateway added (`Bob:`, `[Forwarded from #ops]`, header lines);
- text extracted from attachments (transcripts, OCR, alt text) — the person did not type it;
- anything another party wrote: another member's message, a document, a web page, a tool output or a model reply;
- any text the person did not type in this turn.

If the host cannot tell which part of the turn the person typed (an unknown gateway shape, a parser it does not
recognise), it passes nothing. A turn saved without `person_text` never reminds, unless the operator has explicitly
opted into the older text rule with `SEVERIAN_REMINDERS_FROM_TEXT=1` (a narrowing, not a guarantee; not safe where
anyone but the owner can put text in front of the agent).

## Where the field lives

`Observation.person_text: str = ""` — the first-class field on the saved turn. It is scrubbed with the content on
purge, cleared when a row is relabelled away from `person`, masked wherever an observation is returned while
`SEVERIAN_MASK_SECRETS` is on, refused in a snapshot that is not sound for its turn, and reported by
`severian audit` if a store holds one that is not. Older rows read as `""`.
