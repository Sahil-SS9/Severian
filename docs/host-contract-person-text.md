# Host contract: `person_text`

Severian hands a reminder to the agent as "instructions you were given earlier". Since Handoff 2 a reminder is made
only from the person's own message for the turn, which the host declares at the write boundary because the host
knows exactly what the person typed before it added anything to the turn.

## What the host passes

`SeverianMemoryProvider.sync_turn(..., person_text: str)` — the person's own message for this turn, exactly as the
person gave it, verbatim, with nothing added by the host or the gateway.

- **Every person turn, plain messages included.** The host passes `person_text` on every person turn, not only when
  it stripped a quote or other context out of the turn.
- **Whether or not the master switch is on.** The host passes it with `SEVERIAN_ANTICIPATION` on or off. While the
  switch is off Severian stores nothing; reminders start from turns saved after it is switched on.
- **A voice message.** For a voice message the host passes the speech-to-text transcript as `person_text`; Severian
  treats it like typed text.
- It is trusted because the HOST PROCESS passes it. It is never accepted from an agent's tool call
  (`severian_ingest`), from MCP, from the HTTP API, from the SDK, from `source`, or from model output; passing it on
  any of those surfaces is refused as an invalid argument.
- **Who wrote it.** The host passes `turn_author` (`{"id", "name", "is_bot"}`, the host's record of who wrote the
  user side). If `is_bot` is true, `person_text` is dropped and the turn never reminds. On a human's turn whose
  `person_text` is kept, the author's `id` is stored beside it (`Observation.person_author_id`; host boundary only,
  never from `source`, scrubbed on purge). `SEVERIAN_REMINDER_AUTHORS`, a comma-separated list of author ids (unset
  by default), limits reminders — the opted-in text rule included — to turns whose stored author id is in the list;
  a turn with no stored author id never reminds while the list is set. This lets the owner use reminders in a
  shared channel.
- **Redaction.** The host scrubs secrets from the turn before handing it over, and scrubs `person_text` in the same
  call. The boundary check stays exact: it compares the two scrubbed strings character for character, so a
  placeholder on both sides is kept and one that differs is dropped.
- **Normalisation.** The declared text is normalised the way the saved turn is (NFKC, LF line endings, trimmed)
  before the containment check, and that normalised form is stored and shown.
- It is stored only on a turn the host labels `person` (`origin="person"`) and only when it is sound for the saved
  turn; otherwise nothing is stored and the turn itself is still saved. Fail closed: not a string, empty after
  normalising, longer than the user's seat of the saved turn, or not contained in that seat character for character
  means it is dropped. **A drop is logged by Severian, not by the host**: one warning per drop with the reason
  (`not a person's turn`, `blank`, `ambiguous turn`, `not found in the turn`) and the session, never any text, and
  nothing is logged while the master switch is off.
- With `SEVERIAN_ANTICIPATION` unset (the default) it is not stored: save, recall and every tool return exactly what
  they returned before.
- A memory reminds with `person_text` and nothing else, only when it is the saved turn or that text character for
  character (as it is, or the date-stamped form the write path gives it) and the turn is labelled `person` and is
  not a correction. A correction never carries `person_text` (or its author id) forward; a row relabelled away from
  `person` loses both; purge scrubs both with the content.
- The text may be several lines. A quotation or pasted text the person typed themselves reminds as their own
  message (confirmed by the owner); if the person typed `Bob wrote: "..."`, it reminds as the person's own message,
  because the host is the one saying what the person typed.

## What it must never include

The host must pass only what the person typed in this turn. It must never include:

- the message the person replied to (a reply quote) or any quotation of it;
- channel context or history (other people's messages, `[New message]` markers, recent-channel blocks);
- forwarded text or a forwarded block;
- sender prefixes or labels the host or gateway added (`Bob:`, `[Forwarded from #ops]`, header lines);
- text extracted from attachments (OCR, alt text, attachment transcripts) — the person did not type it; a voice
  message's own speech-to-text transcript is the exception above;
- anything another party wrote: another member's message, a document, a web page, a tool output or a model reply;
- any text the person did not type in this turn (other than the speech-to-text transcript of the person's own voice).

**Trust.** Severian cannot tell a correct declaration from a host that wrongly declares the quoted message as the
person's (checked: it then reminds with the quote), so the host alone is responsible for never putting another
party's words in `person_text`.

If the host cannot tell which part of the turn the person typed (an unknown gateway shape, a parser it does not
recognise), it passes nothing. A turn saved without `person_text` never reminds, unless the operator has explicitly
opted into the older text rule with `SEVERIAN_REMINDERS_FROM_TEXT=1` (a narrowing, not a guarantee; not safe where
anyone but the owner can put text in front of the agent).

## Where the field lives

`Observation.person_text: str = ""` and `Observation.person_author_id: str = ""` — first-class fields on the saved
turn. Both are scrubbed with the content on purge, cleared when a row is relabelled away from `person`, dropped by a
correction, masked (text) wherever an observation is returned while `SEVERIAN_MASK_SECRETS` is on, refused in a
snapshot that is not sound for the turn, and reported by `severian audit` if a store holds one that is not. Older
rows read as `""`.
