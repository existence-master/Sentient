# 0041: Copies kept to undo a dream never outlive a delete

Status: accepted

## Context

The nightly tidy-up merges memories that say the same thing, and a merge deletes the ones it folds. To undo it (#181), the
old text has to be kept somewhere. Sentient also promises that "delete this memory" and "forget what this app taught"
remove everything derived from it (#152, #153), and that a short-term memory really goes when it runs out.

## Decision

`dream_changes` keeps, per change, only what is needed to put it back. A merge keeps a copy of the folded memories; the
other changes keep dates and ids, because their memories still exist. The copies follow the memories they came from:

- `FactMemory.forget`, which every deletion goes through, deletes each change that holds the memory, and follows merges of
  merges, so deleting the memory that stayed also deletes what was folded into it.
- Forgetting a source deletes the merges that hold something it said.
- They go when a short-term memory in them runs out, and after `dreaming.undo_days`.

Undo also has limits, so it never overwrites something newer: a change is skipped when its memory was edited, merged or
deleted since. Expired memories are not kept for undo, and the user model is not rolled back.

## Consequences

A new way to delete memories has to go through `forget`, or it leaves copies behind. A dream's list of changes can be
shorter than its numbers.
