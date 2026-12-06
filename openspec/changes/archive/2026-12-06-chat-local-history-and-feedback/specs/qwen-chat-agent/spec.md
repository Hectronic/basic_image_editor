# Delta Spec: Local Chat History & User Rating Feedback Loop (`qwen-chat-agent`)

## ADDED Requirements

### Requirement: Local Persistent Chat Logging & User Rating for Training Feedback
The system SHALL persist every user message, sanitized photo state, conversation context, and structured JSON assistant response locally in `training/data/user_feedback.jsonl` (gitignored, zero external telemetry, zero image pixels or disk paths), allow the user to rate each assistant response directly in `RevealAssistantDock` as positive (`👍`, `rating = 1`) or negative (`👎`, `rating = -1`) with an optional note, update the stored record atomically, display live feedback counters, and automatically ingest validated positive-rated records into `training/scripts/prepare_dataset.py` while isolating negative-rated records for review only.

#### Scenario: Automatically Persist Local Chat Turn Without External Services
- **WHEN** the user sends a message in `RevealAssistantDock` and receives a response from the embedded local Qwen agent
- **THEN** `ChatFeedbackStore.record_interaction` immediately appends a JSONL entry to `training/data/user_feedback.jsonl` containing the sanitized photo state, user message, canonical V2 JSON assistant response, model filename, latency, and `rating = null`

#### Scenario: Rate an Assistant Response Positive or Negative with Optional Note
- **WHEN** the user clicks `👍 Útil` or `👎 Mejorable` (either on the rating bar or on an inline bubble link) and optionally adds a feedback note
- **THEN** `ChatFeedbackStore.update_rating` atomically updates the matching JSONL entry with `rating` (`1` or `-1`), `feedback_note`, and `rated_at`, and updates the live counter in `RevealAssistantDock`

#### Scenario: Ingest Only Validated Positive User Ratings into Training Splits
- **WHEN** `training/scripts/prepare_dataset.py` runs and `training/data/user_feedback.jsonl` contains positive (`rating == 1`), negative (`rating == -1`), and unrated (`rating == null`) turns
- **THEN** only schema-valid, non-leaking `rating == 1` entries are converted to ChatML V2 examples and included in `train.jsonl` / `valid.jsonl`, while `rating == -1` entries are excluded from positive training and exported to `training/outputs/negative_feedback_review.jsonl` for manual review
