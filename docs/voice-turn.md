# Voice turns and booking boundaries

The voice pipeline connects recognition, the agent loop and speech synthesis. The agent assembles streamed tool call arguments and invokes registered tools. Interruption can stop spoken output while the loop accounts for tool calls already in progress.

The booking service owns the database operation. PostgreSQL enforces non-overlap for active bookings through an exclusion constraint, including attempts that arrive concurrently. When tracing cancellation, distinguish what the caller heard from whether the booking operation had already committed.

## Source files

- [Voice pipeline](../backend/app/voice/pipeline.py)
- [Agent loop](../backend/app/agent/loop.py)
- [Tool definitions](../backend/app/agent/tools.py)
- [Booking and overlap handling](../backend/app/domain/booking.py)
