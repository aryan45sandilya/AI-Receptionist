# Voice turns and booking boundaries

The voice pipeline connects recognition, the agent loop and speech synthesis. The agent assembles streamed tool call arguments and invokes registered tools. Interruption can stop spoken output while the loop accounts for tool calls already in progress.

The booking service owns the database operation. PostgreSQL enforces non-overlap for active bookings through an exclusion constraint, including attempts that arrive concurrently. When tracing cancellation, distinguish what the caller heard from whether the booking operation had already committed.

## Source files

- [Voice pipeline](../backend/app/voice/pipeline.py)
- [Agent loop](../backend/app/agent/loop.py)
- [Tool definitions](../backend/app/agent/tools.py)
- [Booking and overlap handling](../backend/app/domain/booking.py)

## Availability before a booking

Availability is computed in the business time zone. The slot generator combines each day with the configured opening and closing times, applies the service duration and step size, skips busy intervals, and respects the minimum lead time. Looking at the caller’s wall clock alone can give the wrong answer for the business’s schedule.

For a demo, record the business time zone and compare a free candidate with a candidate too close to closing time. Availability is a snapshot. The booking transaction still handles conflicts when a caller selects a slot. See the [slot generator](../backend/app/domain/timeslots.py) and [time-slot tests](../tests/test_timeslots.py).
