# Verify interruptions and overlapping bookings

For the code path behind this check, see the [walkthrough](voice-turn.md).

1. Read the voice interruption tests and locate the case asserting that output stops after the caller cuts in.
2. Under the README test setup, run `pytest tests/test_barge_in.py tests/test_double_booking.py` against a disposable PostgreSQL test database.
3. Compare the overlapping-slot case with the adjacent-slot case. Record which response, tool action, and persisted booking each assertion checks.

## Expected result

The tests distinguish interrupted speech from booking outcomes. Conflicting concurrent bookings should have one winner, while back-to-back slots can coexist.

## References

- [Interruption cases](../tests/test_barge_in.py)
- [Booking concurrency cases](../tests/test_double_booking.py)
