"""Tests for TTSEngine using a fake speech backend (no sound needed)."""
import threading
import time

from src.audio.tts_engine import TTSEngine


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make_engine(clock=None, cooldown=3.0):
    spoken = []
    done = threading.Event()

    def factory():
        def speak(text):
            spoken.append(text)
            done.set()
        return speak, "fake voice"

    engine = TTSEngine(cooldown_sec=cooldown, backend_factory=factory,
                       clock=clock or FakeClock())
    return engine, spoken, done


def wait_for(condition, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_speaks_queued_text():
    engine, spoken, _ = make_engine()
    assert engine.speak("Terima kasih")
    assert wait_for(lambda: spoken == ["Terima kasih"])
    engine.shutdown()


def test_same_phrase_is_blocked_during_cooldown():
    clock = FakeClock()
    engine, spoken, _ = make_engine(clock=clock, cooldown=3.0)
    assert engine.speak("Hai")
    assert not engine.speak("Hai")      # 0 s later: blocked
    clock.now = 2.9
    assert not engine.speak("Hai")      # still inside the cooldown
    clock.now = 3.1
    assert engine.speak("Hai")          # cooldown over
    assert engine.speak("Tolong")       # a different phrase is never blocked
    engine.shutdown()


def test_unavailable_backend_does_not_crash():
    def broken_factory():
        raise RuntimeError("no voice")

    engine = TTSEngine(backend_factory=broken_factory)
    assert not engine.available
    assert "no voice" in engine.status
    assert not engine.speak("Hai")
    engine.shutdown()


def test_shutdown_stops_thread():
    engine, _, _ = make_engine()
    engine.shutdown()
    assert not engine._thread.is_alive()
    engine.shutdown()  # calling twice is safe
