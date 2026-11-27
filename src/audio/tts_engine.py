"""Non-blocking text-to-speech with a cooldown per phrase."""
import platform
import queue
import shutil
import subprocess
import threading
import time

from src.utils import config


def _find_voice(candidates, describe):
    """Returns (voice, language): English (US/GB/general) first, else (None, '')."""
    for language, keys in (
        ("English (US)", ("en_us", "en-us", "zira", "david", "samantha")),
        ("English (UK)", ("en_gb", "en-gb", "hazel", "george", "daniel")),
        ("English", ("english", "en_au", "en-au", "en_ca", "en-ca")),
    ):
        for voice in candidates:
            if any(key in describe(voice).lower() for key in keys):
                return voice, language
    return None, ""


def _voice_status(voice_name, language) -> str:
    if voice_name:
        return f"{language}"
    return "Default system voice"


def _mac_backend():
    # macOS: use the built-in `say` command (pyttsx3 has threading issues on Mac).
    if shutil.which("say") is None:
        raise RuntimeError("the macOS 'say' command was not found")
    lines = subprocess.run(["say", "-v", "?"], capture_output=True, text=True,
                           timeout=5).stdout.splitlines()
    line, language = _find_voice(lines, lambda text: text)
    voice_name = line.split()[0] if line else None

    def speak(text: str) -> None:
        command = ["say"] + (["-v", voice_name] if voice_name else []) + [text]
        subprocess.run(command, check=True, timeout=15)

    return speak, _voice_status(voice_name, language)


def _pyttsx3_backend():
    from pyttsx3.engine import Engine

    probe = Engine()
    voice, language = _find_voice(probe.getProperty("voices"),
                                  lambda v: f"{v.id} {v.name} {v.languages}")
    voice_id = voice.id if voice else None
    voice_name = voice.name if voice else None
    probe.stop()

    def speak(text: str) -> None:
        # New engine per phrase: a reused engine only speaks once in a thread on Windows.
        engine = Engine()
        if voice_id:
            engine.setProperty("voice", voice_id)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    return speak, _voice_status(voice_name, language)


def default_backend():
    if platform.system() == "Darwin":
        return _mac_backend()
    return _pyttsx3_backend()


class TTSEngine:
    def __init__(self, cooldown_sec: float = config.TTS_COOLDOWN_SEC,
                 backend_factory=default_backend, clock=time.monotonic):
        self.cooldown_sec = cooldown_sec
        self._clock = clock
        self._queue = queue.Queue(maxsize=1)
        self._last_spoken: dict[str, float] = {}
        self.available = False
        self.status = "Speech is starting"
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(backend_factory,),
                                        name="tts", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5)

    def speak(self, text: str) -> bool:
        """Queues text unless it was spoken within the cooldown. Returns True if queued."""
        if not self.available or not text:
            return False
        now = self._clock()
        last = self._last_spoken.get(text)
        if last is not None and now - last < self.cooldown_sec:
            return False
        self._last_spoken[text] = now
        self._put_latest(text)
        return True

    def shutdown(self, timeout: float = 2.0) -> None:
        """Stops the speech thread. Safe to call more than once."""
        self.available = False
        self._put_latest(None)  # None = stop
        self._thread.join(timeout)

    def _put_latest(self, item) -> None:
        # Keep only the newest waiting phrase.
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(item)

    def _run(self, backend_factory) -> None:
        # The engine must be created in the thread that uses it.
        try:
            speak, self.status = backend_factory()
            self.available = True
        except Exception as exc:
            self.status = f"Speech unavailable: {exc}"
            self._ready.set()
            return
        self._ready.set()

        while True:
            text = self._queue.get()
            if text is None:
                break
            try:
                speak(text)
            except Exception as exc:
                self.status = f"Speech failed: {exc}"
                