"""
Voice Assistant for Windows  (hybrid: offline commands + Gemini brain)

Wake word  : Vosk (offline, always on, very light)
Speech     : Whisper via faster-whisper (offline)
Control    : Python functions running on YOUR laptop (volume, apps, windows, typing...)
Brain      : Gemini API (optional) - local intent first, model fallback for AI requests
Voice      : Windows built-in voices (SAPI), offline
App        : JARVIS desktop dashboard + system-tray icon + desktop shortcut

First run:      python assistant.py          (creates config.json, then edit it)
List models:    python assistant.py --models
Make shortcut:  python assistant.py --make-shortcut          (desktop icon)
                python assistant.py --make-shortcut --startup  (also start at login)
"""
import asyncio
import ctypes
import difflib
import functools
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import webbrowser
import winsound
from collections import deque
from datetime import datetime

import numpy as np
import pyautogui
import pygetwindow as gw
import sounddevice as sd
from faster_whisper import WhisperModel
from vosk import KaldiRecognizer, Model, SetLogLevel

# In a PyInstaller build, keep user-editable config/log files beside the EXE.
# Bundled read-only assets (such as the Vosk model) may live under sys._MEIPASS.
if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(os.path.abspath(sys.executable))
    RESOURCE_DIR = getattr(sys, "_MEIPASS", APP_DIR)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
    RESOURCE_DIR = APP_DIR
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
LOG_PATH = os.path.join(APP_DIR, "assistant.log")
MODEL_PATH = os.path.join(RESOURCE_DIR, "model")  # Vosk model folder

SAMPLE_RATE = 16000
BLOCK = 1600  # 0.1 s of audio per block

DEFAULT_CONFIG = {
    "assistant_name": "Jarvis",
    "personality": "You are warm, calm, intelligent and a little witty. Talk like a helpful friend, not a robot.",
    "wake_phrase": "hey computer",
    "sleep_phrase": "stop listening",
    "exit_phrase": "exit program",
    "whisper_model": "small.en",
    "whisper_device": "auto",
    "threshold_override": None,
    "mic_device": None,
    "use_gemini": True,
    "gemini_api_key": "PASTE_YOUR_KEY_HERE",
    "gemini_model": "gemini-3.1-flash-lite",
    # Tried only when the current model hits an eligible quota/transient/model error.
    # Availability and quota depend on your Google AI Studio project.
    "gemini_fallback_models": ["gemini-3.5-flash-lite", "gemini-3.8-flash"],
    "gemini_timeout": 20,
    "home_city": "Amritsar",
    "speak_replies": True,
    "speak_actions": False,
    "tts_engine": "edge-tts",
    "edge_voice": "en-GB-RyanNeural",
    "voice_name": "",
    "voice_rate": 0,
    "voice_volume": 100,
    "beeps": True,
    "startup_greeting": True,
    "active_timeout": 15,
    "dictation_timeout": 120,
}

# ---------------- Logging / config ----------------


def log(*parts):
    msg = " ".join(str(p) for p in parts)
    try:
        UI_QUEUE.put_nowait(("log", msg))
    except queue.Full:
        pass
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")
    except Exception:
        pass


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception as e:
            log("Could not read config.json, using defaults:", e)
    else:
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_CONFIG, f, indent=2)
            log("Created config.json - open it to add your Gemini API key.")
        except Exception as e:
            log("Could not create config.json:", e)
    if not cfg.get("gemini_api_key") or str(cfg["gemini_api_key"]).startswith("PASTE"):
        cfg["gemini_api_key"] = os.environ.get("GEMINI_API_KEY", "")
    return cfg


def message_box(text):
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, text, "Voice Assistant", 0x10)
    except Exception:
        log(text)


_mutex = None


def ensure_single_instance():
    global _mutex
    try:
        import ctypes
        _mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "VoiceAssistantSingleInstance")
        return ctypes.windll.kernel32.GetLastError() != 183  # ERROR_ALREADY_EXISTS
    except Exception:
        return True


# ---------------- Shared state ----------------
class State:
    paused = False
    quit = False
    dictating = False
    force_wake = False
    recalibrate = False
    show_search_results = False
    threshold = 350.0
    mic_level = 0.0
    last_screenshot = None
    vision_scanning = False
    current_media = "STANDBY"


STATE = State()
CFG = dict(DEFAULT_CONFIG)
SPEAKER = None
BRAIN = None
TRAY = None
WHISPER = None
audio_q = queue.Queue(maxsize=200)  # bounded: avoids unbounded growth if processing stalls
NOTIFY = queue.Queue()  # messages from timers
UI_QUEUE = queue.Queue(maxsize=1000)  # log/status events for the desktop dashboard
TEXT_COMMAND_Q = queue.Queue()  # commands typed into the dashboard


# ---------------- Text helpers ----------------
def ratio(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def best_match(text, choices, cutoff):
    m = difflib.get_close_matches(text, list(choices), n=1, cutoff=cutoff)
    return m[0] if m else None


def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9 .]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"^(hey computer|computer|please|can you|could you|just)\s+", "", text)
    return text


ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def words_to_number(text):
    total, found = 0, False
    for w in text.split():
        if w in ONES:
            total += ONES[w]
            found = True
        elif w in TENS:
            total += TENS[w]
            found = True
        elif w == "hundred":
            total = max(total, 1) * 100
            found = True
    return total if found else None


def ascii_only(text):
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2014", "-")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def clean_for_speech(text):
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"https?://\S+", "", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------- Apps, sites ----------------
def find_brave():
    for c in (
        r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
        r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe"),
    ):
        if os.path.exists(c):
            return c
    return "brave"


BRAVE = find_brave()

APPS = {
    "brave": BRAVE, "brave browser": BRAVE,
    "chrome": "chrome", "google chrome": "chrome",
    "edge": "msedge", "microsoft edge": "msedge",
    "firefox": "firefox",
    "notepad": "notepad",
    "calculator": "calc",
    "paint": "mspaint",
    "file explorer": "explorer", "explorer": "explorer",
    "settings": "ms-settings:",
    "task manager": "taskmgr",
    "command prompt": "cmd",
    "word": "winword", "excel": "excel", "powerpoint": "powerpnt",
    "spotify": "spotify",
    "vs code": "code", "visual studio code": "code", "code": "code",
}

SITES = {
    "youtube": "youtube.com",
    "gmail": "mail.google.com",
    "google": "google.com",
    "github": "github.com",
    "wikipedia": "wikipedia.org",
    "chatgpt": "chatgpt.com",
    "whatsapp": "web.whatsapp.com",
    "linkedin": "linkedin.com",
    "instagram": "instagram.com",
    "amazon": "amazon.in",
    "flipkart": "flipkart.com",
}

_VOCAB = sorted(set(list(APPS) + list(SITES)))
WHISPER_PROMPT = (
    "Voice commands for a computer. Examples: open brave, open notepad, go to youtube, "
    "set volume to 55, search for weather, switch to chrome, type hello, start typing, "
    "volume up, close window, set a timer for ten minutes, stop listening, exit program. "
    "Names: " + ", ".join(_VOCAB) + "."
)
HOTWORDS = " ".join(_VOCAB)

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.02
SetLogLevel(-1)


def find_key(name, table, cutoff=0.75):
    for k in sorted(table, key=len, reverse=True):
        if re.search(rf"\b{re.escape(k)}\b", name):
            return k
    return best_match(name, table.keys(), cutoff)


def open_url(url):
    webbrowser.open("https://" + url)  # your default browser (Brave)


# ---------------- Tools: these run on your laptop ----------------
def tool(fn):
    """Log every call and never let an exception escape (so Gemini gets a clean message)."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        log(f"  [action] {fn.__name__} {a if a else ''}{k if k else ''}")
        began = time.time()
        try:
            result = str(fn(*a, **k))
            log(f"  [action done] {fn.__name__} in {time.time() - began:.1f}s -> {result[:120]}")
            return result
        except Exception as e:
            log(f"  [action failed] {fn.__name__}: {e}")
            return f"That failed: {e}"
    return wrapper


def _endpoint():
    from ctypes import POINTER, cast

    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    dev = AudioUtilities.GetSpeakers()
    if hasattr(dev, "EndpointVolume"):
        return dev.EndpointVolume
    iface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(iface, POINTER(IAudioEndpointVolume))


@tool
def set_volume(level: int) -> str:
    """Set the laptop's speaker volume to an exact percentage.

    Args:
        level: Volume from 0 to 100.
    """
    level = max(0, min(100, int(level)))
    try:
        ep = _endpoint()
        ep.SetMute(0, None)
        ep.SetMasterVolumeLevelScalar(level / 100.0, None)
    except Exception as e:  # fallback: volume keys (each press is about 2%)
        log("  pycaw unavailable, using keys:", e)
        pyautogui.press("volumedown", presses=50)
        pyautogui.press("volumeup", presses=round(level / 2))
    return f"Volume set to {level} percent."


@tool
def change_volume(amount: int) -> str:
    """Raise or lower the volume by a number of percentage points.

    Args:
        amount: Positive to turn up, negative to turn down (for example 10 or -15).
    """
    try:
        current = round(_endpoint().GetMasterVolumeLevelScalar() * 100)
    except Exception:
        pyautogui.press("volumeup" if amount > 0 else "volumedown", presses=max(1, abs(int(amount)) // 2))
        return "Volume changed."
    new = max(0, min(100, current + int(amount)))
    _endpoint().SetMasterVolumeLevelScalar(new / 100.0, None)
    return f"Volume is now {new} percent."


@tool
def set_mute(muted: bool) -> str:
    """Mute or unmute the speakers.

    Args:
        muted: True to mute, False to unmute.
    """
    try:
        _endpoint().SetMute(1 if muted else 0, None)
    except Exception:
        pyautogui.press("volumemute")
    return "Muted." if muted else "Unmuted."


@tool
def open_app(name: str) -> str:
    """Open an application or a well-known website by name, such as chrome, brave, notepad,
    calculator, settings, spotify or youtube. Falls back to a Start menu search for other apps.

    Args:
        name: The app or site name.
    """
    name = normalize(name)
    site = find_key(name, SITES)
    app = find_key(name, APPS, 0.7)
    if site and not (app and len(app) > len(site)):
        open_url(SITES[site])
        return f"Opened {site}."
    if app:
        target = APPS[app]
        try:
            if target.endswith(":") or os.path.isabs(target):
                os.startfile(target)
            else:
                subprocess.Popen(["cmd", "/c", "start", "", target])
            return f"Opened {app}."
        except Exception as e:
            log("  launch failed, trying Start menu:", e)
    pyautogui.press("win")
    time.sleep(0.5)
    pyautogui.write(ascii_only(name), interval=0.03)
    time.sleep(0.8)
    pyautogui.press("enter")
    return f"Searched the Start menu for {name}."


@tool
def open_website(site: str) -> str:
    """Open a website in the browser by name (youtube, gmail) or address (example.com).

    Args:
        site: Website name or address.
    """
    site = normalize(site).replace(" dot ", ".")
    key = find_key(site, SITES)
    if key and "." not in site:
        open_url(SITES[key])
        return f"Opened {key}."
    site = site.replace(" ", "")
    if "." not in site:
        site += ".com"
    open_url(site)
    return f"Opened {site}."


@tool
def search_web(query: str) -> str:
    """Open browser search results when the user asks to see them.

    Args:
        query: What to search for.
    """
    query = query.strip()
    if not query:
        return "Tell me what you'd like me to search for."
    url = "https://www.google.com/search?" + urllib.parse.urlencode({"q": query})
    webbrowser.open(url)
    return f"I opened browser search results for {query}."


def _strip_html(value):
    value = re.sub(r"<[^>]+>", " ", value or "")
    value = urllib.parse.unquote(value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _independent_search(query, limit=5):
    """Fetch search headlines/snippets without using Gemini's Google Search tool."""
    url = "https://www.bing.com/search?" + urllib.parse.urlencode({"format": "rss", "q": query})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VoiceAssistant/1.0"})
    with urllib.request.urlopen(req, timeout=12) as response:
        payload = response.read()
    root = ET.fromstring(payload)
    results = []
    for item in root.findall(".//item")[:limit]:
        title = _strip_html(item.findtext("title", ""))
        desc = _strip_html(item.findtext("description", ""))
        link = (item.findtext("link", "") or "").strip()
        if title:
            results.append({"title": title, "description": desc, "link": link})
    return results


@tool
def web_lookup(query: str) -> str:
    """Retrieve current web search results independently of Gemini's Google Search quota.
    The caller can summarize these results for a spoken answer. If the user explicitly
    asked to see results, also open the browser search page.

    Args:
        query: The question to look up.
    """
    query = query.strip()
    if not query:
        return "Tell me what you'd like me to look up."
    if getattr(STATE, "show_search_results", False):
        search_web(query)
    try:
        results = _independent_search(query)
        if not results:
            return "The search provider returned no readable results. You can still open browser results by saying 'search and show me' followed by your question."
        lines = [f"Independent web search results for: {query}"]
        for i, item in enumerate(results, 1):
            line = f"{i}. {item['title']}"
            if item['description']:
                line += f" — {item['description']}"
            if item['link']:
                line += f" (Source: {item['link']})"
            lines.append(line)
        return "\n".join(lines)
    except Exception as e:
        log("Independent web search failed:", str(e)[:250])
        return ("I couldn't retrieve search results right now. You can say 'search and show me' "
                "to open the browser search page directly.")


def _http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "VoiceAssistant/1.0 (personal use)"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


WEATHER_CODES = {
    0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "light showers", 81: "showers", 82: "heavy showers", 85: "snow showers", 86: "snow showers",
    95: "a thunderstorm", 96: "a thunderstorm with hail", 99: "a thunderstorm with hail",
}


@tool
def get_weather(city: str = "") -> str:
    """Get the current weather and today's forecast for a city. Leave city empty for the user's home city.

    Args:
        city: City name, or empty for the home city.
    """
    city = (city or "").strip() or CFG.get("home_city", "")
    if not city:
        return "Which city should I check?"
    geo = _http_json("https://geocoding-api.open-meteo.com/v1/search?"
                     + urllib.parse.urlencode({"name": city, "count": 1}))
    places = geo.get("results") or []
    if not places:
        return f"I couldn't find a place called {city}."
    p = places[0]
    w = _http_json("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": p["latitude"], "longitude": p["longitude"], "timezone": "auto", "forecast_days": 1,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
    }))
    cur, day = w["current"], w["daily"]
    desc = WEATHER_CODES.get(cur.get("weather_code"), "unsettled")
    rain = (day.get("precipitation_probability_max") or [None])[0]
    text = (f"In {p['name']} it is {round(cur['temperature_2m'])} degrees Celsius with {desc}, "
            f"feels like {round(cur['apparent_temperature'])}, humidity {round(cur['relative_humidity_2m'])} percent, "
            f"wind {round(cur['wind_speed_10m'])} kilometres per hour. "
            f"Today's high is {round(day['temperature_2m_max'][0])} and low is {round(day['temperature_2m_min'][0])}")
    if rain is not None:
        text += f", with a {round(rain)} percent chance of rain"
    return text + "."


@tool
def wikipedia_lookup(topic: str) -> str:
    """Look up a short factual summary about a person, place, thing or concept from Wikipedia.

    Args:
        topic: What to look up.
    """
    found = _http_json("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": topic, "format": "json", "srlimit": 1}))
    hits = found.get("query", {}).get("search", [])
    if not hits:
        return f"I couldn't find anything about {topic}."
    title = hits[0]["title"]
    page = _http_json("https://en.wikipedia.org/api/rest_v1/page/summary/"
                      + urllib.parse.quote(title.replace(" ", "_")))
    extract = page.get("extract", "")
    sentences = re.split(r"(?<=[.!?])\s+", extract)
    return f"{title}: " + " ".join(sentences[:3])


@tool
def switch_to_window(name: str) -> str:
    """Bring an already open window to the front by part of its title (for example chrome, notepad).

    Args:
        name: Part of the app or window name.
    """
    name = normalize(name)
    wins = [w for w in gw.getAllWindows() if w.title.strip()]
    target = next((w for w in wins if name in w.title.lower()), None)
    if target is None:
        best, score = None, 0.0
        for w in wins:
            for word in re.findall(r"[a-z0-9]+", w.title.lower()):
                s = ratio(name, word)
                if s > score:
                    best, score = w, s
        if best and score >= 0.75:
            target = best
    if target is None:
        return f"I couldn't find an open window like {name}."
    if target.isMinimized:
        target.restore()
    target.activate()
    return f"Switched to {target.title}."


@tool
def list_open_windows() -> str:
    """List the titles of the windows currently open."""
    titles = []
    for w in gw.getAllWindows():
        t = w.title.strip()
        if t and t not in titles:
            titles.append(t)
    return "; ".join(titles[:15]) or "No windows found."


def _lock():
    subprocess.Popen("rundll32.exe user32.dll,LockWorkStation")


ACTIONS = {
    "switch_app": lambda: pyautogui.hotkey("alt", "tab"),
    "close_window": lambda: pyautogui.hotkey("alt", "f4"),
    "new_tab": lambda: pyautogui.hotkey("ctrl", "t"),
    "close_tab": lambda: pyautogui.hotkey("ctrl", "w"),
    "minimize": lambda: pyautogui.hotkey("win", "down"),
    "maximize": lambda: pyautogui.hotkey("win", "up"),
    "show_desktop": lambda: pyautogui.hotkey("win", "d"),
    "screenshot": lambda: pyautogui.hotkey("win", "shift", "s"),
    "play_pause": lambda: pyautogui.press("playpause"),
    "next_track": lambda: pyautogui.press("nexttrack"),
    "previous_track": lambda: pyautogui.press("prevtrack"),
    "scroll_up": lambda: pyautogui.scroll(600),
    "scroll_down": lambda: pyautogui.scroll(-600),
    "lock_screen": _lock,
}


@tool
def system_action(action: str) -> str:
    """Do a common system or window action.

    Args:
        action: One of switch_app, close_window, new_tab, close_tab, minimize, maximize,
            show_desktop, screenshot, play_pause, next_track, previous_track, scroll_up,
            scroll_down, lock_screen.
    """
    fn = ACTIONS.get(action)
    if not fn:
        return "Unknown action. Allowed: " + ", ".join(ACTIONS)
    fn()
    return f"Done: {action.replace('_', ' ')}."


@tool
def type_text(text: str) -> str:
    """Type text into whatever window currently has focus, as if on the keyboard.

    Args:
        text: The text to type.
    """
    pyautogui.write(ascii_only(text), interval=0.005)
    return "Typed it."


@tool
def start_dictation() -> str:
    """Start voice typing mode: everything the user says next is typed into the focused window
    until they say 'stop typing'."""
    STATE.dictating = True
    if TRAY:
        TRAY.set_state("typing", "Typing by voice")
    return "Typing mode is on. Say stop typing to finish."


@tool
def get_datetime() -> str:
    """Get the current local date and time."""
    return time.strftime("%A, %d %B %Y, %I:%M %p")


@tool
def set_timer(seconds: int, label: str = "") -> str:
    """Set a countdown timer that announces itself out loud when it finishes.

    Args:
        seconds: Length of the timer in seconds.
        label: Optional name for the timer.
    """
    seconds = max(1, int(seconds))
    name = f"{label} timer" if label else "timer"
    t = threading.Timer(seconds, lambda: NOTIFY.put(f"Your {name} is done."))
    t.daemon = True
    t.start()
    return f"Timer set for {seconds} seconds."


@tool
def set_brightness(level: int) -> str:
    """Set the built-in display brightness to a percentage from 0 to 100.

    Args:
        level: Brightness percentage from 0 to 100.
    """
    level = max(0, min(100, int(level)))
    try:
        import screen_brightness_control as sbc
        sbc.set_brightness(level)
        return f"Screen brightness set to {level} percent."
    except ImportError:
        return "Brightness control needs the optional screen-brightness-control package. Install it with pip, then restart the assistant."
    except Exception as e:
        log("Brightness control failed:", e)
        return "I couldn't change brightness. This display may not support software brightness control."


@tool
def change_brightness(amount: int) -> str:
    """Raise or lower screen brightness by percentage points.

    Args:
        amount: Positive to brighten, negative to dim.
    """
    try:
        import screen_brightness_control as sbc
        values = sbc.get_brightness()
        current = int(values[0] if isinstance(values, list) else values)
        level = max(0, min(100, current + int(amount)))
        sbc.set_brightness(level)
        return f"Screen brightness is now {level} percent."
    except ImportError:
        return "Brightness control needs the optional screen-brightness-control package. Install it with pip, then restart the assistant."
    except Exception as e:
        log("Brightness control failed:", e)
        return "I couldn't change brightness. This display may not support software brightness control."


@tool
def get_battery_status() -> str:
    """Report the Windows laptop battery percentage and charging state."""
    try:
        import ctypes
        from ctypes import wintypes

        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", wintypes.BYTE),
                ("BatteryFlag", wintypes.BYTE),
                ("BatteryLifePercent", wintypes.BYTE),
                ("SystemStatusFlag", wintypes.BYTE),
                ("BatteryLifeTime", wintypes.DWORD),
                ("BatteryFullLifeTime", wintypes.DWORD),
            ]

        status = SYSTEM_POWER_STATUS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return "Windows couldn't read the battery status."
        pct = status.BatteryLifePercent
        if pct == 255:
            return "Windows isn't reporting a battery percentage."
        if status.ACLineStatus == 1:
            state = "plugged in and charging or on AC power"
        elif status.ACLineStatus == 0:
            state = "running on battery"
        else:
            state = "power connection unknown"
        return f"Battery is at {pct} percent and {state}."
    except Exception as e:
        log("Battery status failed:", e)
        return "I couldn't read the battery status."


@tool
def media_control(action: str) -> str:
    """Control media playback on your laptop (play, pause, skip, previous, stop).

    Args:
        action: One of 'play', 'pause', 'play_pause', 'next', 'previous', 'stop'.
    """
    act = action.lower().strip()
    if act in ("play", "pause", "play_pause", "toggle"):
        pyautogui.press("playpause")
        return "Media playback toggled."
    elif act in ("next", "next_track", "skip"):
        pyautogui.press("nexttrack")
        return "Skipped to the next track."
    elif act in ("previous", "prev", "prev_track", "back"):
        pyautogui.press("prevtrack")
        return "Returned to previous track."
    elif act == "stop":
        pyautogui.press("stop")
        return "Media playback stopped."
    return "Media control updated."


@tool
def play_youtube(query: str) -> str:
    """Search and play a video or music track on YouTube.

    Args:
        query: Song name, artist, video title, or search query.
    """
    clean_q = re.sub(r"^(play|watch|put on|listen to)\s+", "", query, flags=re.IGNORECASE)
    clean_q = re.sub(r"\s+(on youtube|in youtube)$", "", clean_q, flags=re.IGNORECASE).strip()
    encoded = urllib.parse.quote_plus(clean_q)
    url = f"https://www.youtube.com/results?search_query={encoded}"
    open_url(url)
    return f"Playing {clean_q} on YouTube."


@tool
def inspect_screen(query: str = "What is on my screen?") -> str:
    """Capture a screenshot of your screen and use Gemini vision to see and analyze what is visible.

    Args:
        query: Specific question or instruction about the current screen (e.g. 'What is on my screen?', 'Read this error', 'Summarize this page').
    """
    if not BRAIN or not BRAIN.enabled:
        return "I need an active Gemini connection to inspect your screen."
    try:
        from PIL import ImageGrab
        screenshot = ImageGrab.grab()
        try:
            thumb = screenshot.copy()
            thumb.thumbnail((210, 100))
            STATE.last_screenshot = thumb
            STATE.vision_scanning = True
        except Exception:
            pass
        max_dim = 1280
        if screenshot.width > max_dim or screenshot.height > max_dim:
            screenshot.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        screenshot.save(buf, format="JPEG", quality=80)
        img_bytes = buf.getvalue()

        t = BRAIN.types
        prompt = (
            f"The user is asking: '{query}'.\n"
            "Analyze this screenshot of the user's computer screen and answer their question directly, "
            "warmly and concisely in 1-2 spoken sentences."
        )
        response = BRAIN.client.models.generate_content(
            model=BRAIN.active_model,
            contents=[
                t.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                prompt
            ]
        )
        if response and response.text:
            return response.text.strip()
        return "I looked at your screen, but could not discern anything clearly."
    except Exception as e:
        log("Screen inspection error:", e)
        return f"I had trouble looking at your screen: {e}"


TOOLS = [set_volume, change_volume, set_mute, open_app, open_website, search_web, web_lookup,
         switch_to_window, list_open_windows, system_action, type_text, start_dictation,
         get_datetime, set_timer, get_weather, wikipedia_lookup,
         set_brightness, change_brightness, get_battery_status,
         inspect_screen, play_youtube, media_control]


# ---------------- Offline command understanding ----------------
PHRASES = {
    "volume up": lambda: change_volume(10),
    "louder": lambda: change_volume(10),
    "volume down": lambda: change_volume(-10),
    "quieter": lambda: change_volume(-10),
    "mute": lambda: set_mute(True),
    "unmute": lambda: set_mute(False),
    "switch app": lambda: system_action("switch_app"),
    "switch window": lambda: system_action("switch_app"),
    "next window": lambda: system_action("switch_app"),
    "close window": lambda: system_action("close_window"),
    "new tab": lambda: system_action("new_tab"),
    "close tab": lambda: system_action("close_tab"),
    "minimize": lambda: system_action("minimize"),
    "maximize": lambda: system_action("maximize"),
    "show desktop": lambda: system_action("show_desktop"),
    "play": lambda: system_action("play_pause"),
    "pause": lambda: system_action("play_pause"),
    "play music": lambda: media_control("play_pause"),
    "pause music": lambda: media_control("play_pause"),
    "resume music": lambda: media_control("play_pause"),
    "next song": lambda: media_control("next"),
    "next track": lambda: media_control("next"),
    "skip song": lambda: media_control("next"),
    "skip track": lambda: media_control("next"),
    "previous song": lambda: media_control("previous"),
    "what's on my screen": lambda: inspect_screen("What is on my screen?"),
    "what is on my screen": lambda: inspect_screen("What is on my screen?"),
    "look at my screen": lambda: inspect_screen("What is on my screen?"),
    "check my screen": lambda: inspect_screen("What is on my screen?"),
    "next song": lambda: system_action("next_track"),
    "next track": lambda: system_action("next_track"),
    "previous song": lambda: system_action("previous_track"),
    "scroll down": lambda: system_action("scroll_down"),
    "scroll up": lambda: system_action("scroll_up"),
    "screenshot": lambda: system_action("screenshot"),
    "take screenshot": lambda: system_action("screenshot"),
    "lock computer": lambda: system_action("lock_screen"),
    "lock screen": lambda: system_action("lock_screen"),
    "start typing": start_dictation,
    "start dictation": start_dictation,
}

PREFIX_COMMANDS = [
    ("search for", search_web),
    ("switch to", switch_to_window),
    ("go to", open_website),
    ("search", search_web),
    ("google", search_web),
    ("type", type_text),
    ("launch", open_app),
    ("open", open_app),
    ("start", open_app),
]
LAUNCHERS = {"launch", "open", "start"}


def match_phrase(text):
    if text in PHRASES:
        return text
    return best_match(text, [p for p in PHRASES if len(p) > 5], 0.82)


def is_phrase(text, phrase):
    return phrase in text or ratio(text, phrase) >= 0.75


def parse_volume(text):
    """'set volume to 55', 'volume 67', 'raise the volume by 10' ... -> message or None."""
    if "volume" not in text:
        return None
    tail = text.split("volume", 1)[1]
    m = re.search(r"\d{1,3}", tail)
    n = int(m.group()) if m else words_to_number(tail)
    if n is None:
        return None
    if re.search(r"\bby\b", tail):
        down = re.search(r"\b(down|decrease|lower|reduce|quieter)\b", text)
        return change_volume(-n if down else n)
    if n > 100:
        return None
    return set_volume(n)



def _find_named_target(text, table):
    """Find the first mentioned target, preferring the longest alias at that position."""
    matches = []
    for key in table:
        match = re.search(rf"\b{re.escape(key)}\b", text)
        if match:
            matches.append((match.start(), -len(key), key))
    return min(matches)[2] if matches else None


def handle_natural_local(raw, text):
    """Interpret common command intents locally, without calling Gemini.

    This deliberately recognizes intent patterns and entities rather than requiring
    one exact sentence. Uncertain or unsupported requests fall through to Gemini.
    Returns (handled, message).
    """
    # Screen and vision requests
    if re.search(r"\b(what('s| is) on my screen|look at my screen|describe my screen|check my screen|inspect my screen)\b", text):
        return True, inspect_screen("What is on my screen?")

    # Media and YouTube play requests
    yt_match = re.search(r"^(?:play|put on|listen to)\s+(.+?)(?:\s+on youtube)?$", text)
    if yt_match and not text.startswith("play game") and text not in ("play", "play music"):
        return True, play_youtube(yt_match.group(1))

    # Conversational ways to adjust volume. Exact percentages still use parse_volume().
    if re.search(r"\b(turn it up|turn that up|turn the volume up|volume up|make it louder|a little louder|increase the sound|raise the sound|can't hear anything|cannot hear anything)\b", text):
        return True, change_volume(10)
    if re.search(r"\b(turn it down|turn that down|turn the volume down|volume down|make it quieter|make it softer|lower the sound|reduce the sound|too loud)\b", text):
        return True, change_volume(-10)
    if re.search(r"\b(mute the sound|silence the computer|silence my computer|mute my computer)\b", text):
        return True, set_mute(True)
    if re.search(r"\b(unmute the sound|turn sound back on|restore the sound)\b", text):
        return True, set_mute(False)

    # Brightness: exact percentage or natural up/down phrasing.
    brightness_context = re.search(r"\b(brightness|bright|dimmer|dim|darken|screen is too bright|blinding)\b", text)
    if brightness_context:
        num_match = re.search(r"\b(\d{1,3})\s*(?:percent|per cent|%)?\b", text)
        num = int(num_match.group(1)) if num_match else None
        if num is None and ("set" in text or "to" in text or "brightness" in text):
            num = words_to_number(text)
        if num is not None and ("set" in text or re.search(r"\bto\b", text)):
            return True, set_brightness(num)
        if re.search(r"\b(brighter|brighten|increase|raise|turn up|higher|more bright)\b", text):
            return True, change_brightness(10)
        if re.search(r"\b(dimmer|dim|darken|decrease|lower|reduce|turn down|less bright|too bright|blinding)\b", text):
            return True, change_brightness(-10)

    # Battery and time are local and do not need a model call.
    if re.search(r"\b(battery|charge level|how much charge)\b", text) and not text.startswith(("how do i", "how can i")):
        return True, get_battery_status()
    if re.search(r"\b(what time is it|current time|what's the time|what is the time|today's date|what date is it)\b", text):
        return True, get_datetime()

    # Timer phrasing such as "set a timer for ten minutes" or "timer 30 seconds".
    timer_match = re.search(r"\b(?:set\s+(?:a\s+)?timer|start\s+(?:a\s+)?timer|timer)\s*(?:for\s+)?(.+?)\s+(seconds?|minutes?|hours?)\b", text)
    if timer_match:
        amount_text, unit = timer_match.group(1).strip(), timer_match.group(2)
        number_match = re.search(r"\d+", amount_text)
        amount = int(number_match.group()) if number_match else words_to_number(amount_text)
        if amount and amount > 0:
            multiplier = 3600 if unit.startswith("hour") else 60 if unit.startswith("minute") else 1
            return True, set_timer(amount * multiplier, "")

    # Natural launch phrases, resolved against known app/site names.
    launch_intent = re.search(
        r"^(?:(?:i want to|i need to|i'd like to|i would like to|let me)\s+)?"
        r"(open|start|launch|run|load|use|bring up|pull up|fire up|boot up|switch to|get)\b", text
    )
    # Resolve the target after the action verb, so unrelated app names elsewhere in
    # a sentence don't win over the actual requested target.
    target_text = text[launch_intent.end():] if launch_intent else ""
    app_target = _find_named_target(target_text, APPS) if launch_intent else None
    site_target = _find_named_target(target_text, SITES) if launch_intent else None
    if app_target or site_target:
        # Avoid turning recommendations/questions about an app into an action.
        is_question_about_choice = text.startswith(("what ", "which ", "should i", "can you recommend", "recommend "))
        if launch_intent and not is_question_about_choice:
            if site_target and (not app_target or len(site_target) >= len(app_target)):
                return True, open_website(site_target)
            return True, open_app(app_target)

    # Common indirect ways of asking to open the default browser.
    browser_wanted = any(phrase in text for phrase in (
        "my browser", "the browser", "web browser", "internet browser"
    ))
    if browser_wanted and not text.startswith(("what ", "which ", "recommend ")) and re.search(
        r"\b(open|start|launch|run|bring up|pull up|use|need|want|get)\b", text
    ):
        return True, open_app("brave")

    return False, None

def handle_offline(raw):
    """Returns (status, message). status: 'sleep' | 'quit' | 'done' | None (not understood)."""
    text = normalize(raw)
    log(f"Heard: {raw!r}  ->  {text!r}")
    if not text:
        return "done", None

    # Option C: explicit "search and show me ..." always opens the browser.
    show_match = re.match(r"^(?:search and show me|show me search results for|search and display|look up and show me)\s+(.+)$", text)
    if show_match:
        return "done", search_web(show_match.group(1).strip())

    # Current-information questions should be answered via web_lookup (voice-first),
    # not accidentally intercepted by the generic "search for" browser command.
    current_info = re.search(r"\b(latest|current|currently|today|right now|breaking|news|what is happening|what's happening|what is the state of|current state of|recent developments|live score|latest price)\b", text)
    asks_for_search = text.startswith(("search for ", "search ", "google "))
    if current_info and not asks_for_search:
        return None, None

    if is_phrase(text, CFG["exit_phrase"]) or text in ("quit assistant", "goodbye"):
        return "quit", None
    if is_phrase(text, CFG["sleep_phrase"]) or text in ("go to sleep", "stop listing"):
        return "sleep", None

    handled, local_message = handle_natural_local(raw, text)
    if handled:
        return "done", local_message

    msg = parse_volume(text)
    if msg:
        return "done", msg

    m = match_phrase(text)
    if m:
        return "done", PHRASES[m]()

    words = text.split()
    for prefix, action in PREFIX_COMMANDS:
        n = len(prefix.split())
        if len(words) > n:
            head = " ".join(words[:n])
            if head == prefix or ratio(head, prefix) >= 0.78:
                arg = " ".join(words[n:]).strip()
                if not arg:
                    continue
                if prefix in ("search for", "search", "google"):
                    clean_arg = re.sub(r"^(for|it|that|this)\s+", "", arg).strip()
                    clean_arg = re.sub(r"\s+(online|for me|it online)$", "", clean_arg).strip()
                    if clean_arg in ("it", "that", "this", "it online", "online", ""):
                        # Fall through to Gemini to understand contextual reference
                        break
                    arg = clean_arg
                if prefix in LAUNCHERS:
                    known = find_key(arg, SITES) or find_key(arg, APPS, 0.7)
                    # unknown thing + Gemini available -> let Gemini decide ("start a timer...")
                    if not known and (BRAIN and BRAIN.enabled or len(arg.split()) > 3):
                        break
                return "done", action(arg)

    if not (BRAIN and BRAIN.enabled) and len(words) <= 3:
        for table in (SITES, APPS):
            for k in sorted(table, key=len, reverse=True):
                if re.search(rf"\b{re.escape(k)}\b", text):
                    return "done", open_app(k)
    return None, None


def handle_dictation(raw):
    text = normalize(raw)
    if text and (is_phrase(text, "stop typing") or is_phrase(text, "stop dictation")
                 or text == "end dictation"):
        STATE.dictating = False
        beep(False)
        log("Typing mode off.")
        return None
    if text in ("new line", "newline"):
        pyautogui.press("enter")
    elif text == "new paragraph":
        pyautogui.press("enter", presses=2)
    elif text in ("delete that", "undo that", "undo"):
        pyautogui.hotkey("ctrl", "z")
    else:
        pyautogui.write(ascii_only(raw.strip()) + " ", interval=0.005)
        log(f"  [typed] {raw.strip()}")
    return None


# ---------------- Gemini brain ----------------
class Brain:
    """Gemini client with bounded retries and model fallback.

    Fallback is best-effort: models can share project-level limits, and each model
    must support the requested tool (for example Google Search) and be enabled for
    the user's project.
    """
    def __init__(self, cfg):
        self.enabled = False
        self.turns = 0
        self.last_used = time.time()
        self.model = str(cfg.get("gemini_model", "gemini-3.1-flash-lite")).strip()
        raw_fallbacks = cfg.get("gemini_fallback_models", [])
        if isinstance(raw_fallbacks, str):
            raw_fallbacks = [x.strip() for x in raw_fallbacks.split(",") if x.strip()]
        self.models = list(dict.fromkeys([m for m in [self.model, *raw_fallbacks] if m]))
        self.active_model = self.model
        key = cfg.get("gemini_api_key", "")
        if not cfg.get("use_gemini") or not key:
            log("Gemini is OFF (no API key or disabled) - offline commands only.")
            return
        try:
            from google import genai
            from google.genai import types
            self.types = types
            self.client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=int(cfg.get("gemini_timeout", 20)) * 1000),
            )
            now_str = datetime.now().strftime("%A, %d %B %Y, %I:%M %p")
            self.system = (
                f"You are {cfg.get('assistant_name', 'Jarvis')}, a voice assistant living on the user's Windows laptop. "
                f"{cfg['personality']}\n"
                f"The current real-world date and time on this laptop is {now_str}. Remember that the year is {datetime.now().year}.\n"
                "Your replies are spoken aloud, so keep them to one or two short sentences of plain text: "
                "no markdown, no lists, no emojis.\n"
                "Use your tools to control the computer whenever the user asks for an action. "
                "Only say an action is done if the tool result says it worked.\n"
                "For inspecting the user's screen or answering questions about what is currently on screen, call inspect_screen. "
                "For playing music or YouTube videos, call play_youtube. For controlling media playback, call media_control.\n"
                "For weather call get_weather. For facts about people, places or things, call wikipedia_lookup. "
                "Use web_lookup for breaking news, live scores, prices, or other current information. It returns independently retrieved web headlines/snippets; summarize only what those results support. If the user says “search and show me”, the browser will also open.\n"
                "For ordinary computer actions, use the available local tools instead of giving instructions. "
                "Never claim a tool succeeded if it returned an error.\n"
                "If a request is unclear, ask one short question. "
                "Before sending messages, posting online, deleting files, or performing consequential actions, "
                "ask for confirmation. Do not claim to send a message unless a dedicated sending tool exists.\n"
                "You cannot shut down, restart or delete anything; say so politely if asked."
            )
            self.chat = None
            self._new_chat(self.model)
            self.enabled = True
            log("Gemini is ON. Model order:", " -> ".join(self.models))
        except Exception as e:
            log("Gemini setup failed:", e)

    def _new_chat(self, model=None):
        selected = model or self.model
        t = self.types
        self.chat = self.client.chats.create(
            model=selected,
            config=t.GenerateContentConfig(system_instruction=self.system, tools=TOOLS),
        )
        self.active_model = selected
        self.turns = 0

    @staticmethod
    def _is_fallback_error(exc):
        m = str(exc).lower()
        return any(term in m for term in (
            "429", "resource_exhausted", "quota", "rate limit", "rate_limit",
            "503", "service unavailable", "overloaded", "high demand",
            "timed out", "timeout", "deadline", "404", "not found",
            "model not found", "not supported", "unavailable",
        ))

    @staticmethod
    def _friendly_error(exc):
        msg = str(exc)
        low = msg.lower()
        if "timed out" in low or "timeout" in low or "deadline" in low:
            return "Gemini is taking too long right now. Please try again."
        if "503" in msg or "unavailable" in low or "overloaded" in low or "high demand" in low:
            return "The online AI service is busy right now. Please try again in a moment."
        if "429" in msg or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
            return "I've reached the available online quota across my configured models. Basic commands still work."
        if "404" in msg or "model not found" in low or "not found" in low:
            return "None of my configured models could handle that request. Check the model names in config.json."
        if "api key" in low or "401" in msg or "403" in msg:
            return "My online API key or project access doesn't seem to work."
        return "I couldn't reach my online brain just now."

    def _ordered_models(self):
        # Keep using a working fallback for the session rather than hammering an exhausted primary.
        return [self.active_model] + [m for m in self.models if m != self.active_model]

    def _send(self, text):
        delays = [1.0, 2.0]
        for attempt in range(3):
            try:
                return self.chat.send_message(text)
            except Exception as e:
                m = str(e).lower()
                busy = any(term in m for term in ("503", "unavailable", "overloaded", "high demand"))
                if busy and attempt < 2:
                    log(f"  [gemini:{self.active_model}] busy, retrying in {delays[attempt]:g}s...")
                    time.sleep(delays[attempt])
                    continue
                raise

    def ask(self, text):
        if time.time() - self.last_used > 600 or self.turns > 40:
            self._new_chat(self.model)
        started = time.time()
        log("  [gemini] asking...")
        models = self._ordered_models()
        last_error = None
        for index, model in enumerate(models):
            try:
                if self.chat is None or self.active_model != model:
                    self._new_chat(model)
                resp = self._send(text)
                self.turns += 1
                self.last_used = time.time()
                log(f"  [gemini:{model}] answered in {time.time() - started:.1f}s")
                return (resp.text or "").strip()
            except Exception as e:
                last_error = e
                log(f"  [gemini:{model}] failed:", str(e)[:300])
                if index < len(models) - 1 and self._is_fallback_error(e):
                    log(f"  [gemini] trying fallback model {models[index + 1]}")
                    continue
                break
        try:
            self._new_chat(self.model)
        except Exception:
            pass
        return self._friendly_error(last_error or RuntimeError("Unknown Gemini error"))

    def lookup_online(self, query):
        """Perform a search-grounded answer, falling back across configured models."""
        t = self.types
        models = self._ordered_models()
        last_error = None
        for index, model in enumerate(models):
            try:
                started = time.time()
                resp = self.client.models.generate_content(
                    model=model,
                    contents="Using current web information, answer in at most three short sentences: " + query,
                    config=t.GenerateContentConfig(tools=[t.Tool(google_search=t.GoogleSearch())]),
                )
                self.active_model = model
                self.last_used = time.time()
                log(f"  [search:{model}] answered in {time.time() - started:.1f}s")
                return (resp.text or "I couldn't find anything useful.").strip()
            except Exception as e:
                last_error = e
                log(f"  [search:{model}] failed:", str(e)[:250])
                if index < len(models) - 1 and self._is_fallback_error(e):
                    log(f"  [search] trying fallback model {models[index + 1]}")
                    continue
                raise
        if last_error:
            raise last_error
        return "I couldn't find anything useful."


def list_models():
    cfg = load_config()
    if not cfg.get("gemini_api_key"):
        print("Put your Gemini API key in config.json first.")
        return
    from google import genai
    client = genai.Client(api_key=cfg["gemini_api_key"])
    print("Models that support generateContent:")
    for m in client.models.list():
        if "generateContent" in (getattr(m, "supported_actions", None) or []):
            print(" ", m.name.replace("models/", ""))


def test_gemini():
    """python assistant.py --test-gemini [model-name]  -> times plain and web-search calls."""
    cfg = load_config()
    if not cfg.get("gemini_api_key"):
        print("Put your Gemini API key in config.json first.")
        return
    from google import genai
    from google.genai import types
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0] if args else cfg["gemini_model"]
    client = genai.Client(api_key=cfg["gemini_api_key"],
                          http_options=types.HttpOptions(timeout=90000))
    print(f"Testing model: {model}\n")
    tests = [
        ("Plain question", "Say hello in five words.", None),
        ("With Google Search", "What is the weather in Delhi today? One short sentence.",
         types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])),
    ]
    for label, prompt, conf in tests:
        t0 = time.time()
        try:
            r = client.models.generate_content(model=model, contents=prompt, config=conf)
            print(f"{label}: {time.time() - t0:.1f}s -> {(r.text or '').strip()[:150]}")
        except Exception as e:
            print(f"{label}: FAILED after {time.time() - t0:.1f}s -> {str(e)[:300]}")
        print()


# ---------------- Voice output ----------------
def beep(high=True):
    if CFG.get("beeps"):
        try:
            winsound.Beep(1200 if high else 600, 150)
        except Exception:
            pass


class Speaker:
    def __init__(self, cfg):
        self.enabled = False
        self.sapi_voice = None
        self.cfg = cfg
        self.tts_engine = cfg.get("tts_engine", "edge-tts").lower()
        self.edge_voice = cfg.get("edge_voice", "en-GB-RyanNeural")
        if not cfg.get("speak_replies"):
            return

        # Initialize Windows SAPI as reliable fallback / primary
        try:
            import comtypes.client
            self.sapi_voice = comtypes.client.CreateObject("SAPI.SpVoice")
            voices = self.sapi_voice.GetVoices()
            names = [voices.Item(i).GetDescription() for i in range(voices.Count)]
            log("Installed Windows SAPI voices:", " | ".join(names))
            want = cfg.get("voice_name", "").lower()
            if want:
                for i, n in enumerate(names):
                    if want in n.lower():
                        self.sapi_voice.Voice = voices.Item(i)
                        break
            self.sapi_voice.Rate = int(cfg.get("voice_rate", 0))
            self.sapi_voice.Volume = int(cfg.get("voice_volume", 100))
        except Exception as e:
            log("Windows SAPI setup notice:", e)

        # Check edge-tts availability
        self.edge_available = False
        try:
            import edge_tts
            self.edge_available = True
            log(f"Realistic Neural Voice (Edge-TTS) enabled: {self.edge_voice}")
        except Exception as e:
            log("Edge-TTS unavailable, will use SAPI:", e)

        self.enabled = bool(self.edge_available or self.sapi_voice)

    def _play_mp3(self, filepath):
        alias = f"jarvis_tts_{int(time.time()*1000)}"
        mci = ctypes.windll.winmm.mciSendStringW
        res = mci(f'open "{filepath}" type mpegvideo alias {alias}', None, 0, 0)
        if res == 0:
            mci(f'play {alias} wait', None, 0, 0)
            mci(f'close {alias}', None, 0, 0)
            return True
        return False

    def _speak_edge(self, text):
        if not self.edge_available:
            return False
        try:
            import edge_tts
            temp_dir = os.path.join(APP_DIR, "_tts_cache")
            os.makedirs(temp_dir, exist_ok=True)
            temp_file = os.path.join(temp_dir, f"speech_{int(time.time()*1000)}.mp3")

            async def _run_tts():
                comm = edge_tts.Communicate(text, self.edge_voice)
                await comm.save(temp_file)

            asyncio.run(_run_tts())

            if os.path.exists(temp_file) and os.path.getsize(temp_file) > 0:
                ok = self._play_mp3(temp_file)
                try:
                    os.remove(temp_file)
                except Exception:
                    pass
                return ok
        except Exception as e:
            log("Edge-TTS speech notice:", e)
        return False

    def say(self, text):
        text = clean_for_speech(text)
        if not text:
            return
        log("Assistant:", text)
        if not self.enabled:
            return

        spoken = False
        if self.tts_engine == "edge-tts":
            spoken = self._speak_edge(text)

        # Fallback to SAPI if edge-tts failed or wasn't chosen
        if not spoken and self.sapi_voice:
            try:
                self.sapi_voice.Speak(text)
                spoken = True
            except Exception as e:
                log("SAPI speech failed:", e)

        time.sleep(0.2)
        flush_queue()  # don't hear ourselves


def say(text):
    if SPEAKER:
        SPEAKER.say(text)
    else:
        log("Assistant:", text)


def drain_notifications():
    while True:
        try:
            msg = NOTIFY.get_nowait()
        except queue.Empty:
            return
        beep(True)
        say(msg)


# ---------------- Tray icon ----------------
COLORS = {
    "loading": (230, 180, 40), "sleeping": (70, 110, 170), "listening": (60, 180, 90),
    "thinking": (240, 140, 40), "typing": (150, 90, 200), "paused": (120, 120, 120),
}


def draw_icon(color, size=64):
    from PIL import Image, ImageDraw
    s = size / 64.0
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((2 * s, 2 * s, 62 * s, 62 * s), fill=tuple(color) + (255,))
    white = (255, 255, 255, 255)
    w = max(2, int(3 * s))
    d.rounded_rectangle((25 * s, 14 * s, 39 * s, 36 * s), radius=7 * s, fill=white)
    d.arc((19 * s, 22 * s, 45 * s, 46 * s), 0, 180, fill=white, width=w)
    d.line((32 * s, 46 * s, 32 * s, 53 * s), fill=white, width=w)
    d.line((24 * s, 53 * s, 40 * s, 53 * s), fill=white, width=w)
    return img


class Tray:
    def __init__(self):
        self.icon = None
        self.status = "starting"
        try:
            import pystray
            self.images = {k: draw_icon(c) for k, c in COLORS.items()}
            menu = pystray.Menu(
                pystray.MenuItem(lambda item: f"Status: {self.status}", lambda i, it: None, enabled=False),
                pystray.MenuItem("Listen now", self._listen),
                pystray.MenuItem(lambda item: "Resume" if STATE.paused else "Pause", self._pause),
                pystray.MenuItem("Recalibrate microphone", self._recal),
                pystray.MenuItem("Open log", self._open_log),
                pystray.MenuItem("Quit", self._quit),
            )
            self.icon = pystray.Icon("voice_assistant", self.images["loading"], "Voice Assistant", menu)
            self.icon.run_detached()
        except Exception as e:
            log("Tray icon unavailable:", e)
            self.icon = None

    def set_state(self, state, text=None):
        self.status = text or state
        try:
            UI_QUEUE.put_nowait(("status", self.status))
        except queue.Full:
            pass
        if self.icon:
            try:
                self.icon.icon = self.images[state]
                self.icon.title = f"Voice Assistant - {self.status}"
            except Exception:
                pass

    def _listen(self, icon, item):
        STATE.force_wake = True

    def _pause(self, icon, item):
        STATE.paused = not STATE.paused
        self.set_state("paused" if STATE.paused else "sleeping")

    def _recal(self, icon, item):
        STATE.recalibrate = True

    def _open_log(self, icon, item):
        try:
            os.startfile(LOG_PATH)
        except Exception:
            pass

    def _quit(self, icon, item):
        STATE.quit = True
        try:
            icon.stop()
        except Exception:
            pass

    def stop(self):
        if self.icon:
            try:
                self.icon.stop()
            except Exception:
                pass


# ---------------- Audio ----------------
def audio_callback(indata, frames, t, status):
    # Keep the audio callback non-blocking. If processing falls behind, discard the
    # oldest chunk so the assistant stays responsive instead of growing memory use.
    chunk = bytes(indata)
    try:
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
        val = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
        norm = min(1.0, val / 2500.0)
        STATE.mic_level = 0.65 * STATE.mic_level + 0.35 * norm
    except Exception:
        pass
    try:
        audio_q.put_nowait(chunk)
    except queue.Full:
        try:
            audio_q.get_nowait()
        except queue.Empty:
            pass
        try:
            audio_q.put_nowait(chunk)
        except queue.Full:
            pass
    if status:
        # Audio status can be frequent; log only exceptional stream warnings.
        log("Audio input warning:", status)


def flush_queue():
    with audio_q.mutex:
        audio_q.queue.clear()


def get_audio(timeout=0.2):
    try:
        return audio_q.get(timeout=timeout)
    except queue.Empty:
        return None


def rms(data):
    x = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def calibrate(seconds=1.0):
    log("Calibrating microphone, stay quiet for a second...")
    flush_queue()
    levels = []
    deadline = time.time() + seconds + 2
    while len(levels) < int(seconds * SAMPLE_RATE / BLOCK) and time.time() < deadline:
        d = get_audio()
        if d is not None:
            levels.append(rms(d))
    ambient = float(np.mean(levels)) if levels else 0.0
    STATE.threshold = CFG.get("threshold_override") or max(350.0, ambient * 3)
    log(f"Mic threshold: {STATE.threshold:.0f}")


def wait_for_wake(wake_rec):
    wake_rec.Reset()
    flush_queue()
    TRAY.set_state("paused" if STATE.paused else "sleeping")
    while not STATE.quit:
        drain_notifications()
        if STATE.recalibrate:
            STATE.recalibrate = False
            calibrate()
            wake_rec.Reset()
        if STATE.force_wake:
            STATE.force_wake = False
            return True
        if not TEXT_COMMAND_Q.empty():
            return True
        data = get_audio()
        if data is None:
            continue
        if STATE.paused:
            wake_rec.Reset()
            continue
        if wake_rec.AcceptWaveform(data):
            text = json.loads(wake_rec.Result()).get("text", "")
            if CFG["wake_phrase"] in text:
                return True
    return False


def record_utterance(wait_timeout):
    """float32 audio | empty array (noise blip) | None (timeout or quit)."""
    silence_blocks = int(0.8 * SAMPLE_RATE / BLOCK)
    max_blocks = int(10 * SAMPLE_RATE / BLOCK)
    pre = deque(maxlen=3)
    frames, speaking, silent = [], False, 0
    start = time.time()
    while not STATE.quit:
        data = get_audio()
        if data is None:
            if not speaking and time.time() - start > wait_timeout:
                return None
            continue
        loud = rms(data) > STATE.threshold
        if not speaking:
            pre.append(data)
            if loud:
                speaking, silent = True, 0
                frames = list(pre)
            elif time.time() - start > wait_timeout:
                return None
        else:
            frames.append(data)
            silent = 0 if loud else silent + 1
            if silent >= silence_blocks or len(frames) >= max_blocks:
                break
    if not frames:
        return None
    audio = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
    if len(audio) / SAMPLE_RATE < 0.3:
        return np.zeros(0, dtype=np.float32)
    return audio


# ---------------- Whisper ----------------
HALLUCINATIONS = {"thank you", "thanks for watching", "you", "bye", "thanks"}
VIDEO_PHRASES = ("thank you for watching", "thanks for watching", "like and subscribe",
                 "see you next time", "see you in the next video", "in the next video")


def run_whisper(audio, dictation=False):
    kwargs = dict(language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False)
    if not dictation:
        kwargs["initial_prompt"] = WHISPER_PROMPT
        try:
            segs, _ = WHISPER.transcribe(audio, hotwords=HOTWORDS, **kwargs)
            return list(segs)
        except TypeError:  # older faster-whisper without hotwords
            pass
    segs, _ = WHISPER.transcribe(audio, **kwargs)
    return list(segs)


def transcribe(audio, dictation=False):
    segs = run_whisper(audio, dictation)
    text = " ".join(s.text for s in segs if s.no_speech_prob < 0.6).strip()
    low = normalize(text)
    if low in HALLUCINATIONS:
        return ""
    if any(v in low for v in VIDEO_PHRASES):
        log(f"  (ignored - sounds like a video playing: {text!r})")
        return ""
    return text


def load_whisper():
    global WHISPER
    name = CFG["whisper_model"]
    device = CFG.get("whisper_device", "cpu")
    attempts = []
    if device in ("cuda", "auto"):
        attempts.append(("cuda", "float16"))
    attempts.append(("cpu", "int8"))
    for dev, ctype in attempts:
        try:
            WHISPER = WhisperModel(name, device=dev, compute_type=ctype)
            run_whisper(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm-up (also catches missing CUDA libs)
            log(f"Whisper {name} ready on {dev}.")
            return
        except Exception as e:
            log(f"Whisper on {dev} failed: {e}")
    raise RuntimeError("Could not load the Whisper model. Check your internet connection (first run).")


# ---------------- Conversation ----------------
def process(raw):
    """Returns 'sleep', 'quit' or None."""
    if STATE.dictating:
        return handle_dictation(raw)

    status, message = handle_offline(raw)
    if status in ("sleep", "quit"):
        return status
    if status == "done":
        if message:
            log("  ->", message)
            # Explicit search-and-show is a user-facing interaction, so confirm it aloud
            # even when routine computer actions are configured to stay quiet.
            explicit_show = bool(re.match(
                r"^(?:search and show me|show me search results for|search and display|look up and show me)\b",
                normalize(raw)
            ))
            if CFG.get("speak_actions") or explicit_show:
                say(message)
        return None

    # Not understood offline -> Gemini. The flag is consumed by web_lookup so
    # explicit display requests open a browser while ordinary questions stay voice-first.
    if BRAIN and BRAIN.enabled:
        norm = normalize(raw)
        STATE.show_search_results = bool(re.search(
            r"\b(search and show me|show me search results|search and display|look up and show me)\b", norm
        ))
        try:
            reply = BRAIN.ask(raw)
            say(reply or "Sorry, I didn't get that.")
        finally:
            STATE.show_search_results = False
    else:
        # Even without Gemini, current-information questions can return actual headlines.
        norm = normalize(raw)
        if re.search(r"\b(latest|current|today|news|happening|recent developments)\b", norm):
            result = web_lookup(raw)
            say(result)
        else:
            say("Sorry, I only know basic commands right now.")
    return None


def conversation():
    last = time.time()
    reason = "timed out"
    while not STATE.quit:
        limit = CFG["dictation_timeout"] if STATE.dictating else CFG["active_timeout"]
        remaining = limit - (time.time() - last)
        if remaining <= 0:
            break
        TRAY.set_state("typing" if STATE.dictating else "listening")
        try:
            text = TEXT_COMMAND_Q.get_nowait()
            log(f"Dashboard command: {text}")
        except queue.Empty:
            audio = record_utterance(remaining)
            if audio is None:
                break
            if len(audio) == 0:
                continue
            TRAY.set_state("thinking")
            text = transcribe(audio, STATE.dictating)
            if not text:
                continue

        TRAY.set_state("thinking", "Processing command...")
        result = process(text)
        flush_queue()
        last = time.time()
        if result == "quit":
            STATE.quit = True
            return
        if result == "sleep":
            reason = "stopped"
            break
    STATE.dictating = False
    beep(False)
    log(f"Sleeping ({reason}).")


# ---------------- Shortcut ----------------
def make_shortcut(startup=False):
    ico = os.path.join(APP_DIR, "assistant.ico")
    draw_icon(COLORS["listening"], 256).save(ico, format="ICO", sizes=[(s, s) for s in (16, 32, 48, 64, 128, 256)])
    pythonw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    if not os.path.exists(pythonw):
        pythonw = sys.executable
    script = os.path.join(APP_DIR, os.path.basename(__file__))
    ps = f'''
$ws = New-Object -ComObject WScript.Shell
function Make($path) {{
  $s = $ws.CreateShortcut($path)
  $s.TargetPath = "{pythonw}"
  $s.Arguments = '"{script}"'
  $s.WorkingDirectory = "{APP_DIR}"
  $s.IconLocation = "{ico}"
  $s.Description = "Voice Assistant"
  $s.Save()
}}
Make (Join-Path ([Environment]::GetFolderPath("Desktop")) "Voice Assistant.lnk")
'''
    if startup:
        ps += 'Make (Join-Path ([Environment]::GetFolderPath("Startup")) "Voice Assistant.lnk")\n'
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    print("Desktop shortcut 'Voice Assistant' created." + (" It will also start at login." if startup else ""))


# ---------------- Desktop dashboard ----------------
class Dashboard:
    """JARVIS Ultimate Fusion dashboard. Voice engine remains on its own worker thread."""
    BG = "#050b13"
    PANEL = "#0a1421"
    PANEL2 = "#0d1c2b"
    EDGE = "#18394d"
    CYAN = "#42eaff"
    BLUE = "#2588ff"
    TEXT = "#eaf7ff"
    MUTED = "#7895aa"
    GREEN = "#59f2b0"
    AMBER = "#ffc66d"
    RED = "#ff6d8b"

    def __init__(self):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root = tk.Tk()
        self.root.title("J.A.R.V.I.S. | Ultimate Fusion")
        self.root.geometry("1440x900")
        self.root.minsize(1100, 740)
        self.root.configure(bg=self.BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.status_var = tk.StringVar(value="INITIALIZING SYSTEMS")
        self.clock_var = tk.StringVar(value="--:--:--")
        self.date_var = tk.StringVar(value="SYSTEM DATE")
        self.battery_var = tk.StringVar(value="CHECKING BATTERY")
        self.ai_var = tk.StringVar(value="AI LINK  /  CONNECTING")
        self.voice_var = tk.StringVar(value="VOICE CORE  /  INITIALIZING")
        self.net_var = tk.StringVar(value="↓ -- KB/s     ↑ -- KB/s")
        self.cpu_var = tk.StringVar(value="--%")
        self.ram_var = tk.StringVar(value="--%")
        self.gpu_var = tk.StringVar(value="GPU  /  CHECKING")
        self._pulse = 0
        self._busy = False
        self._last_net = None
        self._last_net_time = None
        self._build()
        self.root.after(100, self._poll_events)
        self.root.after(70, self._animate)
        self.root.after(1200, self._refresh_metrics)

    def _panel(self, parent, title, subtitle=None):
        tk = self.tk
        box = tk.Frame(parent, bg=self.PANEL, highlightbackground=self.EDGE, highlightthickness=1)
        top = tk.Frame(box, bg=self.PANEL)
        top.pack(fill="x", padx=14, pady=(12, 7))
        tk.Label(top, text=title, bg=self.PANEL, fg=self.CYAN,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        if subtitle:
            tk.Label(top, text=subtitle, bg=self.PANEL, fg=self.MUTED,
                     font=("Segoe UI", 8)).pack(side="right")
        return box

    def _metric(self, parent, label, value_var, bar_color=None):
        tk = self.tk
        row = tk.Frame(parent, bg=self.PANEL2, highlightbackground="#163448", highlightthickness=1)
        row.pack(fill="x", padx=12, pady=5)
        top = tk.Frame(row, bg=self.PANEL2)
        top.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(top, text=label, bg=self.PANEL2, fg=self.MUTED,
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        tk.Label(top, textvariable=value_var, bg=self.PANEL2, fg=self.TEXT,
                 font=("Consolas", 13, "bold")).pack(side="right")
        canvas = tk.Canvas(row, height=5, bg="#102435", highlightthickness=0)
        canvas.pack(fill="x", padx=10, pady=(0, 9))
        return canvas

    def _build(self):
        tk = self.tk
        # Subtle top rule gives the app a command-center frame without a heavy border.
        tk.Frame(self.root, bg=self.CYAN, height=2).pack(fill="x")
        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=24, pady=(15, 13))
        brand = tk.Frame(header, bg=self.BG)
        brand.pack(side="left", fill="x", expand=True)
        tk.Label(brand, text="J.A.R.V.I.S.", bg=self.BG, fg=self.CYAN,
                 font=("Segoe UI", 25, "bold")).pack(anchor="w")
        tk.Label(brand, text="JUST A RATHER VERY INTELLIGENT SYSTEM     //     ULTIMATE FUSION INTERFACE",
                 bg=self.BG, fg=self.MUTED, font=("Consolas", 8)).pack(anchor="w", pady=(1, 0))
        right_head = tk.Frame(header, bg=self.BG)
        right_head.pack(side="right")
        tk.Label(right_head, textvariable=self.clock_var, bg=self.BG, fg=self.TEXT,
                 font=("Consolas", 18, "bold")).pack(anchor="e")
        tk.Label(right_head, textvariable=self.date_var, bg=self.BG, fg=self.MUTED,
                 font=("Consolas", 8)).pack(anchor="e", pady=(1, 5))
        self.status_badge = tk.Label(right_head, textvariable=self.status_var, bg="#102d3c", fg=self.CYAN,
                                     font=("Segoe UI", 8, "bold"), padx=12, pady=7)
        self.status_badge.pack(anchor="e")

        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 13))
        body.grid_columnconfigure(0, weight=0, minsize=230)
        body.grid_columnconfigure(1, weight=1, minsize=380)
        body.grid_columnconfigure(2, weight=0, minsize=245)
        body.grid_rowconfigure(0, weight=1)

        # LEFT: real system telemetry
        left = tk.Frame(body, bg=self.BG, width=230)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.grid_propagate(False)
        sysbox = self._panel(left, "SYSTEM TELEMETRY", "LIVE")
        sysbox.pack(fill="x", pady=(0, 12))
        self.cpu_bar = self._metric(sysbox, "PROCESSOR LOAD", self.cpu_var)
        self.ram_bar = self._metric(sysbox, "MEMORY LOAD", self.ram_var)
        self.gpu_label = tk.Label(sysbox, textvariable=self.gpu_var, bg=self.PANEL, fg=self.MUTED,
                                  font=("Consolas", 8), justify="left", wraplength=190)
        self.gpu_label.pack(anchor="w", padx=14, pady=(8, 12))

        netbox = self._panel(left, "NETWORK TRAFFIC", "LIVE RATE")
        netbox.pack(fill="x", pady=(0, 12))
        tk.Label(netbox, textvariable=self.net_var, bg=self.PANEL, fg=self.GREEN,
                 font=("Consolas", 10, "bold")).pack(anchor="w", padx=14, pady=(4, 12))

        conn = self._panel(left, "LINK STATUS")
        conn.pack(fill="x", pady=(0, 12))
        tk.Label(conn, textvariable=self.ai_var, bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 8, "bold"), wraplength=200, justify="left").pack(anchor="w", padx=14, pady=(0, 5))
        tk.Label(conn, textvariable=self.voice_var, bg=self.PANEL, fg=self.MUTED,
                 font=("Segoe UI", 8), wraplength=200, justify="left").pack(anchor="w", padx=14, pady=(0, 12))

        # CENTER: animated holographic voice core
        center = tk.Frame(body, bg=self.BG)
        center.grid(row=0, column=1, sticky="nsew", padx=(0, 12))
        core = self._panel(center, "NEURAL INTERFACE", "VOICE CORE  /  ACTIVE")
        core.pack(fill="both", expand=True, pady=(0, 12))
        self.orb = tk.Canvas(core, bg=self.PANEL, highlightthickness=0, height=340)
        self.orb.pack(fill="both", expand=True, padx=10, pady=(0, 2))
        self.orb.bind("<Configure>", lambda _e: self._draw_orb())
        self.core_state = tk.StringVar(value="AWAITING WAKE PHRASE")
        tk.Label(core, textvariable=self.core_state, bg=self.PANEL, fg=self.CYAN,
                 font=("Consolas", 10, "bold")).pack(pady=(0, 4))
        tk.Label(core, text="Say  'HEY COMPUTER'  or enter a command below",
                 bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 8)).pack(pady=(0, 14))

        actions = self._panel(center, "COMMAND DECK", "LOCAL CONTROLS")
        actions.pack(fill="x")
        grid = tk.Frame(actions, bg=self.PANEL)
        grid.pack(fill="x", padx=8, pady=(0, 9))
        buttons = [
            ("◉  LISTEN NOW", self.listen_now), ("Ⅱ  PAUSE MIC", self.toggle_pause),
            ("VOLUME 50%", lambda: self.send_command("set volume to 50")),
            ("BRIGHTNESS 70%", lambda: self.send_command("set brightness to 70")),
        ]
        for i, (label, fn) in enumerate(buttons):
            b = tk.Button(grid, text=label, command=fn, bg=self.PANEL2, fg=self.TEXT,
                          activebackground="#16485c", activeforeground=self.CYAN, relief="flat", bd=0,
                          font=("Segoe UI", 8, "bold"), cursor="hand2", padx=7, pady=10)
            b.grid(row=i // 2, column=i % 2, sticky="ew", padx=4, pady=4)
        grid.columnconfigure(0, weight=1); grid.columnconfigure(1, weight=1)

        # RIGHT: Vision HUD, media controls, host status
        right = tk.Frame(body, bg=self.BG, width=255)
        right.grid(row=0, column=2, sticky="nsew")
        right.grid_propagate(False)

        # 1. VISION HUD & SCREEN SCAN PREVIEW
        vision = self._panel(right, "VISION HUD", "SCREEN RADAR")
        vision.pack(fill="x", pady=(0, 10))
        self.vision_canvas = tk.Canvas(vision, height=95, bg="#05101a", highlightthickness=1, highlightbackground=self.EDGE)
        self.vision_canvas.pack(fill="x", padx=10, pady=(0, 7))
        self._photo_thumb = None
        tk.Button(vision, text="📷  SCAN SCREEN NOW", command=lambda: self.send_command("what's on my screen"),
                  bg=self.PANEL2, fg=self.CYAN, activebackground="#16485c", activeforeground="white",
                  relief="flat", bd=0, font=("Segoe UI", 8, "bold"), cursor="hand2", padx=6, pady=7).pack(fill="x", padx=10, pady=(0, 9))

        # 2. MEDIA DECK
        media = self._panel(right, "MEDIA DECK", "PLAYBACK CONTROLS")
        media.pack(fill="x", pady=(0, 10))
        self.media_status = tk.StringVar(value="MEDIA SYSTEM READY")
        tk.Label(media, textvariable=self.media_status, bg=self.PANEL, fg=self.MUTED,
                 font=("Consolas", 8), wraplength=215, justify="center").pack(fill="x", padx=10, pady=(0, 7))

        m_row = tk.Frame(media, bg=self.PANEL)
        m_row.pack(fill="x", padx=8, pady=(0, 8))
        m_btns = [
            ("⏮", lambda: self.send_command("previous song")),
            ("⏯ PLAY/PAUSE", lambda: self.send_command("play music")),
            ("⏭", lambda: self.send_command("next song")),
        ]
        for idx, (lbl, fn) in enumerate(m_btns):
            b = tk.Button(m_row, text=lbl, command=fn, bg=self.PANEL2, fg=self.TEXT,
                          activebackground="#16485c", activeforeground=self.CYAN, relief="flat", bd=0,
                          font=("Segoe UI", 8, "bold"), cursor="hand2", padx=4, pady=7)
            b.pack(side="left", fill="x", expand=True, padx=2)

        tk.Button(media, text="🎵  PLAY LO-FI BEATS (YT)", command=lambda: self.send_command("play lofi beats on youtube"),
                  bg="#0d3b4d", fg=self.CYAN, activebackground="#155d7a", activeforeground="white",
                  relief="flat", bd=0, font=("Segoe UI", 8, "bold"), cursor="hand2", padx=6, pady=7).pack(fill="x", padx=10, pady=(0, 9))

        # 3. HOST POWER & TOOLS
        power = self._panel(right, "HOST & BATTERY", "POWER")
        power.pack(fill="x")
        tk.Label(power, textvariable=self.battery_var, bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 8), wraplength=210, justify="left").pack(anchor="w", padx=12, pady=(0, 8))

        tools_row = tk.Frame(power, bg=self.PANEL)
        tools_row.pack(fill="x", padx=8, pady=(0, 9))
        tk.Button(tools_row, text="BATTERY", command=lambda: self.send_command("battery status"),
                  bg=self.PANEL2, fg=self.TEXT, activebackground="#16485c", activeforeground=self.CYAN,
                  relief="flat", bd=0, font=("Segoe UI", 7, "bold"), cursor="hand2", padx=4, pady=6).pack(side="left", fill="x", expand=True, padx=2)
        tk.Button(tools_row, text="OPEN LOG", command=self.open_log,
                  bg=self.PANEL2, fg=self.TEXT, activebackground="#16485c", activeforeground=self.CYAN,
                  relief="flat", bd=0, font=("Segoe UI", 7, "bold"), cursor="hand2", padx=4, pady=6).pack(side="right", fill="x", expand=True, padx=2)

        # BOTTOM: command history and input
        bottom = tk.Frame(self.root, bg=self.BG)
        bottom.pack(fill="both", padx=24, pady=(0, 13))
        chat = self._panel(bottom, "MISSION LOG", "VOICE + TEXT EVENTS")
        chat.pack(fill="both", expand=True)
        self.chat_text = tk.Text(chat, bg="#06101a", fg=self.TEXT, insertbackground=self.CYAN,
                                 relief="flat", bd=0, wrap="word", state="disabled", height=6,
                                 font=("Segoe UI", 9), padx=14, pady=10, spacing1=2, spacing3=5)
        self.chat_text.pack(fill="both", expand=True, padx=10, pady=(0, 9))
        self.chat_text.tag_configure("user", foreground=self.CYAN, font=("Segoe UI", 9, "bold"))
        self.chat_text.tag_configure("assistant", foreground=self.GREEN, font=("Segoe UI", 9, "bold"))
        self.chat_text.tag_configure("system", foreground=self.MUTED, font=("Segoe UI", 9))
        self._append_chat("SYSTEM", "Ultimate Fusion dashboard online. Say 'Hey Computer' or type a command.", "system")
        command_row = tk.Frame(chat, bg=self.PANEL)
        command_row.pack(fill="x", padx=10, pady=(0, 10))
        self.input_var = tk.StringVar()
        self.input = tk.Entry(command_row, textvariable=self.input_var, bg="#07111c", fg=self.TEXT,
                              insertbackground=self.CYAN, relief="flat", font=("Segoe UI", 10),
                              highlightthickness=1, highlightbackground=self.EDGE, highlightcolor=self.CYAN)
        self.input.pack(side="left", fill="x", expand=True, ipady=10, padx=(0, 8))
        self.input.bind("<Return>", lambda _event: self.submit())
        tk.Button(command_row, text="TRANSMIT  ➤", command=self.submit, bg="#0d6478", fg="white",
                  activebackground="#16869d", activeforeground="white", relief="flat", bd=0,
                  font=("Segoe UI", 8, "bold"), cursor="hand2", padx=18, pady=10).pack(side="right")
        footer = tk.Frame(self.root, bg=self.BG)
        footer.pack(fill="x", padx=24, pady=(0, 9))
        tk.Label(footer, text="LOCAL COMMANDS AVAILABLE OFFLINE   •   GEMINI ANSWERS REQUIRE INTERNET ACCESS",
                 bg=self.BG, fg="#54738a", font=("Consolas", 8)).pack(side="left")
        tk.Button(footer, text="SHUT DOWN JARVIS", command=self.close, bg="#291521", fg=self.RED,
                  activebackground="#49202d", relief="flat", bd=0, font=("Segoe UI", 8, "bold"),
                  cursor="hand2", padx=12, pady=7).pack(side="right")

    def _draw_media_art(self, canvas):
        canvas.delete("all")
        w = max(1, canvas.winfo_width())
        h = max(1, canvas.winfo_height())
        cx, cy = w / 2, h / 2
        canvas.create_oval(cx-30, cy-30, cx+30, cy+30, outline="#1a6076", width=2)
        canvas.create_oval(cx-20, cy-20, cx+20, cy+20, outline=self.CYAN, width=1)
        canvas.create_polygon(cx-6, cy-12, cx+13, cy, cx-6, cy+12, fill=self.CYAN, outline="")
        canvas.create_text(cx, h-12, text="MEDIA SESSION", fill=self.MUTED, font=("Consolas", 7))

    def _append_chat(self, who, message, tag="system"):
        self.chat_text.configure(state="normal")
        self.chat_text.insert("end", f"{time.strftime('%H:%M:%S')}  {who}  ", tag)
        self.chat_text.insert("end", f"{message}\n")
        self.chat_text.see("end")
        self.chat_text.configure(state="disabled")

    def submit(self):
        command = self.input_var.get().strip()
        if not command:
            return
        self.input_var.set("")
        self._append_chat("YOU", command, "user")
        try:
            TEXT_COMMAND_Q.put_nowait(command)
            self.status_var.set("COMMAND QUEUED")
            self.core_state.set("COMMAND QUEUED FOR EXECUTION")
            self.status_badge.configure(fg=self.CYAN)
        except queue.Full:
            self._append_chat("SYSTEM", "Command queue is busy. Try again in a moment.", "system")

    def send_command(self, command):
        self.input_var.set(command)
        self.submit()

    def listen_now(self):
        STATE.force_wake = True
        self.status_var.set("LISTENING REQUESTED")
        self.core_state.set("LISTENING REQUESTED")
        self._append_chat("SYSTEM", "Manual listening activated.", "system")

    def toggle_pause(self):
        STATE.paused = not STATE.paused
        if not STATE.paused:
            STATE.force_wake = True
        self.status_var.set("MIC PAUSED" if STATE.paused else "MIC RESUMED")
        self.core_state.set("MICROPHONE PAUSED" if STATE.paused else "AWAITING WAKE PHRASE")
        self._append_chat("SYSTEM", "Microphone paused." if STATE.paused else "Microphone resumed.", "system")

    def open_log(self):
        try:
            if os.path.exists(LOG_PATH):
                os.startfile(LOG_PATH)
            else:
                self._append_chat("SYSTEM", "The log file has not been created yet.", "system")
        except Exception as exc:
            self._append_chat("SYSTEM", f"Could not open log: {exc}", "system")

    def _poll_events(self):
        try:
            while True:
                kind, message = UI_QUEUE.get_nowait()
                if kind == "shutdown":
                    self.status_var.set("SHUTTING DOWN")
                    self.core_state.set("SHUTTING DOWN")
                    self.root.after(80, self.close)
                    return
                if kind == "status":
                    self.status_var.set(str(message).upper())
                    low = str(message).lower()
                    self.status_badge.configure(fg=self.AMBER if any(x in low for x in ("thinking", "processing", "loading")) else self.CYAN)
                    if any(x in low for x in ("awake", "listen")):
                        self.core_state.set("LISTENING / READY FOR SPEECH")
                    elif any(x in low for x in ("thinking", "processing")):
                        self.core_state.set("PROCESSING REQUEST")
                    elif "speaking" in low:
                        self.core_state.set("VOICE OUTPUT ACTIVE")
                    elif "sleep" in low or "paused" in low:
                        self.core_state.set("AWAITING WAKE PHRASE")
                    if "search" in low:
                        self.media_status.set("WEB SEARCH ACTIVITY DETECTED")
                    continue
                if kind != "log":
                    continue
                msg = str(message)
                if msg.startswith("Heard:"):
                    heard = msg.split("->", 1)[0].replace("Heard:", "", 1).strip().strip("'").strip('"')
                    if heard:
                        self._append_chat("YOU", heard, "user")
                elif msg.startswith("Dashboard command:"):
                    pass
                elif msg.startswith("Assistant:"):
                    self._append_chat("JARVIS", msg[len("Assistant:"):].strip(), "assistant")
                elif "Gemini is ON" in msg:
                    self.ai_var.set("AI LINK  /  GEMINI ONLINE")
                    self.ai_var.set("AI LINK  /  GEMINI ONLINE")
                elif "Gemini is OFF" in msg or "Gemini setup failed" in msg:
                    self.ai_var.set("AI LINK  /  LOCAL MODE")
                elif msg.startswith("[action done] web_lookup") or msg.startswith("[search"):
                    self.media_status.set("WEB LOOKUP COMPLETED — SEE MISSION LOG")
                elif "SSL" in msg or "CERTIFICATE_VERIFY_FAILED" in msg:
                    self.ai_var.set("AI LINK  /  CONNECTION ISSUE")
                    self._append_chat("SYSTEM", "Online connection issue detected. Local controls remain available.", "system")
                elif "quota" in msg.lower() or "429" in msg:
                    self.ai_var.set("AI LINK  /  QUOTA LIMIT")
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(120, self._poll_events)

    def _draw_orb(self):
        c = self.orb
        if not c.winfo_exists():
            return
        c.delete("all")
        w, h = max(1, c.winfo_width()), max(1, c.winfo_height())
        cx, cy = w / 2, h / 2 - 10
        base = min(w, h) * 0.28
        import math

        # Audio-reactive pulse modulation: reacts directly to live microphone input
        audio_boost = getattr(STATE, "mic_level", 0.0)
        pulse = 1.0 + 0.04 * math.sin(self._pulse * 0.14) + (audio_boost * 0.35)

        # Outer reactive energy rings
        c.create_oval(cx - base * 1.85 * pulse, cy - base * 1.85 * pulse,
                      cx + base * 1.85 * pulse, cy + base * 1.85 * pulse,
                      outline="#0a2a3d", width=1)
        c.create_oval(cx - base * 1.62 * pulse, cy - base * 1.62 * pulse,
                      cx + base * 1.62 * pulse, cy + base * 1.62 * pulse,
                      outline="#144d6b" if audio_boost > 0.15 else "#0e3950", width=2)
        c.create_oval(cx - base * 1.35, cy - base * 1.35,
                      cx + base * 1.35, cy + base * 1.35,
                      outline="#1c7594", width=1)

        # Rotating segmented HUD arcs
        for i in range(8):
            a0 = (self._pulse * 2.5 + i * 45) % 360
            arc_color = self.CYAN if (i % 2 == 0 or audio_boost > 0.2) else "#1d6278"
            c.create_arc(cx - base * 1.50 * pulse, cy - base * 1.50 * pulse,
                         cx + base * 1.50 * pulse, cy + base * 1.50 * pulse,
                         start=a0, extent=24, style="arc", outline=arc_color, width=2)

        # Tachometer dial ticks with audio oscillation
        for i in range(40):
            angle = (i * 9 + self._pulse * 1.8) * math.pi / 180
            inner = base * 1.72
            tick_len = 10 if i % 4 == 0 else 4
            if audio_boost > 0.1 and i % 2 == 0:
                tick_len += int(audio_boost * 12)
            outer = inner + tick_len
            t_col = self.CYAN if (i % 4 == 0 or audio_boost > 0.25) else "#184b5e"
            c.create_line(cx + math.cos(angle) * inner, cy + math.sin(angle) * inner,
                          cx + math.cos(angle) * outer, cy + math.sin(angle) * outer,
                          fill=t_col, width=2 if i % 4 == 0 else 1)

        # Central reactor core with layered gradient steps
        core_r = base * (0.65 + audio_boost * 0.15)
        c.create_oval(cx - core_r, cy - core_r, cx + core_r, cy + core_r, fill="#072030", outline="#1c6b88")
        c.create_oval(cx - core_r * 0.72, cy - core_r * 0.72, cx + core_r * 0.72, cy + core_r * 0.72, fill="#0c3d54", outline="")
        c.create_oval(cx - core_r * 0.45, cy - core_r * 0.45, cx + core_r * 0.45, cy + core_r * 0.45, fill="#126884", outline="")
        # Central glowing lens
        c.create_oval(cx - core_r * 0.22, cy - core_r * 0.22, cx + core_r * 0.22, cy + core_r * 0.22, fill=self.CYAN, outline="#ffffff")

        # Audio Spectrum Waveform Bars under reactor
        num_bars = 16
        bar_w = 6
        spacing = 4
        total_w = num_bars * (bar_w + spacing)
        start_x = cx - total_w / 2
        y_center = cy + base * 2.15
        for i in range(num_bars):
            bx = start_x + i * (bar_w + spacing)
            wave = math.sin((self._pulse * 0.2) + (i * 0.5))
            bar_h = max(3, int(5 + abs(wave) * 7 + audio_boost * 32 * (1 + math.sin(i * 0.8))))
            b_color = self.GREEN if audio_boost > 0.3 else (self.CYAN if i in (6, 7, 8, 9) else "#1a5e74")
            c.create_rectangle(bx, y_center - bar_h, bx + bar_w, y_center + bar_h, fill=b_color, outline="")

        status_txt = "VOICE CORE  //  ACTIVE" if audio_boost > 0.12 else "NEURAL CORE  //  STANDBY"
        c.create_text(cx, min(h - 12, cy + base * 2.65), text=status_txt, fill=self.CYAN if audio_boost > 0.12 else self.MUTED, font=("Consolas", 8, "bold"))

    def _draw_vision_panel(self):
        c = getattr(self, "vision_canvas", None)
        if not c or not c.winfo_exists():
            return
        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())
        c.delete("all")
        import math
        thumb = getattr(STATE, "last_screenshot", None)
        if thumb is not None:
            try:
                from PIL import ImageTk
                if getattr(self, "_cached_screenshot", None) is not thumb:
                    self._cached_screenshot = thumb
                    self._photo_thumb = ImageTk.PhotoImage(thumb)
                c.create_image(w // 2, h // 2, image=self._photo_thumb)
                # Cyan scanline animation across thumbnail
                scan_y = int((self._pulse * 4) % h)
                c.create_line(0, scan_y, w, scan_y, fill=self.CYAN, width=2)
                c.create_rectangle(1, 1, w - 1, h - 1, outline=self.CYAN, width=1)
                return
            except Exception:
                pass

        # Idle holographic radar grid
        cx, cy = w / 2, h / 2
        c.create_rectangle(1, 1, w - 1, h - 1, outline="#0e2a3b")
        for x in range(0, w, 24):
            c.create_line(x, 0, x, h, fill="#071822")
        for y in range(0, h, 20):
            c.create_line(0, y, w, y, fill="#071822")
        c.create_oval(cx - 26, cy - 26, cx + 26, cy + 26, outline="#164d60")
        scan_angle = (self._pulse * 4) * math.pi / 180
        c.create_line(cx, cy, cx + math.cos(scan_angle) * 35, cy + math.sin(scan_angle) * 35, fill=self.CYAN)
        c.create_text(cx, cy, text="SCREEN VISION READY", fill=self.MUTED, font=("Consolas", 8, "bold"))

    def _animate(self):
        if not self.root.winfo_exists():
            return
        self._pulse = (self._pulse + 1) % 360
        self.clock_var.set(time.strftime("%H:%M:%S"))
        self.date_var.set(time.strftime("%A  /  %d %b %Y").upper())
        self._draw_orb()
        self._draw_vision_panel()
        self.root.after(70, self._animate)

    def _refresh_metrics(self):
        if not self.root.winfo_exists():
            return

        def _gather():
            try:
                import psutil
                cpu = max(0, min(100, psutil.cpu_percent(interval=None)))
                ram = max(0, min(100, psutil.virtual_memory().percent))
                counters = psutil.net_io_counters()
                now = time.monotonic()
                net_text = None
                if self._last_net is not None and self._last_net_time is not None:
                    dt = max(.1, now - self._last_net_time)
                    down = max(0, counters.bytes_recv - self._last_net[0]) / dt / 1024
                    up = max(0, counters.bytes_sent - self._last_net[1]) / dt / 1024
                    net_text = f"↓ {down:,.0f} KB/s    ↑ {up:,.0f} KB/s"
                self._last_net = (counters.bytes_recv, counters.bytes_sent)
                self._last_net_time = now

                gpu_text = None
                try:
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    )
                    line = result.stdout.strip().splitlines()[0] if result.returncode == 0 and result.stdout.strip() else ""
                    if line:
                        vals = [v.strip() for v in line.split(",")]
                        gpu_text = f"GPU  /  {vals[0]}% LOAD\nTEMP  /  {vals[1]}°C\nVRAM  /  {vals[2]} / {vals[3]} MB"
                except Exception:
                    pass

                battery_text = None
                try:
                    battery_reader = getattr(get_battery_status, "__wrapped__", get_battery_status)
                    status = battery_reader()
                    battery_text = status[:70] if status else "Battery data unavailable"
                except Exception:
                    battery_text = "Battery data unavailable"

                def _apply():
                    if not self.root.winfo_exists():
                        return
                    self.cpu_var.set(f"{cpu:.0f}%")
                    self.ram_var.set(f"{ram:.0f}%")
                    for canvas, value in ((self.cpu_bar, cpu), (self.ram_bar, ram)):
                        canvas.delete("all")
                        width = max(1, canvas.winfo_width())
                        color = self.RED if value >= 85 else self.CYAN if value >= 60 else self.GREEN
                        canvas.create_rectangle(0, 0, width * value / 100, 5, fill=color, outline="")
                    if net_text:
                        self.net_var.set(net_text)
                    if gpu_text:
                        self.gpu_var.set(gpu_text)
                    if battery_text:
                        self.battery_var.set(battery_text)

                self.root.after(0, _apply)
            except Exception:
                pass

        threading.Thread(target=_gather, name="Metrics-Gatherer", daemon=True).start()
        self.root.after(2000, self._refresh_metrics)

    def close(self):
        STATE.quit = True
        try:
            self.root.destroy()
        except Exception:
            pass

    def mainloop(self):
        self.root.mainloop()


# ---------------- Main ----------------
def run():
    global SPEAKER, BRAIN
    if not os.path.isdir(MODEL_PATH):
        raise RuntimeError(f"Vosk model folder not found:\n{MODEL_PATH}")

    SPEAKER = Speaker(CFG)
    BRAIN = Brain(CFG)

    log("Loading speech models (first run downloads Whisper, please wait)...")
    vosk_model = Model(MODEL_PATH)
    wake_rec = KaldiRecognizer(vosk_model, SAMPLE_RATE, json.dumps([CFG["wake_phrase"], "[unk]"]))
    load_whisper()

    with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK, dtype="int16", channels=1,
                           device=CFG.get("mic_device"), callback=audio_callback):
        if CFG.get("startup_greeting"):
            say(f"{CFG['assistant_name']} is ready.")
        calibrate()
        log(f'Sleeping. Say "{CFG["wake_phrase"]}" to wake me.')

        while not STATE.quit:
            if not wait_for_wake(wake_rec):
                break
            beep(True)
            log("Awake.")
            flush_queue()
            conversation()
    log("Goodbye.")


def main():
    global CFG, TRAY
    if "--models" in sys.argv:
        return list_models()
    if "--test-gemini" in sys.argv:
        return test_gemini()
    if "--make-shortcut" in sys.argv:
        return make_shortcut("--startup" in sys.argv)

    try:
        if os.path.exists(LOG_PATH) and os.path.getsize(LOG_PATH) > 1_000_000:
            os.remove(LOG_PATH)
    except Exception:
        pass
    if not ensure_single_instance():
        message_box("JARVIS is already running (check the tray icon near the clock).")
        return

    CFG = load_config()
    TRAY = Tray()
    try:
        dashboard = Dashboard()
    except Exception as e:
        log("Dashboard could not start:", e)
        TRAY.stop()
        message_box(f"The JARVIS dashboard could not start:\n\n{e}")
        return

    def engine_worker():
        try:
            TRAY.set_state("loading", "Loading speech models...")
            run()
        except Exception as e:
            log(traceback.format_exc())
            try:
                UI_QUEUE.put_nowait(("log", f"Assistant startup failed: {e}"))
                UI_QUEUE.put_nowait(("status", "Startup failed - see assistant.log"))
            except queue.Full:
                pass
            message_box(f"JARVIS stopped:\n\n{e}\n\nDetails are in assistant.log")
        finally:
            TRAY.stop()
            # The engine thread owns voice processing. If it exits, tell Tk's main
            # thread to close the dashboard rather than leaving a frozen window.
            try:
                UI_QUEUE.put_nowait(("shutdown", "Voice engine stopped"))
            except queue.Full:
                try:
                    UI_QUEUE.get_nowait()
                    UI_QUEUE.put_nowait(("shutdown", "Voice engine stopped"))
                except Exception:
                    pass

    threading.Thread(target=engine_worker, name="JARVIS-Engine", daemon=True).start()
    try:
        dashboard.mainloop()
    finally:
        STATE.quit = True
        TRAY.stop()


if __name__ == "__main__":
    main()
