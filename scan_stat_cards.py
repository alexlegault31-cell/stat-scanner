#!/usr/bin/env python3
"""Reads every player stat-card image in your Discord stats channel and writes one file for the website.

Run it on your own computer (see README.txt). It is free: no paid services, no AI. Safe to stop and run again --
it remembers what it already read.

  python scan_stat_cards.py --channel 123456789012345678 --names gamertags.txt

The bot token is read from the DISCORD_BOT_TOKEN environment variable (or --token).
To test on images saved in a folder instead of Discord:   python scan_stat_cards.py --folder my_cards/
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, wait
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
API = "https://discord.com/api/v10"


def name_key(s: str) -> str:
    return " ".join((s or "").split()).lower()


def squash(s: str) -> str:
    """Spelling used only to compare names: OCR mixes up I/l/1/| and O/0, and spaces. Punctuation is kept, so
    'TorVechkin' and 'TorVechkin-' stay different people."""
    s = (s or "").lower()
    for ch in "|]![)(}{\u00a6":      # brackets and bars are never in a gamertag: they are a misread capital I
        s = s.replace(ch, "i")
    s = s.replace("l", "i").replace("1", "i").replace("0", "o")
    return re.sub(r"\s+", "", s)


class NameSnapper:
    """Fix a name read from a card ONLY when it differs from a real gamertag by look-alike characters (I/l/1, O/0).
    Anything else is left as read, so a changed EA is never silently merged into the old one."""

    def __init__(self, names: list[str]):
        self.exact = {name_key(n): n for n in names if n.strip()}
        self.sq: dict[str, list[str]] = {}
        for n in self.exact.values():
            self.sq.setdefault(squash(n), []).append(n)

    def snap(self, raw: str):
        if not raw:
            return raw, False
        k = name_key(raw)
        if k in self.exact:
            return self.exact[k], False
        cands = self.sq.get(squash(raw), [])
        if len(cands) == 1:
            return cands[0], True
        return raw, False


# ------------------------------------------------------------------------------------------------ Discord paging
def discord_get(session, url, token, params=None):
    import requests  # noqa: F401  (imported lazily so --folder works without it)
    for attempt in range(8):
        r = session.get(url, params=params, headers={"Authorization": f"Bot {token}"}, timeout=60)
        if r.status_code == 429:
            time.sleep(float(r.json().get("retry_after", 2)) + 0.5)
            continue
        if r.status_code == 403:
            sys.exit("Discord says 403: the bot cannot see that channel. Give the bot 'View Channel' and 'Read Message History' there.")
        if r.status_code == 401:
            sys.exit("Discord says 401: the bot token is wrong.")
        if r.status_code == 404:
            sys.exit("Discord says 404: no such channel. Check the channel ID (and that the bot is in that server).")
        r.raise_for_status()
        return r.json()
    sys.exit("Discord kept rate-limiting us; try again in a few minutes.")


def poster_of(msg: dict) -> dict:
    """Who 'posted' the card. If another bot made the picture in answer to a slash command, the person who typed the
    command is in the interaction info; otherwise it's the message author."""
    inter = (msg.get("interaction_metadata") or {}).get("user") or (msg.get("interaction") or {}).get("user")
    if inter:
        return {"id": str(inter.get("id")), "name": inter.get("global_name") or inter.get("username"), "via": "command"}
    a = msg.get("author") or {}
    return {"id": str(a.get("id")), "name": a.get("global_name") or a.get("username"), "via": "author", "bot": bool(a.get("bot"))}


def iter_attachments(token, channel, seen_msgs, max_messages):
    import requests
    s = requests.Session()
    before, got = None, 0
    while True:
        params = {"limit": 100}
        if before:
            params["before"] = before
        batch = discord_get(s, f"{API}/channels/{channel}/messages", token, params)
        if not batch:
            return
        for m in batch:
            got += 1
            if m["id"] in seen_msgs:
                continue
            atts = [a for a in m.get("attachments", []) if (a.get("filename", "").lower().endswith(IMG_EXT) or str(a.get("content_type", "")).startswith("image/"))]
            for e in m.get("embeds", []):
                u = (e.get("image") or {}).get("url")
                if u:
                    atts.append({"id": f"{m['id']}-embed", "filename": "embed.png", "url": u})
            yield m, atts
        before = batch[-1]["id"]
        print(f"  ...looked at {got} messages", flush=True)
        if max_messages and got >= max_messages:
            return


# ------------------------------------------------------------------------------------------------------- parsing
def _dims(path: str):
    """(width, height) from the file header only, without decoding the picture. None if unknown."""
    import struct
    try:
        with open(path, "rb") as f:
            head = f.read(26)
            if head[:8] == b"\x89PNG\r\n\x1a\n":
                return struct.unpack(">II", head[16:24])
            if head[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    b = f.read(1)
                    while b and b != b"\xff":
                        b = f.read(1)
                    m = f.read(1)
                    while m == b"\xff":
                        m = f.read(1)
                    if not m:
                        return None
                    if m[0] in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                        h, w = struct.unpack(">HH", f.read(7)[3:7])
                        return w, h
                    ln = struct.unpack(">H", f.read(2))[0]
                    f.seek(ln - 2, 1)
    except Exception:  # noqa: BLE001
        return None
    return None


def _limit_memory():
    """Worker start-up: a runaway picture raises MemoryError (caught per image) instead of freezing the whole machine."""
    try:
        import resource
        cap = 2500 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except Exception:  # noqa: BLE001 -- not available on Windows; the size check below still applies
        pass


def _parse_one(path: str):
    d = _dims(path)
    if d and (d[0] * d[1] > 12_000_000 or d[0] > 5000 or d[1] > 5000):
        return {"valid": False, "problems": [f"skipped: picture is {d[0]}x{d[1]}, too big to be a stat card"], "totals": {}}
    if os.path.getsize(path) > 12 * 1024 * 1024:
        return {"valid": False, "problems": ["skipped: file too large to be a stat card"], "totals": {}}
    import cardreader
    try:
        r = cardreader.read_card(path)
    except RuntimeError as e:     # Tesseract missing
        return {"fatal": str(e)}
    except Exception as e:        # noqa: BLE001 -- one bad image must not stop a 3-hour run
        return {"valid": False, "problems": [f"crashed: {e}"], "totals": {}}
    r.pop("rows", None)
    return r


def _kill_pool(ex):
    """Stop a process pool right now, including workers that are stuck or half-dead."""
    for p in list((getattr(ex, "_processes", None) or {}).values()):
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    try:
        ex.shutdown(wait=False, cancel_futures=True)
    except Exception:  # noqa: BLE001
        pass


FAILED = {"valid": False, "problems": ["could not be read: the reader crashed or took too long on this picture"], "totals": {}}


class Reader:
    """Reads pictures in worker processes. A worker that dies or hangs on one bad picture can no longer freeze the whole
    scan: the batch gets a time limit, and the pictures that did not finish are retried one at a time."""

    def __init__(self, workers):
        self.n = max(1, workers)
        self.ex = ProcessPoolExecutor(self.n, initializer=_limit_memory)

    def _reset(self):
        _kill_pool(self.ex)
        self.ex = ProcessPoolExecutor(self.n, initializer=_limit_memory)

    def read(self, paths):
        futs = [self.ex.submit(_parse_one, p) for p in paths]
        wait(futs, timeout=60 + 8 * len(paths) / self.n)
        out = []
        redo = []
        for i, f in enumerate(futs):
            try:
                out.append(f.result(timeout=0) if f.done() else None)
            except Exception:  # noqa: BLE001  (BrokenProcessPool etc.)
                out.append(None)
            if out[-1] is None:
                redo.append(i)
        if redo:
            self._reset()
            print(f"  (retrying {len(redo)} picture(s) one at a time)", flush=True)
            for i in redo:
                try:
                    out[i] = self.ex.submit(_parse_one, paths[i]).result(timeout=90)
                except Exception:  # noqa: BLE001
                    out[i] = dict(FAILED)
                    self._reset()
        return out

    def close(self):
        _kill_pool(self.ex)


def build_output(state, snapper, args):
    """Newest card per player per season -> the file for the website. Called every batch, so a crash loses little."""
    latest: dict[tuple, dict] = {}
    counts = {"images": len(state["cards"]), "not_cards": 0, "cards": 0, "fully_valid": 0}
    for cid, c in state["cards"].items():
        if not c.get("is_card") or not c.get("season"):
            counts["not_cards"] += 1
            continue
        counts["cards"] += 1
        name = c["name"]
        snapped = False
        if snapper:
            name, snapped = snapper.snap(name)
        key = (name_key(name), c["season"])
        cur = dict(c, name_raw=c["name"], name=name, name_snapped=snapped, card_id=cid)
        if key not in latest or (cur["posted_at"] or "") > (latest[key]["posted_at"] or ""):
            cur["cards_seen"] = latest[key]["cards_seen"] + 1 if key in latest else 1
            latest[key] = cur
        else:
            latest[key]["cards_seen"] += 1
    out = {"generated": datetime.now(timezone.utc).isoformat(), "channel": args.channel, "counts": counts, "cards": list(latest.values())}
    counts["fully_valid"] = sum(1 for c in latest.values() if c.get("valid"))
    counts["players_seasons"] = len(latest)
    json.dump(out, open(args.out, "w", encoding="utf-8"))
    return counts, latest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--channel", help="Discord channel ID of the stats channel")
    ap.add_argument("--token", default=os.environ.get("DISCORD_BOT_TOKEN"), help="bot token (or set DISCORD_BOT_TOKEN)")
    ap.add_argument("--folder", help="read images from this folder instead of Discord (for testing)")
    ap.add_argument("--names", help="text file of known gamertags (download it from the website) so misread names snap to real ones")
    ap.add_argument("--out", default=os.path.join(HERE, "stat_cards.json"), help="file to upload to the website")
    ap.add_argument("--work", default=os.path.join(HERE, "scan_work"), help="folder for saved images and progress")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1), help="how many images to read at once")
    ap.add_argument("--max-messages", type=int, default=0, help="stop after this many messages (0 = whole channel)")
    ap.add_argument("--keep-images", action="store_true", help="keep the downloaded pictures (uses a lot of disk; only for --rescan later)")
    ap.add_argument("--rescan", action="store_true", help="read every saved image again (after the reader was improved)")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.work, "images"), exist_ok=True)
    state_path = os.path.join(args.work, "state.json")
    state = {"messages": {}, "cards": {}}
    if os.path.exists(state_path):
        state = json.load(open(state_path, encoding="utf-8"))
    snapper = NameSnapper(open(args.names, encoding="utf-8").read().splitlines()) if args.names else None

    # 1) list the images still to read ------------------------------------------------------------------------
    img_dir = os.path.join(args.work, "images")
    safe = lambda cid: os.path.join(img_dir, re.sub(r"[^0-9A-Za-z_.-]", "_", cid) + ".png")
    work = []     # (card_id, local path, meta, download url or None)
    if args.folder:
        for fn in sorted(os.listdir(args.folder)):
            if fn.lower().endswith(IMG_EXT):
                cid = "file:" + fn
                if cid not in state["cards"] or args.rescan:
                    p = os.path.join(args.folder, fn)
                    work.append((cid, p, {"file": fn, "posted_at": datetime.fromtimestamp(os.path.getmtime(p), timezone.utc).isoformat(), "poster": {}}, None))
    else:
        if not args.channel or not args.token:
            sys.exit("Need --channel and a bot token (DISCORD_BOT_TOKEN). See README.txt, or use --folder to test.")
        print("Reading the channel history...")
        for msg, atts in iter_attachments(args.token, args.channel, set(), args.max_messages):
            for a in atts:
                cid = f"{msg['id']}:{a['id']}"
                if cid in state["cards"] and not args.rescan:
                    continue
                work.append((cid, safe(cid), {"message_id": msg["id"], "posted_at": msg["timestamp"], "poster": poster_of(msg), "file": a.get("filename")}, a["url"]))
        if args.rescan:   # saved pictures (only exist if an earlier run used --keep-images)
            have = {w[0] for w in work}
            for cid, c in state["cards"].items():
                if cid not in have and os.path.exists(safe(cid)):
                    work.append((cid, safe(cid), {k: c.get(k) for k in ("message_id", "posted_at", "poster", "file")}, None))
        print(f"\nFound {len(work)} image(s) to read.")

    import requests
    dl = requests.Session()

    def fetch(item):
        cid, path, meta, url = item
        if os.path.exists(path):
            return True
        for _ in range(4):
            try:
                r = dl.get(url, timeout=60)
                if r.status_code == 200:
                    open(path, "wb").write(r.content)
                    return True
            except Exception:  # noqa: BLE001
                time.sleep(1.5)
        return False

    # 2) download a small batch, read it, delete the pictures, repeat (so the disk never fills up) --------------------
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("Time limit reached: saving what was read so far."))
    keep = bool(args.folder) or args.keep_images
    BATCH = 80
    print(f"Reading {len(work)} image(s) with {args.workers} worker(s)...", flush=True)
    t0, done = time.time(), 0
    try:
        reader = Reader(args.workers)
        try:
            with ThreadPoolExecutor(4) as ex:
                for i in range(0, len(work), BATCH):
                    batch = work[i:i + BATCH]
                    ready = [w for w, ok in zip(batch, ex.map(fetch, batch)) if ok] if not args.folder else batch
                    results = reader.read([w[1] for w in ready])
                    for (cid, path, meta, _u), res in zip(ready, results):
                        if res.get("fatal"):
                            sys.exit(res["fatal"])
                        card = dict(meta)
                        card.update({k: res.get(k) for k in ("name", "team", "season", "totals", "sums", "rows_valid", "problems", "valid")})
                        card["is_card"] = bool(res.get("totals")) and bool(res.get("name"))
                        state["cards"][cid] = card
                        done += 1
                    if not keep:
                        for w in ready:
                            try:
                                os.remove(w[1])
                            except OSError:
                                pass
                    json.dump(state, open(state_path, "w", encoding="utf-8"))
                    if (i // BATCH) % 3 == 2:
                        build_output(state, snapper, args)      # partial results file, in case the run is cut off
                    print(f"  {done}/{len(work)} read  ({(time.time() - t0) / max(done, 1):.2f}s each)", flush=True)
        finally:
            reader.close()
    finally:
        json.dump(state, open(state_path, "w", encoding="utf-8"))
        build_output(state, snapper, args)      # always leave a results file, even if stopped early

    # 3) final file ----------------------------------------------------------------------------------------------
    counts, latest = build_output(state, snapper, args)
    print(f"\nDone. {counts['cards']} cards -> {len(latest)} newest-per-player-season "
          f"({counts['fully_valid']} passed every check, {counts['not_cards']} images were not stat cards).")
    print(f"Upload this file on the website (Admin > Stat Cards): {args.out}")


if __name__ == "__main__":
    main()
